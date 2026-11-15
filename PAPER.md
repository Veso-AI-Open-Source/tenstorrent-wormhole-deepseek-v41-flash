# Agentic Bare-Metal Kernel Engineering on Tenstorrent Wormhole B0: Scaling DeepSeek-V4.1-Flash (552B MoE + 196B Engram) from 3.6 to 17.4 tok/s via a Persistent 64-Core Decode Megakernel

**Technical Systems & Silicon Report for Tenstorrent Engineering**  
**Date:** November 15, 2026  
**Target Hardware:** 4× Tenstorrent Wormhole n300 Dual-ASIC PCIe Cards (8× Wormhole B0, 96 GiB GDDR6, 1×8 Ethernet Ring)  
**Software Baseline:** `tt-metal v0.81.0-dev20261020` (`e5b49d7b`), Custom Bare-Metal C++/LLK Persistent Megakernel (`DMK`)  

> **Epistemic Hygiene Notice:** Throughout this paper, every latency, bandwidth, cycle counter, and parity metric is explicitly labeled as **Measured on Silicon** (backed by recorded JSON verdicts on the 8-chip host) or **Analytical / Unimplemented Projection** (derived from measured component budgets for queued next-stage patches and batched speculative verification). Zero CPU model FLOPs were executed during any silicon benchmark or fidelity gate (`cpu_model_flops = 0`).

---

## Abstract

Running frontier-scale Mixture-of-Experts (MoE) autoregressive decode at low batch size (`M = 1`) on multi-chip Wormhole B0 hardware exposes a fundamental mismatch with host-orchestrated operator dispatch. On November 3, 2026, our initial Python/`ttnn` traced implementation of **DeepSeek-V4.1-Flash** (552B MoE transformer parameters plus 196B host-resident Engram N-gram parameters across 40 layers, `384` routed experts per layer, `6` active + `1` shared) achieved `5.7–6.2 tok/s` (`162–174 ms/tok`) on cached 16-token repeats, dropped to `3.6 tok/s` median (`277 ms/tok`, `3.3 tok/s` mean) across 512 tokens of diverse text, capped context at `1,024` tokens, and left five open systems questions for Tenstorrent.

Over a subsequent two-week bare-metal kernel engineering sprint, we replaced ~7,200 per-token traced Python/TT-NN ops with a **persistent 64-core, 9-role C++/LLK Decode Megakernel (`DMK`)** running autonomously across all 40 transformer blocks and the 129,280-token LM head on **504 non-AUX Tensix cores (2,472 RISC-V hardware threads)** across 8 Wormhole B0 chips. One Tensix core per chip (`AUX` at `(7,0)`) is isolated on a separate `tt-metal` sub-device so Fast-Dispatch Command Queue 1 can asynchronously stream missing `18.80 MB` MXFP4 routed experts (`288.78 GB` total host `mlock`ed store) into `4,242` GDDR6 expert slots (`9.97 GB/chip`) concurrently with on-chip compute. A lockstep L1 arena (`1,072,128 B/core`), unpadded 5-hub `AG_FUSED_ATOMIC` collectives over a relaxed 1-plane `1×8` Ethernet ring, and host-inline `TokenRecord` YaRN RoPE and Engram delivery remove host dispatch, tile-padding collectives, and DRAM RoPE storage from the critical path.

This architecture increases sustained silicon decode throughput on fresh weights and `4K` context from `3.6 tok/s` to **`17.130 tok/s` sustained (`58.378 ms/tok`, `17.390 tok/s` median / `57.505 ms/tok`)**, and scales to **`32K` context at `15.936 tok/s` sustained (`16.215 tok/s` median / `61.670 ms/tok`)** while supporting `1,048,576` (`1M`) native context addressing (`3.362 GB/chip` `KVLayout`). On 1,886 non-trivial golden evaluation tokens spanning code, English prose, Chinese prose, and multi-turn chat, `DMK` achieves **`0.992973` pooled decisive top-1 agreement (`KL = 0.003214`)**, including `1.000` (`KL = 0.000369` and `0.000038`) on `code` and `prose_en`, and `1.000` (`"100/100"`, `KL = 0.016384`) on post-fix Gate B validation with zero CRC, order, or deadman violations. Furthermore, hardware deadman forensics isolated three subtle Wormhole B0 traps of direct relevance to `tt-metal` and LLK maintainers: (1) an 8-lane shared-exponent activation outlier truncation inside Tensix `MVMUL` solved without weight repacking via residue-8 split matvecs (`OP_MV_RS8`), (2) `LocalCBInterface` unit divergence between BabyRISC (bytes) and TRISC (16-byte words) causing a `23.7 MB` DMA pointer overrun past `12,288` context, and (3) `{AUX}` NOC write-reordering, `ADDR_MOD_2` 4-tile `rwc_dst` wraparound, and `16 KiB` NCRISC IRAM constraints. Finally, using hardware cycle counters (`44.085 Mcyc` non-poll compute vs `13.120 Mcyc` `poll_ready` at `4K`) and verified on-card **DSpark 14B** microbenchmarks (`21.23 ms` `K=5` draft, `24/24` prefix match, `alpha = 2.556–3.143`), we establish a component-backed roadmap projecting **`>= 20.8 tok/s` (`M=1`)** and **`29–39 tok/s` (`DSpark + DMK M=6`)**.

---

## Executive Milestone Comparison

| Generation / Configuration | Status | Decisive Top-1 / `kl_mean` | `4K` Decode (`tok/s`, `ms/tok`) | `32K` Decode (`tok/s`, `ms/tok`) | Non-Poll On-Chip Compute | Context Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nov 3 Baseline (`v0.81` Python/`ttnn` traced)** | Measured | `0.9822` / `0.0280` (`n=394` dec.) | `5.7–6.2` warm repeat; **`3.6` (`277 ms`)** fresh `512`-tok | Not supported (cap `1,024`) | `~139 ms` (`3.47 ms/L × 40`) + copy/dispatch | `1,024` tokens |
| **Nov 13–14 Early DMK (`G2a` + pre-fix `4K`)** | Measured | **`0.992973`** / **`0.003214`** (`n=1,850` dec.) | `15.646` med (`63.916 ms`) | Deadman at `pos=32,640, L=8` | `50.703 Mcyc` + `11.841 Mcyc` `poll_ready` | `<= 12,288` (pre-CB fix) |
| **Nov 14–15 Verified DMK (`diag_close` `[4,2,0,2,2]`)** | Measured | **`1.0000`** / **`0.016384`** (`"100/100"`, `n=100`) | `16.927` med (`59.078 ms`), `16.265` mean | `15.837` med (`63.145 ms`), `15.177` mean | `44.072 Mcyc` (`4K`), `48.299 Mcyc` (`32K`) | `32K` verified; `1M` `KVLayout` |
| **Nov 15 Verified DMK Sweep (`autoreg_sweep`, `192` tok)** | Measured | Verified on identical frozen binary (`cut256`: `1.000`) | **`17.390` med (`57.505 ms`)**, **`17.130` sust (`58.378 ms`)** | **`16.215` med (`61.670 ms`)**, **`15.936` sust (`62.752 ms`)** | **`44.085 Mcyc` (`4K`)**, **`48.349 Mcyc` (`32K`)** | `32K` sustained (`13.16 Mcyc` poll) |
| **Surgical Patches `1–6` (`M=1`, Zero `poll_ready` Stall)** | **Analytical / Unimplemented** | Preserves `G2a`/`E1` parity + `DMK_EXTRA_RS8_MVS` outlier fix | **`>= 20.8 tok/s`** (`<= 47 Mcyc`) | **`>= 20.0 tok/s`** (removes `0x8000` tie + `L20` stall) | `~39.5 Mcyc` + `~5.5 Mcyc` poll (cap `<= 47`) | `4K` – `1M` |
| **Fused `DSpark K=5` (`21.23 ms`) + `DMK M=6` (`~66.2 ms`)** | **Analytical / Unimplemented** | Exact target distribution (`alpha = 2.556–3.143` measured) | **`29.2 – 40.7 tok/s`** (`24.5–34.2 ms/tok`) | Architecture scales (`~3,120+` MX slots) | `87.4 ms` cycle / `2.56–3.56` tok | Requires `M=6` DMK verify |

---

## 1. Workload Anatomy, Silicon Constraints, and the Op-by-Op Dispatch Wall

### 1.1 DeepSeek-V4.1-Flash Model Specification
DeepSeek-V4.1-Flash pairs a 40-layer sparse Mixture-of-Experts backbone (`552B` parameters) with massive host-addressable **Engram** conditional N-gram memory (`~196B` parameters across `engram_layer_ids = [1, 14]`, each storing `engram_num_embeddings = 384,006,168` / `384,016,682` compressed entries across `engram_max_ngram_size = 4`, `8` heads, `head_dim = 256`, `engram_vocab_size = 16,000,000`). Its architectural geometry (`dsv41/ckpt.py`, `mk/engine/dmk_program.py`, and `mk/engine/decode/dmk_store.py`) creates an unusually heterogeneous per-layer execution schedule:

- **Core Dimensions:** `dim = 5120`, `n_layers = 40`, `vocab_size = 129,280`, `n_heads = 64` (`head_dim = 512`, `v_head_dim = 512`, `rope_head_dim = 64`), `q_lora_rank = 1280`, `kv_dim = 512`, `o_groups = 8`, `o_lora_rank = 1024`, `moe_inter_dim = 2304`, `n_routed_experts = 384` (`48` per chip under `TP=8`, `n_activated_experts = 6`, `route_scale = 1.5`), `n_shared_experts = 1`.
- **4-Lane Hyper-Connection (`mHC`):** `hc_mult = 4` residual copies per token (`[4, 5120]` BF16/FP32 stream, `mixes = hc_mult * (hc_mult + 2) = 24` dynamic coefficients) stabilized via `hc_sinkhorn_iters = 20` (`hc_eps = 1e-6`) before both attention and FFN sublayers.
- **Six Heterogeneous Layer Types (`LayerType` `0..5`):**
  - `SWA` (`L0, L1`, `window_size = 128`, `rope_theta = 10000`): Sliding-window attention; `L1` additionally consumes Engram `wkv` (`K = 6144`, `N = 3200/chip`).
  - `FULL_R2` (`L2, L8, L14`, `compress_ratio = 2`, `compress_rope_theta = 160000`): Compressed KV sources (`kv_source_layers`) with `attn.compressor.wkv` / `wgate`, pairwise compressed-key accumulation (`HAS_PAIR_STATE`), and `index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512` (`CSA2` indexer). `L14` also carries Engram.
  - `FULL_R1` (`L20`, `compress_ratio = 1`): Uncompressed full-context KV and indexer source; additionally serves as `candidate_source_layer = 20` generating `candidate_topk_blocks = 2048` coarse block candidates (`candidate_block_size = 8`, `16,384` compressed positions) for downstream layers.
  - `REINDEX` (`L24, L28, L32, L36`): Re-evaluates the indexer (`wq_b`, `weights_proj`, `idx_score`) reusing `L20`'s compressed KV (`kv_src = 20`) and candidate blocks.
  - `REUSE` (`30` layers: `L3..7, 9..13, 15..19, 21..23, 25..27, 29..31, 33..35, 37..39`): Reuses both `kv_src` (`L2/8/14/20`) and `topk_src` (`L2/8/14/20/24/28/32/36`) indices while maintaining local SWA attention (`128` rows).
  - `HEAD` (`L40`): Final RMSNorm (`dim = 5120`) and `[5120, 129280]` BF16-split LM head (`N_chip = 16,160`, `80,800` tiles/chip) + 8-chip distributed greedy argmax.

Table 1 summarizes every resident linear projection (`mv_id = 0..17`) per chip under `TP=8` (`mk/engine/dmk_program.py:1080–1130`, `mk/kernels/dmk/dmk_common.hpp`).

| `mv_id` | Weight Name | Phase | `K` | `N_chip` (`TP=8`) | Source Dtype | `DMK` Execution Mode | Sharding / Notes |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `engram.wkv` | `P0` | `6144` | `3200` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | Only `L1, L14`; `19,200` tiles/chip |
| `1` | `attn.wq_a` | `P3` | `5120` | `160` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `800` tiles/chip |
| `2` | `attn.wkv` | `P3` | `5120` | `64` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `320` tiles/chip |
| `3` | `attn.compressor.wkv` | `P3` | `5120` | `64` | `bf16` / `fp32` | `OP_MV_SPLIT_HIFI2` (`split`) | `kv_source_layers` `[2, 8, 14, 20]` |
| `4` | `attn.compressor.wgate` | `P3` | `5120` | `64` | `bf16_to_fp32` | `OP_MV_SPLIT_HIFI2` (`split`) | Compressed KV sources `[2, 8, 14]` |
| `5` | `attn.indexer.weights_proj` | `P3` | `5120` | `32` | `bf16` | `OP_MV_SPLIT_HIFI2` (`split`) | `index_source_layers`, replicated |
| `6` | `hc_attn_fn` | `P3` | `2560` | `24` | `fp32` (`mhc`) | `OP_MV_FP32W` (`mhc`) | `(Fh, Fl)` split tile pairs (`160` tiles/chip) |
| `7` | `attn.wq_b` | `P5` | `1280` | `4096` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `5,120` tiles/chip (`8` Q heads/chip) |
| `8` | `attn.indexer.wq_b` | `P5` | `1280` | `512` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `640` tiles/chip on `index_source_layers` |
| `9` | `attn.indexer.wk` | `P6` | `512` | `128` | `bf16` | `OP_MV_SPLIT_HIFI2` (`split`) | Replicated on `kv_source_layers` (`64` tiles) |
| `10` | `attn.wo_a` | `P13` | `4096` | `1024` | `wo_a_bf16` | `OP_MV_HIFI3` (`std`) | `4,096` tiles/chip (`col`) |
| `11` | `attn.wo_b` | `P14` | `1024` | `5120` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `5,120` tiles/chip (`row` -> AllReduce) |
| `12` | `ffn.gate` | `P17` | `5120` | `48` | `bf16` | **`OP_MV_RS8` (`rs8`)** | 48 experts/chip (`320` tiles), critical accuracy |
| `13` | `ffn.shared_experts.w1` | `P17` | `5120` | `288` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `1,440` tiles/chip |
| `14` | `ffn.shared_experts.w3` | `P17` | `5120` | `288` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `1,440` tiles/chip |
| `15` | `hc_ffn_fn` | `P17` | `2560` | `24` | `fp32` (`mhc`) | `OP_MV_FP32W` (`mhc`) | `(Fh, Fl)` split tile pairs (`160` tiles/chip) |
| `16` | `ffn.shared_experts.w2` | `P18` | `288` | `5120` | `fp8_e4m3` | `OP_MV_HIFI3` (`std`) | `1,440` tiles/chip (`row` -> fused w2 AllReduce) |
| `17` | `head` | `P_HEAD` | `5120` | `16160` | `bf16` | `OP_MV_SPLIT_HIFI2` (`split`) | `L40` LM head (`80,800` tiles/chip) |

### 1.2 Hardware Platform & Measured Limits (`x-whqb`)
All experiments run on an idle 16-core AMD EPYC host (`512 GiB` DDR5 across 8×64 GiB DIMMs in a 6-channel SP6 topology) housing **four Tenstorrent Wormhole n300 cards** (`8` Wormhole B0 ASICs: `4` PCIe-attached `L` chips paired with `4` Ethernet-bridged `R` chips). Systematic hardware characterization probes (cataloged in `docs/TRAPS_CATALOG.md`) established the exact physical envelopes governing our architecture:

- **Clock & Compute:** Calibrated device `AICLK` ticks at **`984.1–985 MHz`** under sustained load (`T015`, not `1.0 GHz` nominal). Sustained traced stock `ttnn.matmul` peaks at `100.99 TFLOP/s/chip` (`bfp4 × bfp8` LoFi, `M=2048`) and `38.87 TFLOP/s/chip` under our BF16 precision doctrine (`T037`, `docs/TRAPS_CATALOG.md`).
- **On-Chip GDDR6 Bandwidth & Capacity:** Each Wormhole chip contains `12` `1 GiB` GDDR6 banks (`1,070,773,184 B/bank` allocatable after HAL/profiler/print reserves = **`12.849 GB` decimal / `11.967 GiB` usable/chip**, `T075`). Bank-paired streaming readers achieve **`21.996 GB/s/bank`** = **`263.95 GB/s/chip`** (`91.6%` of `288 GB/s` spec) once read size reaches `>= 2` BFP4 tiles (`1,152 B` per NoC transaction) and `>= 32 KiB` L1 ring depth (`T013`).
- **Topology Constraint (`1-Plane FABRIC_1D_RING`):** After cold power-on, an external QSFP-DD cable link between boards trained only 1 of 2 Ethernet lanes (`T121`). Under `tt-metal v0.81`, `FabricReliabilityMode.STRICT_INIT` fails (`control_plane.cpp:695`); `RELAXED_INIT` closes a **valid 1-plane `1×8` `FABRIC_1D_RING`** ordered `[4, 3, 1, 6, 5, 0, 2, 7]`. Every cross-chip collective traverses at most `4` east / `3` west ring hops.
- **PCIe Gen4 H2D / D2H & Host NUMA Asymmetry:** The host boots with `iommu=pt`, disabling >4 KiB `H2DSocket` and `PinnedMemory` (`T007`). Bulk Command-Queue (CQ) writes over hugepages achieve **`39.3 GB/s` aggregate across 8 chips** (`45.7 GB/s` for expert-sized copies, **`11.7 GB/s` per L chip**, **`7.3 GB/s` per R chip**), while uncached host L1 reads on remote `R` chips incur **`302.9 us` median (`p50 <= 242 ms` under load)** vs **`2.43 us`** on local `L` chips (`T007`, `docs/TRAPS_CATALOG.md`). Furthermore, on the 512 GiB 6-channel SP6 motherboard (`8` DIMMs -> `2` channels populated with `2` DPC), physical RAM addresses `0..384 GiB` interleave 6 ways (`~62.5 GB/s` NT-memcpy) whereas `384..512 GiB` interleave only 2 ways (`~33.6 GB/s`, `T119`).
- **Weight Store Residency:** Total DMK stores occupy **`288.779 GB`** on host RAM (`15,360` routed MXFP4+E8M0 experts, **`18,800,640 B/record`** across 8 chips = `2,350,080 B/chip` = `540 × 4,352 B` pages) plus **`~202.8 GB`** host Engram tables and **`~14.15 GB` (`1.769 GB/chip`)** pinned resident linear weights (`residents` + `head` + `embed` + `small_ldt`) in GDDR6 (`mk/engine/decode/dmk_store.py`).

### 1.3 Why Op-by-Op Execution Walls (`~3.6 tok/s`)
Our November 3 release (`v0.81` traced `ttnn`) demonstrated exact functional feasibility (`98.2%` decisive top-1 on 394 positions, `KL=0.028`) but ran headlong into three systemic overheads:

1. **Tile-Padding Amplification (`32×` Waste on `M = 1`):** Standard `ttnn` collectives pad a `[1, 5120]` BF16 decode vector (`10,240 B`) to `[32, 5120]` tiles (`327,680 B`), driving `all_gather + sum` to **`269.6 us`** per invocation (`results/bench_ops.json`, `T025`) — `539 us/layer` across attention + MoE AllReduces alone (`21.6 ms` over 40 layers).
2. **Per-Op Synchronization & Host Dispatch Tax:** Even with `ttnn` trace capture, breaking execution per layer to read router logits onto the host for expert paging (`bench_layer.json`: `3,470.9 us/layer` = `~138.8 ms` for 40 layers) leaves `23–35 ms` of host orchestration, `D2H` copy, and per-trace launch jitter (`162–174 ms/tok` on repeated 16-token prompts), rising to **`276.8 ms` (`3.61 tok/s` median)** across 512 tokens of fresh text as PCIe expert misses serialize inside each layer step (`results/bench_real_128.json`, `gate_512.json`).
3. **Host Paging Serialization & Naive Speculation Penalty:** Because fresh text misses `> 20` of `240` active expert picks per token (`6/layer × 40`), synchronous host-gated expert loads stall the compute mesh. In `FINDINGS.md`, naive multi-token speculative verification (`DSpark`) under op-by-op `ttnn` dispatch scored **`0.48×` (`4.76 vs 6.2 tok/s`)** because verifying `K` drafted tokens triggered the union of their cold PCIe expert transfers without persistent slot reuse or overlapped async paging.

---

## 2. Persistent 64-Core Decode Megakernel (`DMK`) & Async Paging Architecture

To eliminate host dispatch latency, tile padding, and synchronous paging stalls simultaneously, we collapse all 40 transformer layers and `L40` LM head into **one persistent C++/LLK megakernel (`DMK`)** launched once across `504` Tensix cores (`63` cores/chip × `8` chips) using `2,472` RISC-V hardware threads (`488 × 5` + `16 × 2` RISCs; roles `C` and `IO` run `BRISC + NCRISC` only).

### 2.1 System Architecture & Sub-Device Separation (`{MK}` vs `{AUX}`)

On Wormhole `1×8` with `FABRIC_1D_RING`, `num_command_queues=2` is unusable alongside an `8×8` compute grid: worker dispatch lacks 9 free MMIO dispatch cores (`T120`), and Ethernet dispatch collides with fabric routers (wedging Ethernet cores at `0xabcdcd81`). We solved this (`T120`) using **1 Command Queue** split into two `tt-metal` sub-devices:

- **`{MK}` Sub-Device (63 Tensix cores/chip):** Executes the persistent `DMK` binary autonomously across tokens and layers inside a lockstep L1 arena.
- **`{AUX}` Sub-Device (1 Tensix core/chip at `(7, 0)`):** Never executes `DMK` code. Host `k15_pager.cpp` / `dmk_runner.py` keeps the Command Queue stall group pinned exclusively to `[aux_id]`, streaming `18.80 MB` MXFP4 expert payloads into DRAM `mx_slot_ts` (`4,242` slots at `32K`) and stamping 16-byte `Ready` notifications into Role `S` L1 (`READY[slot]`) **while the 63 `{MK}` cores compute uninterrupted**.

```mermaid
flowchart TD
    subgraph HOST["Host Control & Zero-Copy Store (x-whqb: 512 GiB RAM, 0 CPU Model FLOPs)"]
        TR["TokenRecord Builder\n(Host YaRN RoPE[256] + Engram Tables)"]
        ST["mk41-store (mlock 288.78 GB)\n15,360 MXFP4+E8M0 Experts @ 18.80 MB"]
        PG["k15_pager.cpp + dmk_runner.py\n(LRU Directory, Prefetch Cancel, Sub-Batch <=2)"]
        ST --> PG
    end

    subgraph CHIP["Per Wormhole B0 Chip (8x8 Grid = 63 {MK} Cores + 1 {AUX} Core, 12 GiB GDDR6)"]
        AUX["AUX Core (7,0)\n{AUX} Sub-Device: Async CQ1 H2D Engine"]
        IO["IO (2,0) [BR+NC]\nD2H Ring + TokenRecord Intake"]
        S["S (1,7) [5 RISCs]\nTop-6 Router, Lookahead, READY Poll, WO Bcast"]
        R["R0..R4 (1,1..5) [5x5 RISCs]\n4-Lane mHC State, Sharded RMSNorm, 5-Hub AR"]
        W["W0..W11 p/r (24 Cores) [24x5 RISCs]\nBank-Paired DRAM Readers, RS8, Indexer, MX"]
        A["A0..A19 (20 Cores) [20x5 RISCs]\nGang Reduce, CSA2/SWA Attention, MX"]
        SPQ["Q (0,1) + SP0..SP8 (9 Cores) + M (1,6)\nNorm/RoPE/KV-Write + 9 MX + Sinkhorn"]
        C["C (0,6) [BR+NC]\n1-Plane Ring EDM Endpoint (east=4, west=3)"]

        IO -- "D2H Picks & Final tok_id" --> PG
        PG -- "TokenRecord (13,760 B)" --> IO
        PG -- "1) Copy mx_slot_ts (2.35 MB/chip)" --> AUX
        AUX -- "2) ttnn.record_event Barrier -> 3) READY[slot]" --> S
        S -- "WorkOrderBlock (128 B Mcast)" --> W & A & SPQ
        R <--> C
        C <-->|"1x8 Relaxed 1-Plane Ring"| C
    end

    DRAM[("12 GDDR6 Banks (12.85 GB Usable)\nresidents (2.33 GB) | kv_t (0.11 GB @32K / 3.36 GB @1M) | mx_slots (9.97 GB @32K)")]
    AUX --> DRAM
    W <--> DRAM
    A <--> DRAM
    SPQ <--> DRAM
```

### 2.2 Spatial Core Grid, 9 Hardware Roles, and Lockstep Memory Layout

Every core on the `8×8` Tensix grid (plan `mk/engine/plan/c04_plan.json`, kernel builder `mk/engine/dmk_program.py`) receives a deterministic role and coordinate in lockstep across all 8 chips (`54` MX workers = `24 W + 20 A + 9 SPARE + 1 Q`):

| Role | Count / Chip | Logical `(x, y)` Coords (`c04_plan.json`) | RISCs / Core | Primary Hardware Responsibility per Token & Layer |
| :--- | :---: | :--- | :---: | :--- |
| **`W`** | **24** (`12` pairs `W0..11 p/r`) | `(3,7)/(6,7)`, `(0,0)/(1,0)`, `(0,4)/(7,4)`, `(0,5)/(7,5)`, `(4,0)/(3,0)`, `(7,7)/(2,7)`, `(4,1)/(3,1)`, `(6,3)/(4,7)`, `(4,6)/(3,6)`, `(4,2)/(3,2)`, `(4,4)/(3,4)`, `(4,5)/(3,5)` | 5 | Paired DRAM bank `b = s//2` streaming (`res_ring`), `mv_id = 0..17` (`HIFI3`, `SPLIT_HIFI2`, `FP32W`, `RS8`), 24-core distributed CSA2 Indexer (`OP_INDEX_SCORE`) + 64-bin merge on `W0`, `24` of `54` MXFP4 expert workers (`w13 -> SwiGLU -> w2`), `L40` LM head shards. |
| **`A`** | **20** (`A0..A19`) | `(5,0), (2,1), (5,1), (6,1), (0,2), (2,2), (5,2), (6,2), (0,3), (2,3), (3,3), (4,3), (5,3), (2,4), (5,4), (6,4), (2,5), (5,5), (2,6), (0,7)` | 5 | Gang reduction of `W` partials (`OP_REDUCE_LAND`), 20-core 2-pass Flash-Decode attention (`A0..3` SWA 128, `A4..19` compressed 512 + combiners, `A0` sink reducer, `A18..19` inverse RoPE), `20` of `54` MX workers, `L40` head argmax pre-reduce. |
| **`SPARE`** | **9** (`SP0..SP8`) | `(6,0), (7,1), (7,2), (7,3), (6,5), (5,6), (6,6), (7,6), (5,7)` | 5 | Pure MXFP4 routed + shared expert workers (`w13 -> SwiGLU -> w2`) executing balanced slices from Role `S`'s `WorkOrderBlock`. |
| **`R`** | **5** (`R0..R4`) | `(1,1), (1,2), (1,3), (1,4), (1,5)` | 5 | Own `4`-copy residual stream (`[4, 5120]` sharded `1024` dims = `1` dense `32×32` tile per hub), `OP_HUB_PRE_SUMSQ` -> `R0` global `OP_R0_RSTD`, `OP_RMSNORM`, multicast `act_in` & `row_mhc`, `5`-hub `AG_FUSED_ATOMIC` dispatch + `OP_AR_SUM`, `OP_HC_MIX`. |
| **`Q`** | **1** | `(0,1)` | 5 | Receives P3 AllGather (`wq_a`, `wkv`, `comp`), runs `q_norm`, `kv_norm`, `comp_norm`, `idx_knorm`, pair-softmax compressor (`ratio=2`), last-64D RoPE (`OP_ROPE`), writes DRAM `ring_addr`/`ckv_addr`/`ik_addr`, tilizes `q^T`, and acts as **54th MX worker** (`SYNC_FULL` 8-tile). |
| **`S`** | **1** | `(1,7)` | 5 | Indexer top-512 merge/broadcast (`MSLOT_S_IDX`), `384`-expert `OP_ROUTER_SCORE` + top-6 selection, lookahead margin filter (`select_top_preds_desc_dense`), on-chip LRU directory, `poll_ready` over `READY[4425]`, `WorkOrderBlock` multicast, `L40` 8-chip argmax. |
| **`M`** | **1** | `(1,6)` | 5 | Receives `hc_attn_fn` / `hc_ffn_fn` across 8 chips, executes `OP_SINKHORN` (20-iter quad-plane doubly-stochastic mix + norm-eps clamping), multicasts 24+ scalars (`MSLOT_MCOEF`) to `R0..R4`, tracks hardware cycle phases & deadman timestamps. |
| **`C`** | **1** | `(0,6)` | 2 (`BR+NC`) | Chip's sole `tt-fabric` EDM endpoint (`fabric_c.hpp`): drains exact per-token `CCmd` ring commands (`east` range `4`, `west` range `3`) for collectives, `qidx` AllGather, `TokenRecord` relay, and inter-chip end-of-token `ring_barrier`. |
| **`IO`** | **1** | `(2,0)` | 2 (`BR+NC`) | `D2HSocket` sender (`Requests` + `Publish`), `TokenRecord` (`13,760 B`) intake/distribution, token embedding DRAM fetch (`embed_t` bank-striped), `E4M3×E8M0` Engram dequantization + multicast (`MSLOT_ENGRAM`). |
| **`AUX`** | **1** | `(7,0)` | `ttnn` CQ1 | Reserved `{AUX}` sub-device core; streams `mx_slot_ts` + `READY[slot]` from host `k15_pager.cpp` without halting `{MK}`. |

- **Lockstep L1 SRAM (`c04_plan.json`, `mk41_plan.h`):** Out of `1,499,136 B` L1 per core (`199,008 B` HAL/config ring base, `1,300,128 B` `worker_l1_size`), a **lockstep `1,072,128 B` `ARENA`** is pinned at identical address (`0x68400` / `427,008`) across all 64 cores so every role writes peer regions by static offset (`OFF_*`), preceded only by lockstep `D2H_CFG` (`64 B` on `IO`) and **`READY` (`70,816 B` = `4,425 × 16 B` slots on `S`)**.
- **Per-Chip `12 GiB` GDDR6 Layout (`mk/engine/decode/dmk_store.py`):** Because Wormhole banks are interleaved identically across buffers, unevenly filled resident bank streams pad to `max(bank_bytes)`:
  - `residents_t`: `2.327 GB/chip` allocated (`193.93 MB/bank × 12`, holding `1.769 GB/chip` = `863,936` BF16 tiles across all 40 layers).
  - `head_t`: `0.174 GB/chip` allocated (`165.48 MB` `L40` LM head).
  - `embed_t`: `0.165 GB/chip` (`tok % 12` bank-striped `[129280, 1280]` BF16/chip).
  - `small_ldt_t`: `0.083 GB/chip` (`82.58 MB`; Bank 0 stores `41 × 256 B` CRC32-protected `LayerDesc` rows + `41 × 160 KiB` per-layer slabs containing FP32 RMSNorm weights, `hc_*` params, `attn_sink`, `gate_bias`, and `80 KiB` pre-tilized `engram_qk`).
  - `kv_t` (`KVLayout`): `491,520 B/bank` SWA window (`40L × 12 rows/bank × 1024 B`) + `65,536 B/bank` metadata (`pair_state`, `cand`, `cand_blocks`) + variable `ckv` (`1,024 B/row`) and `ik` (`256 B/row`) for `[L2, L8, L14]` (`ratio=2`) and `[L20]` (`ratio=1`). Thus `kv_t` consumes **`0.020 GB/chip` at `4K`**, **`0.112 GB/chip` at `32K`**, and **`3.362 GB/chip` at `1,048,576` (`1M`) context** (`280.19 MB/bank`).
  - `mx_slot_ts`: Auto-sized from remaining free DRAM (`n_slots × [540, 1088] u32`, `2,350,080 B/slot/chip`). Measures **`4,242` warm+staged slots (`9.97 GB/chip`, `27.6%` of all `15,360` experts)** at `4K`/`32K`, and preserves **`~2,850` slots (`~6.7 GB/chip`)** even at full `1M` `KVLayout`.
  - **Zero-DRAM Host-Inline RoPE:** The 1M-position YaRN cos/sin table (`rope_table_f32`) stays in host RAM; 1 row (`float rope[256] = 1,024 B`) rides inside each `13,760 B` `TokenRecord` alongside pre-gathered host Engram rows (`12,672 B`).

### 2.3 Autonomous Pipeline, Online MXFP4 `K2` Dequantization, and Ring Collectives

Inside each token step, roles pipeline via non-blocking monotonic L1 epoch mailboxes (`MSLOT_*`) and DRAM-backed streaming FIFOs:

```mermaid
sequenceDiagram
    autonumber
    participant HOST as Host (k15_pager / Runner)
    participant AUX as {AUX} Core (7,0)
    participant IO as IO (2,0) & R0..R4
    participant W as W0..23 (Bank Pairs)
    participant Q as Q (0,1)
    participant A as A0..19 (Reducers/Attn)
    participant S as S (1,7) & M (1,6)
    participant C as C (0,6) Ring Fabric

    HOST->>IO: Write TokenRecord (13,760 B: tok_id, Engram, RoPE[256]) + Doorbell
    IO->>R0..R4: Broadcast Token + Engram[L1,L14] + embed_t row
    loop For Layer L = 0 .. 39
        R0..R4->>W: OP_HUB_PRE_SUMSQ -> R0 RSTD -> OP_RMSNORM -> Mcast x_attn + row_mhc
        W->>A: P3/P5 Resident Matvecs (HiFi3/Split/FP32W/RS8) -> Gang Reduce
        W->>Q: P3 AllGather -> Q/KV Norm + Pair-Compress + 64D RoPE -> DRAM kv_t
        Note over W,A: Indexer scoring (W0..23) overlaps A's Q-tilize & sink setup!
        W->>S: Merge top-512 blocks (c.cnt[41..63]) -> Mcast MSLOT_S_IDX
        A->>C: 2-Pass Flash-Decode Attn -> wo_a -> wo_b -> 5-Hub R -> AG_FUSED_ATOMIC
        R0..R4->>S: OP_HC_MIX + FFN RMSNorm -> ffn.gate (OP_MV_RS8) -> 384-exp Top-6
        S->>IO: Emit D2H_TAG_PICKS (demand misses + lookahead prefetches)
        IO->>HOST: D2HSocket Pick Telemetry
        par Host Async Paging via {AUX}
            HOST->>AUX: 1) H2D Copy mx_slot_ts (2.35 MB/chip)
            HOST->>AUX: 2) ttnn.record_event([aux_id]) NOC Barrier
            HOST->>AUX: 3) H2D Copy 16B READY[slot] (xor_tag) -> S L1
        and Resident Shared Expert
            W->>A: ffn.shared_experts w1/w3 + SwiGLU
        end
        S->>W: poll_ready(READY[slot]) -> Mcast WorkOrderBlock to 54 MX Workers
        Note over W,Q: 54 MX Cores run OP_MX_DECODE (SFPU vLut16 + E8M0 half-tile patch) + w13 + SwiGLU + w2
        W->>R0..R4: w2 + shared.w2 Gang Reduce -> 5-Hub Ring AG_FUSED_ATOMIC -> OP_AR_SUM + OP_HC_MIX
    end
    R0..R4->>W: L40 Final RMSNorm -> Head LM [5120 -> 129280] (Split HiFi2)
    A->>S: Per-Core Argmax -> 8-Chip Ring Bcast -> D2H_TAG_DONE (tok_id + cycle telemetry)
    IO->>HOST: Publish (64 B) -> Next Token
```

Key bare-metal micro-architectural optimizations inside the megakernel include:

1. **Bank-Paired Contiguous Unit Streams (`k02`):** `W` pairs (`W2b` reader, `W2b+1` partner) sit on opposite NOCs (`NOC0`/`NOC1` per bank) and stream contiguous pre-packed tiles through a `640 KiB` `CB_res_ring` (`T013` peak `263.95 GB/s/chip` DRAM), landing `[8×32]` FP32 dense-row partials onto `A0..19` for lock-free SFPU gang reduction (`OP_REDUCE_LAND` with fused BF16 cast in `CB_SWIG_O`).
2. **Inline On-Chip MXFP4 `K2` Decode (`cops.hpp:67–256, 473–576`):** Routed expert slots store packed MXFP4 nibbles and `32 B/tile` E8M0 shared exponents. Because unpacking nibbles into BFP8 mantissas + exponent patching on Tensix (`SFPU` `vLut16ss/vLut16ii` `TTI_REPLAY` LUT with signed-zero `MX_NEG0_FIX`, followed by pipelined `TRISC2`/`TRISC0` RISCV assembly `MX_PATCH_STEP` adding the shared E8M0 scale into header bytes `0..63`) runs across 54 cores in parallel (`243.01 cyc/tile` measured), `mx_w13` across 6 routed experts executes in just **`6.557 Mcyc` (~`164 us/layer`)** including outlier compensation (`split_mx_outliers_brisc`).
3. **Unpadded 5-Hub Ring Collectives (`fabric_c.hpp`, `dmk_role_r.hpp`):** Instead of padded `32×5120` tile collectives (`270 us`), each of the 5 `R` hubs owns `1,024` BF16 elements (`2,048 B`), emitting 1-packet unpadded `AG_FUSED_ATOMIC` transfers through `C(0,6)` east/west (`range_e=4, range_w=3`) that automatically land and atomically notify peer chips' `CB_AR8` inputs for inline `OP_AR_SUM` + `OP_HC_MIX`.
4. **1M Context Engineering (`CED` Prefill + `CSA2` KV):** Prompt prefill utilizes Chunked Exact Decoding (`CED`, `mk/engine/prefill/ced_prefill.py`), running dense layers `0..19` in 4K chunks while executing layers `20..39` only over the final 128-token SWA tail, while `k15_pager.cpp` maintains exact LRU pinning and cancellation telemetry (`promote`, `cancel_dropped`, `cancel_late`).
5. **Eleven Silicon-Verified Component Families:** Prior to full megakernel integration, each kernel subsystem (`matvec`, `mx`, `ccl`, `smallops`, `attn`, `indexer`, `paging`, `moe_tp`, `pattn`, `pgemm`, `fq`) passed standalone 8-chip hardware verification (summarized in Appendix A).

---

## 3. Wormhole B0 Silicon Forensics & Hardware Traps

An essential contribution of this engineering sprint is a systematic, byte-exact account of hardware and SDK behaviors exposed when driving Wormhole B0 at bare-metal LLK/RISC-V depth. Below are the most critical defects discovered via `whemu` (bit-exact instruction-level Tensix emulator), `ttsim`, and live 8-chip deadman register dumps (`docs/TRAPS_CATALOG.md`).

### 3.1 Tensix FPU 8-Lane Shared-Exponent Outlier Truncation (`OP_MV_RS8`)

- **Empirical Failure Mode (`E1` Regression & Multi-Turn Chat Delimiters):** While continuous English prose (`prose_en`) and code (`code`) achieved **`1.000` decisive top-1 (`KL = 0.000038` and `0.000369`)**, an afternoon speed optimization restricting `WU_FL_RS8` on `mv_id == 12` (`ffn.gate`, the 384-expert router) to layers `{28, 39}` and falling back to `OP_MV_SPLIT_HIFI2` on the remaining 38 layers caused catastrophic `E1` degradation (`KL = 0.2357`). Similarly, on Golden `G2a`, `11` of the `13` total flips across `1,850` decisive tokens clustered on `chat` template boundary tokens (`1` `<|end_of_sentence|>`, `128803` `<|User|>`, `128804` `<|Assistant|>`, `128822` `</think>`) and their 1–2 trailing positions (`KL = 0.106–0.701`).
- **Silicon Root Cause (`rs8_mv.hpp:4–7`, `docs/TRAPS_CATALOG.md` §2.3):** On Wormhole B0, Tensix `MVMUL` groups every **8 consecutive `K`-elements** inside SrcB (`[1×32]` activation row) under **one shared block exponent** aligned to the group maximum `emax` before entering the 19-bit mantissa adder (modeled bit-exact in `whemu v2`: `2^(E-23)` alignment grid anchored to `emax` of each 8-element group). When massive channel outliers (`10×–50×` normal RMS, e.g., residual spikes or chat-delimiter attention sinks) co-occupy an 8-element K-group with normal-magnitude features, the smaller channels right-shift by 5–8 bits inside SrcB and truncate. Even 2-pass BF16 high/low activation splitting (`OP_MV_SPLIT_HIFI2`) cannot prevent truncation *across channels* inside the same 8-lane K-group!
- **Zero-Repack Hardware Solution (`dmk_rs8::op_mv_rs8`):** Instead of feeding dense `[1×32]` rows, `W` BRISC's `split_rs8()` (`rs8_mv.hpp:69–111`) decomposes each activation `K`-tile into `16` sparse `[1×32]` residue pages (`8` residues `r = 0..7` × `{x_hi, bf16_lo_bits(x)}`) such that **at most one non-zero activation element occupies each 8-element K-group**, guaranteeing zero intra-group alignment shift while accumulating directly into IEEE FP32 `Dst`. Crucially, because `op_mv_rs8(J, nk, bct)` reuses the identical `bct` and DRAM weight layout already stored in `residents_t`, promoting any outlier-sensitive projection (`mv_id == 12` `ffn.gate`, or any subset via `DMK_EXTRA_RS8_MVS=0,1,2,5,11`) requires **zero repacking of the 288.78 GB store**.

### 3.2 `LocalCBInterface` Unit Divergence (`32K..1M` Deadman at `pos = 32,640`)

- **Deadman Forensics (`pos = 32,640, L = 8`):** Scaling `DMK` past `12,288` context hung deterministically on `L = 8` (`seq = 1`) with `W0` BRISC polling peer indexer completion flags inside `OFF_logits + 1024` (`0x16d380`), finding `0x00010002` (stale `L = 2` tags) in words `0..3` and **`0x00000000` zero-overwrites** in words `4..22` (`W5..W23`), even though `W1..W23` had already completed `L = 8`'s indexer and moved on.
- **Exact SDK Root Cause (`tt_metal/hw/inc/api/dataflow/dataflow_api.h:327` vs TRISC):** In `tt-metal v0.81` on Wormhole B0, **`LocalCBInterface` stores `fifo_limit` and `fifo_size` in 16-byte words on TRISC, but ALREADY IN BYTES on BabyRISC (`BRISC` / `NCRISC`)**! Inside `stream_w0_ik_ncrisc` (`dmk_role_w.hpp`, compiled for NCRISC), the code originally shifted both fields by `<< 4`:
  ```cpp
  // BUG (NCRISC): fifo_limit is already in bytes on BabyRISC!
  const uint32_t cb_end = cbi.fifo_limit << 4; // 0x16a100 << 4 = 0x16a1000 (23.7 MB)!
  ```
  For `pos <= 12,287` (`n_c <= 6,143`, `n_tiles <= 24`), every `W` core received `my_tiles <= 1` on `r=2` layers (`<= 8,192 B` = 4 pages out of 8-page `16,384 B` `CB_ik_stage`), wrapping cleanly via hardware `cb_push_back` without ever reaching `if (wa >= cb_end)`. The instant `pos >= 12,289` (`my_tiles = 3` on `W0` at `32K`), `L = 2` left hardware `fifo_wr_ptr` shifted by `+8,192 B` without wrapping `wa`; on `L = 8`, `tile 2`'s `8,192 B` `noc_async_read` DMA blasted straight past `CB_ik_stage` (`0x16a100..0x16c100`) into `OFF_logits`, `OFF_idx_hist`, `OFF_CHIP_MAP`, and `OFF_TOK_BCAST`, wiping `W5..W23`'s completion flags!
- **Simultaneous Atomic Fix (`dmk_role_w.hpp:730–733, 1225–1230`):** Removing `<< 4` on `LocalCBInterface` in `stream_w0_ik_ncrisc` restored byte-accurate `cb_base`/`cb_end`, while moving peer indexer sync out of `OFF_logits + 1024` (which aliases `L40` `CB_logits`) to unused Role `W` atomic counters **`c.cnt[40 + c.index]` (`c.cnt[41..63]` inside `SIZE_counters = 256 B`)** with `lo_cache.phase_id = 0xFFFFFFFFu` and full 32-row `CB_MASK` initialization (`dmk_role_a.hpp`).

### 3.3 Hardware Ordering, SFPU Register Wrap, and IRAM Traps (`Traps 1–3`)

1. **Trap 1 — `{AUX}` NOC Write Reordering (`dmk_runner.py:1344, 1383`):** On `{AUX}` (`(7, 0)`), back-to-back `ttnn.copy_host_to_device_tensor` calls issue 12-bank DRAM writes (`mx_slot_ts`, `2.35 MB/chip`) followed by a `16 B` L1 write (`ready_ts` to `S (1, 7)`) **without** waiting for bank DRAM acknowledgments. Without `ttnn.record_event(..., sub_device_ids=[aux_id])` placed strictly *between* `mx_slot_ts` and `ready_ts` as a CQ1 NOC write barrier, `ready_ts` overtakes `mx_slot_ts` in flight, triggering immediate `slot_crc_errors` on the megakernel consumer.
2. **Trap 2 — Wormhole `ADDR_MOD_2` `rwc_dst` 4-Tile Wrap (`cops.hpp:108–114`):** Wormhole's SFPU `rwc_dst` register counter accessed via `ADDR_MOD_2` is 8-bit (`256` face rows = **`4` FP32 `[32×32]` tiles**). When expanding Role `Q` (`PROD_DST_FULL_SYNC`, 8 FP32 tiles in 1 bank) from `4` to `8` tiles in `op_mx_decode`, running a single 8-tile `_llk_math_eltwise_sfpu_start_(0)` loop silently corrupts tiles `4..7`. `mx_lut_tiles_math` must split into two SFPU passes anchored at `idst = 0` and `idst = 4`.
3. **Trap 3 — `16 KiB` NCRISC IRAM Ceiling:** Role `W`'s `ncrisc.elf` embeds persistent DRAM streaming, MX coalescing, and indexer loops within Wormhole's hardware **`16,384 B` NCRISC IRAM** (`dec = 14,660–14,680 B` frozen, leaving `~1.7 KiB` headroom), enforcing strict `__attribute__((noinline))` discipline across `dops.hpp`.

### 3.4 Summary of Selected Platform & Compiler Traps (`docs/TRAPS_CATALOG.md`, `T001–T122`)

| Trap ID | Domain | Verified Silicon / SDK Finding & Mitigation |
| :---: | :--- | :--- |
| **`T013`** | GDDR6 NoC | Bank-paired streamers hit `21.996 GB/s/bank` (`263.95 GB/s/chip`) once NoC reads are `>= 2` BFP4 tiles (`1,152 B`) over a `>= 32 KiB` L1 ring (`576 B` single reads hit `233.74 GB/s` RISC-issue wall). |
| **`T015, T038`** | Timing & Clock | Device `get_timestamp` (`AICLK`) runs at **`984.1 MHz`**, not `1 GHz`; sustained traced `HiFi2–HiFi4` matmuls run `5–11%` slower than short eager bursts. |
| **`T020, T094`** | FPU Fidelity | BF16 activations require `HiFi3 + FP32 Dst` (`0.00169` rel-L2 vs `-0.28%` gain bias in `HiFi2`). Stock `auto` / `2d_bw10` `HiFi4 + FP32` fails `#38306` (`0.00198` vs `0.00169`); whole-K-in-Dst `qk`-aligned kernels showed `0` defects across `34/34` shapes × `8` chips. |
| **`T025`** | Fabric Collectives | Row-major unpadded `[1, 5120]` `AG` takes `18.5 us` vs `126.8 us` padded; fusing consumer reduction eliminates `~44 us` local op overhead. |
| **`T075`** | DRAM Arena | Unreserved base (`2,968,640 B/bank` default) shifts dynamically with `TT_METAL_DRAM_BACKED_CQ` (`-16 MiB/bank`) and profiler env flags -> auto-size `mx_slot_ts` after fixed allocations. |
| **`T082, T095`** | Simulator Parity | `ttsim` aborts on `copy_tile` of `UnpackToDestFp32` CBs due to `TEN-3868` dummy `UNPACR` (`ZeroWrite2=1`, `CfgContextId=1`); context-0 Tf32 variant runs cleanly and verified `20/20` SFPU pairs bit-identical to stock silicon (`T095`). |
| **`T117`** | LLK Macros | `ckernel_sfpu_softplus.h` compiles distinct instruction sequences under `#ifdef INP_FLOAT32`; omitting `INP_FLOAT32=1` shifts softplus scores by up to `9,825 ULP` and breaks router tie-breaks. |
| **`T118`** | UMD Locking | `ttnn.close_mesh_device()` does not destroy the `MetalContext` singleton, holding `/dev/shm/CHIP_IN_USE_*_PCIe` until process exit; multi-mesh runners must isolate sessions in subprocesses. |
| **`T119, T121`** | Host & Fabric | Backing scratch buffers in `< 384 GiB` 6-channel DIMM pages recovers `62.42 vs 33.6 GB/s` host memcpy; `FabricReliabilityMode.RELAXED_INIT` is mandatory when QSFP-DD links train 1 routing plane. |

### 3.5 Agentic Bare-Metal Kernel Engineering Methodology & Guardrails

Building ~10,800 lines of persistent multi-RISC C++/LLK firmware across 11 kernel families via autonomous coding agents required solving a central failure mode of agentic hardware engineering: **silent divergence**. On Wormhole B0, an agent that guesses a CB layout, omits a packer flag (`pack_reconfig_data_format<true>`), assumes `RNE` instead of `RNA` rounding, or runs only local unit checks produces code that compiles cleanly, passes trivial shape tests, and silently corrupts real model tokens (`KL = 0.05..0.24`) or hangs the mesh at `32K` context. Four structural guardrails turned parallel agentic development from fragile trial-and-error into repeatable silicon progress:

1. **Machine-Enforced Cross-Stage Contracts (`c04_plan.json` -> `mk41_plan.h`, `CONTRACTS.md`):** Rather than letting kernel and runtime agents hand-maintain L1 offsets or binary message formats separately, a single planner emitter (`mk/engine/c04_planner.py`) generates both JSON (`c04_plan.json`) and lockstep C++ structs/offsets (`mk41_plan.h`, `TokenRecord` `13,760 B`, `Publish` `64 B`, `CCmd` `32 B`, `ARENA` `1,072,128 B`), alongside [`mk/kernels/paging_proto.hpp`](mk/kernels/paging_proto.hpp) and [`mk/engine/plan/CONTRACTS.md`](mk/engine/plan/CONTRACTS.md). Whenever a hardware constraint shifted (such as moving indexer counters from `OFF_logits + 1024` to `c.cnt[41..63]` or pinning `T075` DRAM bases), the contract updated in one place across all 9 roles.
2. **Static Trap Linting (`mk/regress/lint.py`) Against Known Silicon Failure Modes:** Every newly discovered LLK, BabyRISC, or host dispatch hazard (non-inline IRAM bloat, forbidden `ttnn` fallbacks inside pure paths, unsafe CB/reconfig calls, unguarded `L`/`R` access) was codified directly into static AST/pattern rules in `mk/regress/lint.py` (`0` violations enforced before hardware dispatch) and documented in [`docs/TRAPS_CATALOG.md`](docs/TRAPS_CATALOG.md). Agents received immediate local feedback in `< 1 s` without risking board wedges (`tt-smi -r`).
3. **Three-Rung Verification Oracle (`whemu` -> `ttsim` -> Isolated Physical Gates):** Sublayer cosine tolerances (`2–3%`) repeatedly passed subtly broken math (`#38306`, `softplus` `#ifdef INP_FLOAT32`, `bf16` router selection, `RNA` drift). We anchored every V-stage agent against the bit-exact Tensix instruction/rounding emulator `whemu` (`mk/engine/plan/c01b_sim_numerics_trust.json` covering `624/624` trusted operator buckets), verified deadlocks and `UnpackToDestFp32` ABI mismatches deterministically on `ttsim`, and required isolated single-card and 8-chip component gates (Appendix A) before integrating into full 40-layer `DMK`.
4. **Decisive End-to-End Gates (`G1` Purity + `G2a` Decisive KL + Deadman Register Forensics):** Promotion required `cpu_model_flops = 0` purity verification (`mk/regress/physical_gate_20tps.py`), decisive-position greedy+KL checks (`ref_p1 - ref_p2 >= 0.10`) over `>= 1,850` tokens spanning `code`, `prose_en`, `prose_zh`, and delimiter-heavy `chat`, and deterministic L1 deadman snapshot dumps (`stop_info = {ok: 1, cores: 504, threads: 2472}`) that turned cryptic hangs—such as `pos = 32,640` `W5..W23` zero-overwrites—into exact byte-level root causes within minutes. Every engineering artifact strictly separates **measured silicon verdicts** (`results/mk41/*.json`) from **analytical projections** (Section 5).

---

## 4. Empirical Evaluation: Fidelity, Throughput, and Component Benchmarks

### 4.1 End-to-End Model Fidelity (`0` CPU Model FLOPs)

All fidelity gates compare on-card quantized `DMK` logits against the CPU float32 reference (`activation fake-quant off`, BF16 rounding matched) over non-trivial, non-memorized evaluation sets (`top1_decisive` measures positions with reference top-1-vs-top-2 probability margin `>= 0.10`, avoiding trivial high-entropy agreement saturation, `FINDINGS.md #20`).

Table 2 reports the **Nov 13 Golden `G2a` evaluation** (`results/mk41/dmk_g2g3_verdict.json`, `1,886` tokens across 4 categories) and the **Nov 14–15 post-fix Gate B close** (`results/mk41/diag_close_verdict.json`, after fixing `CB_ik_stage` `<< 4` and restoring `WU_FL_RS8` on `mv_id == 12` across all 40 layers):

| Benchmark / Subset | `n_pos` (`n_decisive`) | `top1_agree` | **`top1_decisive`** | **`kl_mean`** | `kl_max` | Flips | Notes & Hardware Status (`stop_info` / `pager_stats`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Nov 3 Baseline (`gate_512.json`)** | `512` (`394`) | `0.91406` | `0.98223` | `0.02804` | `0.39038` | `7` | Python/`ttnn` v0.81 (`276.81 ms/tok` median) |
| **Nov 13 `DMK` `G2a`: `code`** | `512` (`512`) | **`1.000000`** | **`1.000000`** | **`0.000369`** | `0.110921` | **`0`** | `PASS`; prefill `24.54 s` (`last_tok_kl = 0.0`); `ok = 1` (`504` cores, `2,472` threads) |
| **Nov 13 `DMK` `G2a`: `prose_en`** | `512` (`512`) | **`1.000000`** | **`1.000000`** | **`0.000038`** | `0.010045` | **`0`** | `PASS`; prefill `20.38 s`; `0` slot/CRC/RV9/timeout errors |
| **Nov 13 `DMK` `G2a`: `prose_zh`** | `512` (`507`) | `0.994141` | **`0.996055`** | **`0.002111`** | `0.170087` | `2` | `PASS`; crosses sparse cutoff `pos = 512` -> `768` cleanly |
| **Nov 13 `DMK` `G2a`: `chat`** | `350` (`319`) | `0.945714` | `0.965517` | **`0.013634`** | `0.497115` | `11` | `KL` passes (`<= 0.025`); 11 flips cluster at chat template tokens (`1`, `128803`, `128804`, `128822`) |
| **Nov 13 `DMK` `G2a` POOLED** | `1,886` (`1,850`) | `—` | **`0.992973`** | **`0.003214`** | `—` | `13` | Pooled `top1_decisive >= 0.990`, `kl_mean <= 0.015`, **`cpu_model_flops = 0`** |
| **Nov 15 `diag_close`: `cut256_pf0`** | `100` | `—` | **`1.000000`** | **`0.016384`** | `—` | `1` (non-dec) | `[0,0,0]` (`n_mx_slots = 4,242`); `stop_info.ok = 1` |
| **Nov 15 `diag_close`: `cut256_pf410`** | `100` | `—` | **`1.000000`** | **`0.016384`** | `—` | `1` (non-dec) | **`pf0_exact_match = "100/100"`**; zero `slot_crc` / `rv9` / `ready_order` errors |
| **Nov 15 `diag_close`: `cold_pf410`** | `100` | `—` | `0.975309` | `0.032744` | `—` | `—` | Diagnostic `cut=0` cold cache test (`0` mismatches in first 20 tokens) |

Crucially, `diag_close_verdict.json` records **`10,581` pager records**, `12,022` jobs created/issued/retired, **`slot_crc_errors = 0`**, **`ready_order_violations = 0`**, **`rv9_violations = 0`**, **`timeouts = 0`**, and `stop_info = {ok: 1, cores: 504, threads: 2472, bad: []}`, proving bit-integrity across all 8 Wormhole chips under active PCIe paging. Moreover, as analyzed in Section 3.1, promoting `engram.wkv` (`mv_id = 0`), `idx.weights_proj` (`mv_id = 5`), `wq_a` (`mv_id = 1`), `wkv` (`mv_id = 2`), and/or `wo_b` (`mv_id = 11`) via the newly added zero-repack `DMK_EXTRA_RS8_MVS` hook targets the remaining 5 chat-delimiter flips at `< 0.6 ms/tok` incremental cost (`mv_id = 0` affects only 2 layers and `mv_id = 5` has `J = 1`).

### 4.2 Measured Throughput Progression & Cycle-Level Hardware Telemetry

Between November 14 and November 15, architectural refinements inside the megakernel cut **pure non-poll on-chip compute at `4K` from `50.703 Mcyc` down to `44.085 Mcyc` (`-13.05%`)**, specifically:
- **`router` (`5.333 -> 3.163 Mcyc`, `-40.7%`):** Tuning `OP_MV_RS8` tile flow and lookahead integration.
- **`mx_w2_ar` (`11.674 -> 8.658 Mcyc`, `-25.8%`):** Adopting 2-tile FP32 `Dst` pairing in `op_reduce_parts_bf16` (`cops.hpp`), subgroup `merge_peer_blks` (`dmk_role_w.hpp`), and pipelined Role `A -> R -> C` staging.
- **`attn` (`18.675 -> 17.956 Mcyc`, `-3.8%`):** Overlapping Role `A`'s Q-tilize (`build_qt_tiles_bf16`) and RoPE/sink setup (`load_cs_and_sink`) ahead of `wait_mslot(MSLOT_S_IDX)` (`B=8` chunking in `op_index_score_full`, `dmk_role_a.hpp`), plus pre-expanded per-token `rope_cs_exp` and hoisted `512 B` `CB_RP_CS` loads in Role `Q` (`dmk_role_q.hpp`).
- **`mx_w13` (`7.171 -> 6.557 Mcyc`, `-8.6%`):** Streamlined `OP_MX_DECODE` and coalesced wrap helpers in `dops.hpp`.

Table 3 presents the complete Nov 15 `diag_close_verdict.json` (`128` steady tokens) and `autoreg_sweep_results.json` (`192` generated tokens) measurements across `4K` and `32K` contexts alongside the Nov 14 and Nov 3 baselines (`pf_cfg = [pf_cap, pf_horizon, pf_cancel, demand_batch, pf_batch, pf_margin_milli]`):

| Run / Source | `ctx_pos` | `pf_cfg` | Med `tok/s` (`ms/tok`) | Sust / Mean `tok/s` (`ms/tok`) | `p95` (`ms`) | `demands` + `prefetches` / tok | `cancel_drop` / `late` | Non-Poll `Mcyc` | `poll_ready` `Mcyc` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nov 3 Baseline (`gate_512`) | `512` | Host paged | `3.61` (`276.81`) | `3.3` mean | `—` | `—` | `—` | `—` | `—` |
| Nov 14 Pre-Fix `DMK` | `4096` | `[6,2,0,4,6]` | `15.65` (`63.92`) | `—` | `—` | `18.8 + 43.5 = 62.3` | `0 / 0` | `50.703` | `11.841` med (`12.81` mean) |
| Nov 15 `diag_close` | `4096` | `[0,0,0,1,1]` | `15.588` (`64.151`) | `14.879` mean (`67.210`) | `—` | `37.773 + 0.000 = 37.773` | `0 / 0` | `43.591` med (`43.624` mean) | `19.009` med (`21.977` mean) |
| Nov 15 `diag_close` | `4096` | `[4,1,0,1,1]` | `16.918` (`59.108`) | `16.134` mean (`61.980`) | `—` | `23.914 + 19.805 = 43.719` | `0 / 0` | `44.063` med (`44.082` mean) | `13.762` med (`16.647` mean) |
| Nov 15 `diag_close` | `4096` | `[4,2,0,2,2]` | `16.927` (`59.078`) | `16.265` mean (`61.480`) | `—` | `23.211 + 22.977 = 46.188` | `0 / 0` | `44.072` med (`44.076` mean) | `13.828` med (`16.183` mean) |
| Nov 15 `diag_close` | `32768` | `[4,2,0,2,2]` | `15.837` (`63.145`) | `15.177` mean (`65.889`) | `—` | `23.859 + 21.844 = 45.703` | `0 / 0` | `48.299` med (`48.357` mean) | `13.594` med (`16.169` mean) |
| `autoreg_sweep` (`192` tok) | `4096` | `[5,2,0,1,1,0]` | `17.173` (`58.231`) | `16.953` (`58.985`) | `69.947` | `18.755 + 28.698 = 47.453` | `0 / 0` | `44.074` | `13.615` |
| `autoreg_sweep` (`192` tok) | `4096` | `[6,2,1,1,1,15]` | `17.276` (`57.885`) | `17.012` (`58.781`) | `69.195` | `18.458 + 26.276 = 44.734` | `903 / 3015` | `44.076` | `13.470` |
| **`autoreg_sweep` Best `4K`** | **`4096`** | **`[6,2,0,2,2,20]`** | **`17.390` (`57.505`)** | **`17.130` (`58.378`)** | **`68.563`** | **`18.583 + 28.234 = 46.818`** | **`0 / 0`** | **`44.085`** | **`13.120`** |
| `autoreg_sweep` (`192` tok) | `32768` | `[5,2,0,1,1,0]` | `15.938` (`62.743`) | `14.364` (`69.620`) | `120.283` | `18.453 + 27.516 = 45.969` | `0 / 0` | `48.357` | `13.278` |
| **`autoreg_sweep` Best `32K`** | **`32768`** | **`[6,2,1,1,1,15]`** | **`16.215` (`61.670`)** | **`15.936` (`62.752`)** | **`74.220`** | **`18.078 + 25.995 = 44.073`** | **`793 / 2646`** | **`48.349`** | **`13.156`** |

Table 4 isolates the exact **per-phase hardware cycle breakdown** (`Mcyc` @ `~985 MHz` AICLK) from `results/mk41/autoreg_sweep_results.json` and our Nov 14 pre-fix DMK profiler baseline:

| Phase (`M` Telemetry Counter) | Nov 14 Early DMK (`4K`) | Nov 15 Best `4K` (`[6,2,0,2,2,20]`) | Nov 15 Best `32K` (`[6,2,1,1,1,15]`) | What Executes on Hardware During Phase |
| :--- | :---: | :---: | :---: | :--- |
| `embed` | `0.130` | `0.132` | `0.132` | Token embedding fetch + `TokenRecord` intake / RoPE+Engram bcast |
| `attn` | `18.675` | `17.956` | `22.438` | Pre-attention RMSNorm/mHC, P3/P5/P6 matvecs, Q/KV norms, RoPE, Indexer, 20-core Attn |
| `wo_ab` | `6.650` | `6.530` | `6.370` | `wo_a` + `wo_b` matvecs, `5`-hub `AG_FUSED_ATOMIC` AR1, `HC_MIX`, FFN RMSNorm |
| `router` | `5.333` | `3.163` | `3.117` | `ffn.gate` (`OP_MV_RS8`), `shared.w1/w3`, `OP_ROUTER_SCORE`, Role `S` top-6 + D2H pick emit |
| `mx_w13` | `7.171` | `6.557` | `6.552` | `OP_MX_DECODE` + `w13` MX matvec + `SwiGLU` + `shared` combine across 54 MX cores |
| `mx_w2_ar` | `11.674` | `8.658` | `8.653` | Routed `w2` + `shared.w2`, 10-slot gang reduce, `5`-hub AR2, `OP_AR_SUM + OP_HC_MIX` |
| `head` | `1.070` | `1.089` | `1.087` | `L40` final RMSNorm, `[5120 -> 129,280]` split LM head, 8-chip distributed argmax |
| **Non-Poll On-Chip Subtotal** | **`50.703` (`19.72 tok/s` cap)** | **`44.085` (`22.34 tok/s` cap)** | **`48.349` (`20.37 tok/s` cap)** | **Pure device compute ceiling if PCIe misses hide completely!** |
| **`poll_ready`** | `11.841` (`12.81` mean) | **`13.120`** | **`13.156`** | Idle Role `S` spin waiting on `{AUX}` `READY[slot]` (`23%` of total token time!) |
| **Total Device + Host Wall** | `63.92 ms` (`15.65 tok/s`) | **`58.38 ms` sust (`17.13 tok/s`)** | **`62.75 ms` sust (`15.94 tok/s`)** | Measured token interval including `~985 MHz` AICLK & `~0.3–1.2 ms` host loop |

```mermaid
xychart-beta
    title "On-Chip Cycle Budget Breakdown (Mcyc @ ~985 MHz) Across DMK Milestones"
    x-axis ["Nov 14 DMK (4K)", "Nov 15 No-PF (4K)", "Nov 15 Best (4K)", "Nov 15 Best (32K)", "Proj Patches 1-6 (4K)"]
    y-axis "Million Cycles (Mcyc)" 0 --> 70
    bar [50.70, 43.62, 44.09, 48.35, 39.50]
    line [62.54, 65.60, 57.21, 61.51, 45.00]
```

*(In the chart above, bars represent pure non-poll on-chip compute `embed + attn + wo_ab + router + mx_w13 + mx_w2_ar + head`, while the line plots total device cycles inclusive of `poll_ready`; see Section 5.1 for the analytical "Proj Patches 1–6" breakdown.)*

Look closely at the physical insight revealed by comparing `diag_close`'s `[0,0,0,1,1]` (`pf=0`) against `autoreg_sweep`'s `[6,2,0,2,2,20]`:
- Even with **zero prefetching** (`[0,0,0,1,1]`), pure on-chip non-poll compute is **`43.591 Mcyc` (`~44.3 ms` @ `985 MHz` = `22.6 tok/s` hardware ceiling!)**, and even adding `pf_cfg` overhead leaves `4K` non-poll compute at **`44.085 Mcyc` (`22.34 tok/s`)** and `32K` at **`48.349 Mcyc` (`20.37 tok/s`)**.
- **The entire gap between `17.39 tok/s` and `22+ tok/s` is `13.12 Mcyc` of `poll_ready` stall!** Look at `misses_per_tok = 46.818` (`18.583` demands + `28.234` prefetches) at `enqueue_gbps = 34.16 GB/s` (`25.42 ms` total wire time for `880 MB/tok` across 8 chips): **total wire time (`~25.4 ms`) is already half of the `~44 ms` compute window**, yet `poll_ready` still eats `13.12 Mcyc` because of *when* and *how* speculative prefetches clog CQ1 ahead of urgent demands.

### 4.3 Measured `DSpark` 14B On-Card Speculative Drafter (`dspark_trace_bench_out.json`)

Separately on the traced `v6` engine, we built and silicon-verified **DSpark**, a co-resident 14B dense speculative drafter (`3` Markov/MTP layers `[37, 38, 39]`, `128` experts `top-3`, `dspark_block_size = 5`) that predicts `K = 5` draft tokens in a single traced graph without host model computation (`cpu_model_flops = 0`):

- **Co-Residency & Verification Parity:** `DSpark` weights, KV ring, and trace arenas add only **`0.606 GB/chip`** (`3,220` co-resident MX slots retained in `dspark_trace_bench_out.json`). On 6-row multi-token verification vs single-row decode, `verify_6row_vs_decode` achieved **`6/6` argmax match** (`row_kl = 1.8e-5 .. 0.0302`); against CPU oracle steps, `oracle_steps_npz` achieved **`24/24` decisive prefix matches** (`26/30` total, `step1_mean_kl = 0.003177`).
- **Component Latency (`microbench_traced_ms`):** `draft_k5_only` = **`20.722 ms` p50** (`mean 20.742 ms`, `3.78 ms/step` amortized draft); `fused_append4_and_draft_k5` = **`21.231 ms` p50** (`mean 21.224 ms`); `append_4rows_sync` = **`1.327 ms` p50**. Even weighed down by an **`182.339 ms` p50** `ttnn` op-by-op verify pass, `DSpark K=4/K=5` (`tau = -1.2`) achieved **`14.51 tok/s` (`1.941×` over `7.48 tok/s` plain `S1`)** on `unseen_code` (`24/24` exact match, **`alpha_per_verify = 3.143`**) and **`12.58 tok/s` (`1.713×` over `7.35 tok/s`)** on `heldout_chat` (`24/24` exact match, **`alpha_per_verify = 2.556`**).

---

## 5. Cycle Physics & Analytical Roadmap Beyond 20 tok/s (Projected / Unimplemented)

> **Status Disclosure:** Every optimization in Sections 5.1 and 5.2 is an **analytical / unimplemented engineering projection** grounded in the measured cycle counts of Section 4 (`results/mk41/autoreg_sweep_results.json` and `results/mk41/dspark_trace_bench_out.json`) and inspected line-exact bottlenecks across `mk/kernels/dmk/` and `mk/engine/decode/`. None of Section 5 has yet been executed or gated as an end-to-end verdict.

### 5.1 Closing `M = 1` From `17.39 tok/s` (`57.5 ms`) to `>= 20.8 tok/s` (`<= 47 Mcyc`)

Inspection of the frozen Nov 15 codebase pinpointed **six surgical optimizations** (derived directly from Table 4's `57.21 Mcyc` cycle ledger) and two architectural schedule tweaks:

1. **Patch 1 — All-Rank Margin Filter & Non-Blocking Urgent CQ Scheduling (`~7–8 Mcyc` projected saving in `poll_ready`):** In `s_policy.hpp:298–299`, ranks `r < 3` unconditionally bypass the `min_top6` runner-up margin guard (`margin_milli = 20`), emitting speculative prefetches (`28.2/tok`, `2,646` `cancel_late` drops when `pf_cancel=1`) despite attention-output perturbations of `0.04..0.12` on router logits. Meanwhile, `_cq_writer_loop` in `dmk_runner.py:1255–1285` calls synchronous `ttnn.event_synchronize` (`_drain_cq`) whenever a second prefetch sits in flight, blocking urgent `DEMAND` misses from preempting the CQ. Gating *all* `r < 6` ranks on `min_top6` (`35–140` milli-unit threshold sweep) and replacing blocking prefetch drains with non-blocking `ttnn.event_query` preemption eliminates CQ head-of-line blocking behind unneeded speculative transfers.
2. **Patch 2 — Pre-Issue `OP_MX_DECODE` Before BabyRISC Outlier Scan (`~1.0–1.3 Mcyc` saving):** Inside `mx_worker_brisc_w13` (`dmk_prod_common.hpp:555–575`), BabyRISC currently scans `2,560` activation words (`split_mx_outliers_brisc`) *before* pushing Half-0 `OP_MX_DECODE` to TRISC. Because `OP_MX_DECODE` depends only on `CB_mx_stage` / `CB_MX_SC` (streamed by NCRISC upon `MSLOT_WO_BCAST`), issuing Half-0 `OP_MX_DECODE` first overlaps TRISC LUT unpack/pack directly with BabyRISC's scan.
3. **Patch 3 — `2×` `OP_MX_DECODE` Span Fusion (`extra_reps`) + Role `Q` 8-Tile `SyncFull` (`~2.0–2.5 Mcyc` saving):** Collapsing paired `OP_MX_DECODE` control records across two spans (`extra_reps = 1`, sharing a single preamble and `mb_push_t2_to_t0` mailbox handshake) eliminates `280` `CB_CTRL` round-trips and `TTI_REPLAY` reloads per token across the 54 MX cores, while Trap-2-safe `8`-tile `SyncFull` LUTs (`idst = 0..3` then `4..7`) halve Role `Q`'s `Dst` sync stalls (`4,640 -> 2,320`).
4. **Patch 4 — `8`-Tile Local MX Stage Batch (`~0.5 Mcyc` saving, `0 B` IRAM growth):** Expanding double-buffered local `cb_stage` writes in `dops.hpp:686, 848` from `4` to `8` pages (inside the existing `16`-page CB) halves `4,640` NCRISC TRID barriers per token with zero code expansion against the `16 KiB` NCRISC IRAM limit.
5. **Patch 5 — 5-Hub Parallel `OFF_PRED_ACT` + Overlap-Only `write_hub_row_mhc_overlap` (`~0.7 Mcyc` saving):** Having all 5 `R` hubs unicast their `2,048 B` slice in staggered order directly to all 24 `W` cores (`CNT_AUX_RING0` barrier = `5`) removes `R0`'s `245 KB` serial gather-scatter bottleneck and trims `tile32_bf16_to_rows` unpacking to active overlapping rows only (`128–640` vs `1,024` elements).
6. **Patch 6 — Synthetic `0x8000` `32K` Tie-Break Artifact (`~3.5 Mcyc` at `32K`) + `L=20` Block Overlap:** Zero-filling unpopulated KV slots (`dmk_store.py:539 zero_kv()`) in synthetic `32K` microbenchmarks creates `32,640` all-zero `ik` keys (`bf16_key(0) = 0x8000`) that saturate `merge_cand_blocks_2048`'s histogram tie-breaker (`+3.5 Mcyc`, absent under real `haystack_ids.npy` or full `CED` prefill). Overlapping `W0`'s `S_TOP512_RING` (`3,072 B`) send ahead of `merge_peer_blks`, replacing sequential `0..84` warm-pool slot priming in `_prepare_warm_pool(prio_orders)` with corpus frequency ordering (`~78% -> ~85%` warm hit rate), and ordering `ffn.gate` (`J=2`, `~0.85 ms`) *before* `shared.w1/w3` (`~4.5 ms`) to create a `~112 us/layer` intra-layer DMA shadow projects `4K` / `32K` `M = 1` steady decode well below **`47 Mcyc` (`>= 20.8 tok/s`)**.

### 5.2 Fusing `DSpark` (`K = 5`) + `DMK` (`M = 6`) for `29–39 tok/s`

Even at `21 tok/s`, `M = 1` `DMK` uses only **`1` of `32` rows (`3.1%`)** of every Wormhole `[32×32]` Tensix tile. Extending `DMK` from `M = 1` to `M = 6` valid rows (`1` root + `5` draft tokens packed inside the *same* `[32×32]` tile) transforms speculative verification:

- **Resident Matvecs Streamed Once Across 6 Tokens (`0` Extra Cycles):** Streaming `1.77 GB` of `residents` + `head` from GDDR6 happens **once** per 6-token verify batch instead of 6 times, executing the exact same `mm_block` instructions (`0` extra matmul cycles on `[6×32] × [32×32]`).
- **Routed Expert Sharing Across Consecutive Tokens:** Across 6 consecutive tokens (`54 × 6` slots), active expert sets overlap significantly (`~42–50%` redundancy, yielding `~19–22` unique routed experts/layer rather than `36`), amortizing both GDDR6 MX compute (`+~9 ms`) and PCIe cold misses per accepted token.
- **Projected Throughput:** Summing base `50.7 ms` compute plus `~15.5 ms` multi-row attention, ring (`6 × 2560 B` = `30 KB`), and union MX delta yields an analytical **`~66.2 ms` `DMK` `M = 6` verify pass**. Paired with our **measured** **`21.23 ms` `DSpark K = 5` trace** (`0.606 GB/chip` co-resident footprint leaving `> 3,120` warm MX slots) and **measured** `alpha = 2.556–3.143` (emitting `2.56–3.56` tokens per `87.4 ms` cycle):
  $$\text{Projected Sustained Throughput} = \frac{2.56 \text{ to } 3.56 \text{ tok}}{21.23\text{ ms} + 66.2\text{ ms}} = \mathbf{29.2\text{ to }40.7\text{ tok/s}}\quad (\mathbf{24.5\text{–}34.2\text{ ms/tok}})$$
  achieving lossless exact target greedy equivalence because verify runs full target BF16/FP32-accumulate weights.

---

## 6. Direct Answers to Nov 3 Tenstorrent Questions & Upstream Recommendations

### 6.1 Concrete Technical Answers to the Five Nov 3 Questions (`README.md`)

1. **Q1 (Collectives — why `all_gather + sum` took `270 us` twice/layer for a `5120`-wide row):**  
   Stock `ttnn` padded `[1, 5120]` rows into `[32, 5120]` tiles (`32×` byte amplification). Standalone unpadded row-major `all_gather` + `to_layout` + `sum` (`T025`) dropped to `62.5 us` (`18.5 us` AG + `44 us` local ops). In `DMK`, we eliminated the remaining local overhead and padding altogether by partitioning `[5120]` across `5` Role `R` hubs (`2,048 B` each = `1` fabric packet) using `AG_FUSED_ATOMIC` (`fabric_c.hpp`) + inline `OP_AR_SUM`. Across 40 layers, `wo_ab` total (including both `wo_a`, `wo_b`, `AR1`, `HC_MIX`, and FFN norm) now takes `6.530 Mcyc` (`~163 us/layer` combined).
2. **Q2 (`rms_norm` — `174 us` at width `5120` in `HiFi4 + FP32`):**  
   Residual streams carry massive channel spikes (`max 374` vs `rms 7`), breaking stock `ttnn.rms_norm` (`T08` / `FINDINGS.md #1`: `3.3%` median / `17%` worst error, and `2.79 MB` CB overflow at width `20,480`). `DMK` shards `5120` elements across `R0..R4` (`1024` per hub = `1` dense `32×32` FP32 tile), fusing `HC` pre-collapse and partial sum-of-squares (`OP_HUB_PRE_SUMSQ`), reducing only 5 scalars (`OP_R0_RSTD`) on `R0`, and applying norm weights locally (`OP_RMSNORM`) across all 5 hubs concurrently.
3. **Q3 (Host data-dependent decisions inside a token — expert routing & paging):**  
   Splitting the `8×8` grid into `{MK}` (`63` cores) + `{AUX}` (`1` core at `(7,0)`) under 1 Command Queue (`T120`) enables zero-stall asynchronous host collaboration: `IO (2,0)` streams layer top-6 expert picks (`D2H_TAG_PICKS`) over `D2HSocket` while `DMK` continues resident compute, and `k15_pager.cpp` feeds demanded/speculative MX slots via `{AUX}` CQ1 + `ttnn.record_event(..., sub_device_ids=[aux_id])` NOC barriers into Role `S`'s `READY` ring. Remaining `poll_ready` stalls stem solely from speculative prefetch queue-blocking (addressed by Patch 1), not from breaking device execution.
4. **Q4 (Mesh Open — why `FABRIC_1D_RING` was required even for `1×1` meshes):**  
   On our `4× n300` physical topology (`x-whqb`), `tt-metal v0.81`'s topology solver relies on fabric config initialization to map Ethernet-bridged `R` chips cleanly, and cold-boot 1-lane QSFP-DD training (`T121`) triggers `TT_FATAL: Expected 2 routing planes` under `STRICT_INIT`. Passing `FabricReliabilityMode.RELAXED_INIT` resolves the 1-plane `1×8` ring reliably; furthermore, because `ttnn.close_mesh_device()` retains UMD `CHIP_IN_USE` locks in `MetalContext` (`T118`), distinct `1×1` and `1×8` mesh sessions must execute in separate child processes.
5. **Q5 (Two speeds — `162 ms` vs `174 ms` 7% oscillation in Nov 3 runs):**  
   In `results/runs_16.txt`, identical traced runs bimodalized at `~162 ms` vs `~174 ms`. Three measured hardware effects explain variance on the legacy host-traced path: (a) `AICLK` settles near `~984–986 MHz` with `5–11%` sustained HiFi2–4 trace vs eager variance (`T015`, `T037`, `T038`: up to `10%` single-shot `ttnn.matmul` variance across identical runs), and (b) 6-channel vs 2-channel host DDR5 page allocation (`384–512 GiB` threshold, `T119`) alters host DMA buffer staging speed. Once converted to the autonomous `DMK` megakernel, pure device compute cycle counts stabilized within **`< 0.2%` run-to-run variance** (`6.551–6.557 Mcyc` `mx_w13`, `1.087–1.089 Mcyc` `head`), demonstrating that device execution itself is cycle-deterministic.

### 6.2 Five Concrete Upstream Recommendations for `tt-metal`, LLK, and UMD

1. **Unify or Strongly Type `LocalCBInterface` Address Units:** Having `fifo_limit` / `fifo_wr_ptr` silently represent **bytes** on `BRISC`/`NCRISC` and **16-byte words** on `TRISC` (`dataflow_api.h:327`) is an architectural footgun that caused silent out-of-bounds DMA corruption past 12K context. Typed wrappers (`bytes_addr()` / `words16()`) or unified byte semantics across all 5 RISCs would prevent silent L1 corruption.
2. **Document FPU 8-Lane Shared-Exponent & `rwc_dst` 4-Tile Hardware Boundaries:** Expose Wormhole's 8-element K-group exponent sharing (`T108`) and `ADDR_MOD_2` `256`-row (`4`-tile) `rwc_dst` counter wrap (`Trap 2`) explicitly in LLK headers/assertions (`_llk_math_eltwise_sfpu_start_`), and evaluate native `[1×32]` unaligned/channel-scaled unpacker support for outlier-heavy LLM activations.
3. **Lightweight Sub-Device NOC Fence Without Full `record_event` Allocation:** Streaming heterogenous H2D DRAM payloads followed by L1 doorbells from `{AUX}` CQ currently requires allocating and syncing `ttnn.record_event` per micro-batch (`Trap 1`) to enforce bank-DRAM write visibility before L1 semaphore delivery. An inline CQ `NOC_WR_BARRIER` command would cut host overhead and simplify Patch 1's preemption.
4. **First-Class Unpadded `[1, D]` Row-Major `AllReduce` / `AllGather` Primitives:** Exposing `1×N` Ethernet-ring collective ops directly on `[1, D]` row-major L1 tensors (`2,048 B`–`10,240 B` payloads without 32-row tile padding) would eliminate the `32×` bandwidth tax for every `M = 1` MoE/dense LLM on Wormhole meshes (`T025`).
5. **Simulator Unpacker Parity & `MetalContext` Process Teardown:** Resolving `TEN-3868` dummy `UNPACR` incompatibilities (`ZeroWrite2=1`, `CfgContextId=1` on `UnpackToDestFp32`, `T082/T095`) inside `ttsim`, releasing `CHIP_IN_USE_*_PCIe` locks cleanly on `close_mesh_device()` (`T118`), and defaulting relaxed multi-plane recovery on asymmetric QSFP-DD links (`T121`) would eliminate the primary SDK friction encountered during bring-up.

---

## Appendix A: Silicon-Verified Component Families & Reproducibility Index

Table 5 inventories the 11 C++/LLK kernel families verified independently on the 8-chip Wormhole mesh prior to full 40-layer megakernel integration:

| Kernel Family | Source Path (`mk/kernels/`) | Measured Performance & Fidelity on 8× Wormhole B0 |
| :--- | :--- | :--- |
| Resident Matvec + mHC | `matvec/{mv_w.cpp,mv_red.cpp,mv_dm.hpp,mv_ops.hpp}` | **`257.46 GB/s/chip`** (`bf16`), **`249.51 GB/s/chip`** (`bfp8`), bit-exact vs `whemu` |
| MXFP4 Experts (`w13/w2`) | `mx/{mx_expert.cpp,mx_k2.hpp,mx_reader.cpp,mx_unit.cpp}` | **`168.72 us`** (`53` standalone workers; expanded to `54` incl. Role `Q` in `DMK`), **`243.01 cyc/tile`**, bit-exact |
| 1×8 Ring CCL | `ccl/{ccl_c.cpp,ccl_p.cpp,ccl_sum.cpp,ccl_proto.hpp}` | **`19.41 us`** (`20 KB fp32` AR p50), **`7.12 us`** (`1 KB` AG p50), `1.05M` iters `0` hangs |
| Smallops (`RMSNorm/Sinkhorn/RoPE/SwiGLU`) | `smallops/{k08_ops.cpp,k08_brisc.cpp,sops_sfpu.hpp}` | **`15.68 us`** 20-iter quad Sinkhorn; bit-exact top-6 router & `E4M3×E8M0` Engram dequant |
| Decode MLA Attention | `attn/{attn_block.cpp,attn_common.hpp,attn_sfpu.hpp}` | **`7.43 us`** core attention (`512` comp + `512` window KV), `s4_row_p99 = 0.0040` |
| Hierarchical Indexer | `indexer/{idx_kernel.cpp,idx_c_ag.cpp,idx_sfpu.hpp}` | **`0.258 ms`** at `128K`, **`0.604 ms`** at `1M` synth, `s6_tieadj_overlap_min = 1.0` |
| PCIe H2D Expert Pager | `paging/{k15_pager.cpp,s_ctrl.cpp,seg_ctrl.cpp,io_relay.cpp}` | **`41.93 GB/s`** under load, `24.23 ms/tok` DES, `0` tag/CRC errors across `10,080` steps |
| Prefill Grouped MoE TP | `moe_tp/{moe_tp.cpp,moe_tp_common.hpp}` | **`34.08 TFLOP/s/chip`**, `15/15` cases bit-exact vs `whemu`, `s10_row_p99 = 0.0048` |
| Prefill MLA + Indexer | `pattn/{pattn_ops.cpp,pattn_satt.cpp,pattn_sfpu.hpp}` | **`0.9966 ns/pair/chip`**, `gidx_exact_set_frac = 1.0`, `s7_rowhead_max = 0.0044` |
| Prefill Dense + CCL Overlap | `pgemm/{pgemm_ccl.cpp,pgemm_c.cpp,pgemm_g_dm.cpp,pgemm_g_tr.cpp}` | **`35.76 TFLOP/s/chip`**, **`18.06 GB/s/chip`** RS, **`22.02 GB/s/chip`** AG |
| R1 Activation/KV Quant | `fq/{fq_ops.cpp,fq_push.cpp,fq_sfpu.hpp}` | **`0` diffs** vs reference across `act_quant`, `fp4_idx`, `fp4_ckv`, and LoFi matmul fusion |
| Full 40-Layer + Head `DMK` | `dmk/{dmk_main.hpp,cops.hpp,dops.hpp,fabric_c.hpp,host_io.hpp,s_policy.hpp,u2d_fp32.hpp,rs8_mv.hpp,dmk_role_*.hpp}` | **`17.390 tok/s` med / `17.130 tok/s` sust (`4K`)**, **`16.215` / `15.936 tok/s` (`32K`)**, **`0.992973` `G2a`**, `0` CPU FLOPs |

### Authoritative Evidence Files
- Nov 3 Release Baseline: `results/{bench_real_16.json, bench_real_128.json, bench_layer.json, bench_ops.json, gate_512.json, runs_16.txt}`
- Nov 13 Golden Fidelity Verdict (`G2a`): `results/mk41/dmk_g2g3_verdict.json` (`verdict_sha256: 04542bd8b4cd6c8a1724b85a37c7cc6503ec180b31fec47d6abe3bdb68579a7f`)
- Nov 14–15 Post-Fix Gate B & Paging Integrity: `results/mk41/diag_close_verdict.json`
- Nov 15 Autoregressive `4K` & `32K` Sweep (`192` tokens): `results/mk41/autoreg_sweep_results.json`
- Co-Resident `DSpark` Trace Microbenchmarks: `results/mk41/dspark_trace_bench_out.json`
- Hardware Plan, Contracts & Silicon Traps: `mk/engine/plan/{c04_plan.json, mk41_plan.h, c05_paging_policy.json, CONTRACTS.md}`, `docs/TRAPS_CATALOG.md`, `FINDINGS.md`

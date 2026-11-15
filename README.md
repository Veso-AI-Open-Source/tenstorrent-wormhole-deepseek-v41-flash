# DeepSeek-V4.1-Flash (552B MoE + 196B Engram) on 8x Tenstorrent Wormhole B0 (`MK41`)

**`17.13 tok/s` sustained (`17.39 tok/s` median)** at `4K` context (`58.38 ms` / `57.51 ms`), **`15.94 tok/s` sustained (`16.22 tok/s` median)** at `32K` — a **`4.8x` speedup** over our November 3 Python/TT-NN baseline (`3.6 tok/s`), running **`100%` on silicon (`0` CPU/GPU model FLOPs)** across **`8x` Wormhole B0 chips (`4x n300`, `504` Tensix cores, `2,472` RISC-V threads)** via a **persistent 64-core C++ Decode Megakernel (`MK41`)**.

- **Pure on-chip decode compute:** **`44.085 Mcyc` (`~44.1 ms`)** non-poll device compute across all `40` layers + LM head at `4K`; the remaining `13.120 Mcyc` is exposed `{AUX}` expert-paging wait (`poll_ready`).
- **`1,048,576` (`1M`) native context:** Pure-TT `20L+20L` chunked encoder-decoder (`CED`) prefill + `CSA2` KV layout (`890 B/tok`) + persistent multi-turn prefix KV cache (`98.9%–99.7%` warm reuse in multi-turn conversations).
- **Verified silicon quality parity:** `top1_decisive = 1.000` (`KL = 0.016384`, `pf0_exact_match = 100/100`) on `e1` `cut256` ([`diag_close_verdict.json`](results/mk41/diag_close_verdict.json)); `top1_decisive = 0.992973` (`KL = 0.003214`) pooled across `1,886` tokens (`code`, `prose_en`, `prose_zh`, `chat`) in [`dmk_g2g3_verdict.json`](results/mk41/dmk_g2g3_verdict.json); `0` `slot_crc_errors`, `0` `ready_order_violations`, and `0` `rv9_violations`.
- **Full production serving stack:** Rust daemon [`overhangd`](daemon/overhangd.mk41.toml) (`:11545`) + OpenAI-compatible HTTP/SSE server [`engines/openai_server.py`](engines/openai_server.py) (`:8000/v1`) + Web Chat UI [`app/web_chat.py`](app/web_chat.py) (`:8080`) + GTK4 Desktop UI [`app/mk41_chat_gtk4.py`](app/mk41_chat_gtk4.py).

![DeepSeek-V4.1-Flash MK41 Live Serving on 8x Wormhole B0](docs/assets/mk41_live_current_state.png)

*Live session screenshot showing the production GTK4 / Web Chat stack served by persistent `MK41` (`allocated_kv_seq = 36,864`, `max_ctx = 1,048,576`, Turn 13 at `16.741 tok/s` steady decode, `7,553 ms` TTFT; Turn 14 reaches `17.409 tok/s`, and Turns 8–11 achieve `98.8%–99.7%` warm prefix KV reuse).*

---

> ### Technical Paper & Engineering References
> - **[`PAPER.md`](PAPER.md) / [`PAPER.pdf`](PAPER.pdf)** — *Technical Research Paper for Tenstorrent: Agentic Bare-Metal Kernel Engineering & Silicon Discoveries* (complete architecture, mathematical precision analysis, agentic engineering methodology, and upstream hardware/LLK recommendations).
> - **[`FINDINGS.md`](FINDINGS.md)** — Part I (original `tt-metal 0.10` findings `#1–#20`) and Part II (`tt-metal v0.81` & persistent DMK silicon discoveries `#21–#32` with byte-level proofs and register limits).
> - **[`docs/TRAPS_CATALOG.md`](docs/TRAPS_CATALOG.md)** — Consolidated public engineering catalog of Wormhole B0 hardware constants and software/LLK traps across BabyRISC & Circular Buffers, Matrix Engine & SFPU Precision, DRAM/L1/NoC Dataflow, Dispatch & Trace Memory, `1x8` Ring Fabric & CCL, PCIe H2D / Host Memory / L–R Chips, and Verification (`T001–T122` & `WH_TRAPS`).

---

## Measured Progression: Nov 3 v1 (Python / TT-NN) vs Nov 15 v2 (C++ DMK `MK41`)

On November 3, our initial release proved that a `552B` MoE + `196B` Engram checkpoint could run end-to-end on `8x` Wormhole B0 (`4x n300`) using `tt-metal 0.10` Python/TT-NN traced dispatch, reaching `5.7–6.2 tok/s` on repeated short loops and **`3.6 tok/s` median (`277 ms/tok`)** on diverse sequences (`1,024` max context). On November 15 (`tt-metal v0.81` + custom C++ LLK kernels + persistent 64-core Decode Megakernel `MK41`), every bottleneck from November 3 has been replaced by custom silicon primitives:

| Metric | Nov 3 (`v1`: Python / TT-NN) | Nov 15 (`v2`: C++ DMK `MK41`) | Delta / Notes |
| --- | --- | --- | --- |
| **Sustained `4K` decode** | `~3.3–3.6 tok/s` (at `<= 1K` ctx) | **`17.13 tok/s`** (`58.38 ms/tok`) | **`4.8x`** over v1 diverse median |
| **Median `4K` decode** | `3.6 tok/s` (`277 ms/tok`, `512` tok) | **`17.39 tok/s`** (`57.51 ms/tok`) | `p95 = 68.56 ms` ([`autoreg_sweep_results.json`](results/mk41/autoreg_sweep_results.json)) |
| **Sustained / Median `32K` decode** | N/A (capped at `1,024` ctx) | **`15.94 / 16.22 tok/s`** (`62.75 / 61.67 ms`) | `p95 = 74.22 ms` at `32K` |
| **Live single-token streaming** | No serving stack | **`16.74–17.41 tok/s`** steady | Real SSE chat at `36,864` KV span |
| **Host/TT-NN dispatch per token** | `~7,200` Python/TT-NN ops (`4` traces) | **`1` persistent megakernel + `{AUX}` H2D** | Eliminates host dispatch & trace splits |
| **Device active compute (40L)** | `~139 ms` (`3.471 ms/layer` x 40) | **`44.085 Mcyc` (`~44.1 ms`)** non-poll (`4K`) | `504` Tensix cores, `2,472` RISC-V threads |
| **Collectives (`all_reduce` / `all_gather`)** | `270 us` (`all_gather + sum`) | **`19.41 us`** (20 KB AR) / **`7.12 us`** (1 KB AG) | **`13.9x–37.9x`** faster unpadded `1x8` ring |
| **RMSNorm** | `174 us` standalone op | **Fused into Role `R` `FP32` hub** | Zero standalone round-trip |
| **On-chip MoE router & paging** | Host Python top-k + synchronous H2D | **Role `S` on-chip router + `{AUX}` async CQ** | Zero `slot_crc` / `ready_order` / `rv9` errors |
| **Max native context** | `1,024` tokens | **`1,048,576` (`1M`) tokens** | `20L+20L CED` + `CSA2` (`890 B/tok`) |
| **Prefix KV reuse (multi-turn)** | None | **`98.9%–99.7%` warm hit** | `272 B/row` `ckv` + `84 B/row` `ik` FP4 |
| **Quality (`KL` / `top1_decisive`)** | `98.2%` (`7/394` flips, `KL = 0.028`) | **`99.30%`** pooled (`1,886` tok, `KL = 0.003214`); **`100%`** `e1` `cut256` | `1.000` on `code` & `prose_en`, `0.996` `prose_zh`, `0.966` `chat` |
| **CPU / GPU model FLOPs** | `0` | **`0`** | Verified strict Silicon Purity |

---

## Cycle-Accurate `4K` & `32K` Decode Breakdown (`985 MHz` AICLK)

Measured directly with the autoregressive silicon sweep (`gen_tokens = 192`, `warm_len = 128`, non-synthetic context from `haystack_ids.npy`) archived in [`results/mk41/autoreg_sweep_results.json`](results/mk41/autoreg_sweep_results.json):

| Phase (`40` Layers + Head) | `4K` (`pf_cfg=[6,2,0,2,2,20]`) `Mcyc` | `32K` (`pf_cfg=[6,2,1,1,1,15]`) `Mcyc` | What Runs on Silicon |
| --- | ---: | ---: | --- |
| `embed` | `0.132` | `0.132` | Embedding lookup + Engram staging |
| `attn` | `17.956` | `22.438` | `CSA2` MLA decode (`q/k/v`, sparse indexer, FA2 softmax + `O`) |
| `wo_ab` | `6.530` | `6.370` | Attention output projection + shared/dense projections |
| `router` | `3.163` | `3.117` | Role `S` on-chip top-k router, LRU/prefetch policy, `{AUX}` demand/cancel queue |
| `poll_ready` *(exposed wait)* | `13.120` | `13.156` | Exposed `{AUX}` CQ `(7,0)` expert H2D paging wait (`46.82` misses/tok at `4K`, `44.07` at `32K`) |
| `mx_w13` | `6.557` | `6.552` | Routed MoE `W1`/`W3` + `SwiGLU` on MX slots |
| `mx_w2_ar` | `8.658` | `8.653` | Routed MoE `W2` + `1x8` ring `all_reduce` + Role `R` `FP32` residual/norm |
| `head` | `1.089` | `1.087` | Final RMSNorm + LM head vocab projection & `argmax`/logits |
| **Pure non-poll device compute** | **`44.085 Mcyc`** (`~44.76 ms` @ `985 MHz`) | **`48.349 Mcyc`** (`~49.09 ms` @ `985 MHz`) | Sum of all non-poll silicon phases |
| **Measured wall-clock / throughput** | **`58.378 ms` mean (`57.505 ms` med) = `17.13 / 17.39 tok/s`** | **`62.752 ms` mean (`61.670 ms` med) = `15.94 / 16.22 tok/s`** | End-to-end autoregressive step (`p95 = 68.56 / 74.22 ms`) |

*Note on the `4K -> 32K` `attn` delta (`+4.482 Mcyc`):* Using real haystack token IDs instead of synthetic all-zero KV caches already eliminated a **`+3.5 Mcyc`** `0x8000` tie-breaker stall discovered in synthetic `32K` tests (see [`FINDINGS.md#32`](FINDINGS.md)); the remaining `+4.482 Mcyc` reflects genuine `32K` KV indexer/attention work (`15.94` sustained / `16.22` median vs `17.13` / `17.39` at `4K`).

---

## Architecture & 11 C++ Silicon Kernel Families (`MK41`)

`MK41` replaces `~7,200` disjoint TT-NN host-dispatched ops/token with **11 purpose-built C++ LLK / BabyRISC kernel families** and the persistent **64-core 9-role Decode Megakernel (`DMK`, `~10,800 LOC`)**, coordinated with an asynchronous `{AUX}` Command Queue `(7,0)` expert pager and a `20L+20L` Pure-TT Chunked Prefill (`CED`) engine:

| Kernel Family | Path | Key Measured Silicon Performance & Role |
| --- | --- | --- |
| **`dmk`** (Persistent Megakernel) | [`mk/kernels/dmk/`](mk/kernels/dmk/) | 64-core / 9-role (`W`, `A`, `SPARE`, `R`, `Q`, `S`, `M`, `C`, `IO`) persistent decode engine across `504` Tensix cores (`2,472` RISC-V threads); `~10,800 LOC` (`54` MX workers incl. Role `Q`) |
| **`matvec`** | [`mk/kernels/matvec/`](mk/kernels/matvec/) | Harvesting-pinned DRAM bank readers achieving **`257.46 GB/s/chip`** (`BF16`) and **`249.51 GB/s/chip`** (`BFP8`) across all 12 banks/chip |
| **`mx`** | [`mk/kernels/mx/`](mk/kernels/mx/) | Custom MXFP4/INT4 dequantize-in-stream MoE expert FFN kernel at **`168.72 us`** across `53` standalone worker cores (`54` inside `DMK`) |
| **`ccl`** | [`mk/kernels/ccl/`](mk/kernels/ccl/) | Custom unpadded row-major `1x8` fabric ring collectives: **`19.41 us`** (`20 KB` `FP32` `all_reduce`) and **`7.12 us`** (`1 KB` `all_gather`, verified `1.05M` iters) |
| **`smallops`** | [`mk/kernels/smallops/`](mk/kernels/smallops/) | On-chip fused router, Top-K, Sinkhorn (**`15.68 us`**), RMSNorm (`FP32` hub), and RoPE primitives |
| **`attn`** | [`mk/kernels/attn/`](mk/kernels/attn/) | Multi-head Latent Attention (`CSA2`) decode kernel; **`7.43 us`** core MLA step |
| **`indexer`** | [`mk/kernels/indexer/`](mk/kernels/indexer/) | Sparse lightning KV indexer over Wormhole `L1`/`DRAM`: **`0.258 ms`** at `128K` context, **`0.604 ms`** at `1M` context |
| **`paging`** | [`mk/kernels/paging/`](mk/kernels/paging/) | Dual-path `{AUX}` H2D expert pager + `rv9` handshake (`41.93 GB/s` burst paging / `24.23 ms/tok` DES verified over `10,080` steps) |
| **`moe_tp`** | [`mk/kernels/moe_tp/`](mk/kernels/moe_tp/) | Tensor-parallel prefill MoE GEMM reaching **`34.08 TFLOP/s/chip`** |
| **`pattn`** | [`mk/kernels/pattn/`](mk/kernels/pattn/) | Chunked prefill MLA attention at **`0.9966 ns/pair/chip`** |
| **`pgemm`** | [`mk/kernels/pgemm/`](mk/kernels/pgemm/) | Dense prefill GEMM kernel reaching **`35.76 TFLOP/s/chip`** |
| **`fq`** | [`mk/kernels/fq/`](mk/kernels/fq/) | Float/block quantization parity kernels verified to **`0` diffs** against reference |

Supporting runtime & memory subsystems:
- **Zero-copy shared host stores ([`mk/harness/tools/store_holder.sh`](mk/harness/tools/store_holder.sh)):** Pre-allocated, `mlock`-backed `/dev/shm/mk41/mx` (`288.78 GB` packed routed experts) + NVMe-mmap Engram table (`202.8 GB`) mounted into a persistent long-lived store daemon so worker restarts attach instantaneously without duplicating host RAM.
- **Pure-TT `1M` Context (`CED` + `CSA2` + Prefix KV):** [`mk/engine/prefill/ced_prefill.py`](mk/engine/prefill/ced_prefill.py) splits prefill `20L+20L` cleanly inside Wormhole's `10.1054 GB/chip` shared DRAM arena (`12.8492 GB/chip` allocatable), writing `890 B/tok` `CSA2` KV (`272 B/row` `ckv` `16x32` block-FP4 + E5M2 scales; `84 B/row` `ik` `16x8` block-FP4 + E5M2 scales) tracked by [`mk/engine/longctx/prefix_kv.py`](mk/engine/longctx/prefix_kv.py).

---

## Quality Parity & Silicon Verification Summary

| Gate / Benchmark | Scope | Result (`CPU/GPU model FLOPs = 0`) | Evidence File |
| --- | --- | --- | --- |
| **`e1.cut256_pf0` / `pf410`** | `100` tokens (`4,242` MX slots), paging off vs on | **`top1_decisive = 1.000`**, **`KL = 0.016384`**, **`pf0_exact_match = 100/100`** | [`results/mk41/diag_close_verdict.json`](results/mk41/diag_close_verdict.json) |
| **Hardware integrity (`diag_close`)** | `504` cores, `2,472` RISC-V threads | `ok = 1`, `slot_crc_errors = 0`, `ready_order_violations = 0`, `rv9_violations = 0`, `timeouts = 0` | [`results/mk41/diag_close_verdict.json`](results/mk41/diag_close_verdict.json) |
| **`dmk_g2g3` Pooled Parity** | **`1,886` tokens** (`1,850` decisive) across 4 domains | **`top1_decisive = 0.992973`**, **`kl_mean = 0.003214`**, `median_step_ms = 85.953` | [`results/mk41/dmk_g2g3_verdict.json`](results/mk41/dmk_g2g3_verdict.json) |
| — `code` domain | `512` decisive tokens | **`top1_decisive = 1.000`**, **`KL = 0.000369`** | [`results/mk41/dmk_g2g3_verdict.json`](results/mk41/dmk_g2g3_verdict.json) |
| — `prose_en` domain | `512` decisive tokens | **`top1_decisive = 1.000`**, **`KL = 0.000038`** | [`results/mk41/dmk_g2g3_verdict.json`](results/mk41/dmk_g2g3_verdict.json) |
| — `prose_zh` domain | `507` decisive tokens | **`top1_decisive = 0.996055`**, **`KL = 0.002111`** | [`results/mk41/dmk_g2g3_verdict.json`](results/mk41/dmk_g2g3_verdict.json) |
| — `chat` domain | `319` decisive tokens | `top1_decisive = 0.965517`, `KL = 0.013634` *(see [`OP_MV_RS8`](mk/kernels/dmk/rs8_mv.hpp) fix note below)* | [`results/mk41/dmk_g2g3_verdict.json`](results/mk41/dmk_g2g3_verdict.json) |
| **Autoregressive `4K` / `32K` sweep** | `192` gen tokens (`128` warm), `haystack_ids.npy` | **`17.13 / 17.39 tok/s`** (`4K`), **`15.94 / 16.22 tok/s`** (`32K`) | [`results/mk41/autoreg_sweep_results.json`](results/mk41/autoreg_sweep_results.json) |
| **DSpark Speculative Draft Track** | Measured `K=5` silicon draft + acceptance replay | `draft K=5 + append4` **`p50 = 21.231 ms`** (`+0.606 GB/chip` DRAM, `3,220` MX slots); `alpha = 3.143` (`unseen_code`), `2.556–2.750` (`heldout_chat`) | [`results/mk41/dspark_trace_bench_out.json`](results/mk41/dspark_trace_bench_out.json) |

> **On the `chat` domain KL tail (`0.013634`) and `OP_MV_RS8`:** Profiling revealed that rare delimiter tokens in chat templates produce **`10x–50x` activation outliers** inside down-projected dense vectors (`mv_id == 12`). Because `OP_MV_SPLIT_HIFI2` groups 8 lanes under a single shared block exponent, one outlier lane truncates neighboring normal lanes. We designed and landed the zero-repack **`OP_MV_RS8`** (`rs8_mv.hpp`, per-channel scaling without weight re-layout) to eliminate that outlier tail without degrading the `1.000` `code` / `prose_en` parity.

---

## Current Verified Performance vs Next-Step Optimization Roadmap

We explicitly separate **what runs on silicon right now** from **measured/designed next-step optimizations**:

### Current Verified on Silicon (`Nov 15`)
- **`M=1` Decode:** **`17.13 tok/s` sustained (`17.39 tok/s` median)** at `4K`, **`15.94 tok/s` sustained (`16.22 tok/s` median)** at `32K`.
- **`DSpark` Standalone Draft (`K=5`):** **`21.231 ms` median** (`20.722 ms` draft-only, `+0.606 GB/chip` HBM/DRAM) verified on silicon against a Track A TT-NN `M=6` verify baseline (`182.339 ms`, delivering `14.51 tok/s` on `unseen_code` / `12.58 tok/s` on `heldout_chat` even before replacing TT-NN verify with `DMK`).

### Next-Step Roadmap
1. **`20.8+ tok/s` at `M=1` (`<= 47.0 Mcyc` total step):**
   - **Non-blocking `{AUX}` preemption & all-rank router gating** (`+7–8 Mcyc` saved from the `13.12 Mcyc` `poll_ready` wall): move early layer-`L` prefetch decision ahead of attention/projection overlap and keep router dispatch active without stalling all ranks behind slow slots.
   - **Pre-issue `OP_MX_DECODE` ahead of outlier split** (`~1.0–1.3 Mcyc`), **2x `OP_MX_DECODE` fusion + Role `Q` 8-tile `SyncFull`** splitting `rwc_dst` cleanly at `idst = 4` (`~2.0–2.5 Mcyc`, avoiding Wormhole's 4-tile `ADDR_MOD_2` wraparound), **8-tile local MX stage batching** (`~0.5 Mcyc`), and **5-hub parallel `OFF_PRED_ACT` reduction** (`~0.7 Mcyc`).
   - **Ring overlap in attention (`L=20`)** to keep `32K` throughput close to `4K`.
2. **`29–39 tok/s` via `DSpark K=5` + Co-Resident `DMK M=6` Verify:**
   - Replacing the `182.34 ms` TT-NN Track A verifier with a co-resident `DMK M=6` parallel verify pass (`~66.2 ms`, reading `3,120–3,220` warm MX slots once for `6` tokens) paired with our already-measured **`21.23 ms`** `DSpark K=5` drafter (`~87.4 ms` per draft+verify cycle at `alpha = 2.56–3.14` accepted tokens/step) projects **`29–39 tok/s`** effective decode throughput.

---

## Nov 3 Questions for Tenstorrent — Status & Upstream Follow-ups

In our November 3 release, we listed five open questions for Tenstorrent. Here is what we **solved ourselves in bare-metal C++** vs **what remains open upstream in `tt-metal` / Wormhole hardware**:

| Nov 3 Question | Status | What Happened (`v1 -> v2`) |
| --- | --- | --- |
| **1. `270 us` `all_gather+sum` & CCL packetization overhead** | **Solved ourselves** *(in `MK41`)* | Bypassed TT-NN `all_reduce` / `all_gather` overhead with custom unpadded row-major `1x8` ring CCL kernels ([`mk/kernels/ccl/`](mk/kernels/ccl/)) and `1x8` `FABRIC_1D_RING` persistent DMK links: **`7.12 us`** (`1 KB` AG) and **`19.41 us`** (`20 KB` `FP32` AR). |
| **2. `174 us` standalone `rms_norm`** | **Solved ourselves** *(in `MK41`)* | Fused RMSNorm directly into the persistent DMK **Role `R` `FP32` hub**, overlapping with ring reduction and eliminating standalone DRAM/CB round-trips. |
| **3. Host MoE router sync & persistent megakernel** | **Solved ourselves** *(in `MK41`)* | Implemented on-chip **Role `S` top-k router** + **async `{AUX}` CQ `(7,0)` expert pager** + **64-core persistent DMK** — zero host dispatch inside the 40-layer decode loop. |
| **4. Bimodal `162 ms / 174 ms` idle/clock transition** | **Open upstream** *(hardware/UMD)* | Still observable if idle gaps allow `AICLK` / power governors to step down; mitigated in `MK41` by keeping the persistent daemon/decode heartbeat active at `985 MHz`. |
| **5. `HiFi4 + fp32 Dst` precision, TRISC/CB traps, & `{AUX}` barriers** | **Open upstream for Tenstorrent** | See below: 4 concrete upstream items remain for Tenstorrent compiler, LLK, and UMD teams. |

### Specific Open Items for Tenstorrent (`tt-metal v0.81` / Wormhole B0)
1. **`HiFi4 + fp32_dest_acc_en` hardware/LLK bug (`tt-metal #38306`):** `HiFi4` with `fp32 Dst` drops precision/corrupts outputs; we use `HiFi3 + fp32 Dst` across sensitive projections. Also note Wormhole packer's `RNA` (round-nearest-away) tie-breaking vs IEEE/PyTorch `RNE`.
2. **BabyRISC vs TRISC `LocalCBInterface` unit mismatch (`fifo_limit` / `fifo_size`):** BabyRISC headers scale `LocalCBInterface` CB fields by `<< 4` (16B words -> bytes), silently overflowing `32-bit`/signed offsets past **`pos >= 12,289`** (`32K` context deadman at `cb_end = 23.7 MB`). See [`FINDINGS.md#21`](FINDINGS.md).
3. **`ADDR_MOD_2` `rwc_dst` 8-bit 4-tile wraparound + `{AUX}` CQ `(7,0)` NOC overtaking:** `rwc_dst` silently wraps every **`256` rows (`4` tiles)** inside 8-tile `FP32 Dst` SFPU LUT loops, and a small L1 H2D write (`16 B` `ready_ts`) on `{AUX}` CQ `(7,0)` can overtake an immediately preceding 12-bank DRAM write (`235 KB` `mx_slot_ts`) without `ttnn.record_event(..., sub_device_ids=[self.aux_id])`. See [`FINDINGS.md#22`](FINDINGS.md), [`FINDINGS.md#23`](FINDINGS.md), and [`docs/TRAPS_CATALOG.md`](docs/TRAPS_CATALOG.md).
4. **Single-device `FABRIC_1D_RING` mapper & `close_mesh_device` UMD lock lifetime:** Opening `1x1` diagnostics under/after `FABRIC_1D_RING` encounters mesh-mapper constraints (`RELAXED_INIT` vs `FABRIC_1D_RING`), and `close_mesh_device` retains the process-wide UMD `/dev/shm/CHIP_IN_USE_*` singleton lock until process exit. See [`docs/TRAPS_CATALOG.md`](docs/TRAPS_CATALOG.md).

---

## Repository Structure

```text
├── README.md                          # This file
├── PAPER.md / PAPER.pdf               # Technical Research Paper for Tenstorrent
├── FINDINGS.md                        # Part I (tt-metal 0.10 #1-#20) + Part II (v0.81 DMK #21-#32)
├── CREDITS.md / LICENSE               # Apache-2.0 licence & credits
├── run.sh / docker/Dockerfile         # Container launcher & runtime image recipe
├── docs/
│   ├── TRAPS_CATALOG.md               # Wormhole B0 + tt-metal v0.81 traps catalog (T001-T122, WH_TRAPS)
│   └── assets/
│       └── mk41_live_current_state.png
├── mk/
│   ├── kernels/                       # 11 C++ kernel families + 64-core DMK + census/vendor
│   │   ├── dmk/                       # dmk_main.hpp, cops.hpp, dops.hpp, rs8_mv.hpp, roles A/W/R/S/MCIO
│   │   ├── {matvec,mx,ccl,smallops,attn,indexer,paging,moe_tp,pattn,pgemm,fq}/
│   ├── engine/                        # Python host runtime, DMK program builder, CED prefill, longctx, serve
│   │   ├── decode/                    # run_decode.py, dmk_runner.py, dmk_store.py, decode_cards.py
│   │   ├── prefill/                   # ced_prefill.py, prefill_cards.py
│   │   ├── longctx/                   # prefix_kv.py (890 B/tok FP4), run_longctx.py
│   │   ├── serve/                     # serve_loop.py, protocol_v1.py, run_serve.py
│   │   └── plan/                      # mk41_plan.h, c04_plan.json, q01_dram_arena.json, CONTRACTS.md
│   ├── harness/tools/                 # store_holder.sh, tt_run.sh, board_reset.sh, residency.py, env.sh
│   └── regress/                       # physical_gate_20tps.py, lint.py, gate_layers.py, gate_tokens.py
├── daemon/                            # Rust inference supervisor (`overhangd`, port 11545)
│   ├── overhangd.mk41.toml            # Production MK41 daemon config
│   ├── overhangd.dsv41.toml           # Legacy v1 TT-NN daemon config
│   └── src/
├── engines/                           # Backend launchers & OpenAI-compatible HTTP/SSE adapter (`:8000/v1`)
│   ├── tt_mk41.sh                     # Launches `serve_loop.py` via `tt_run.sh`
│   ├── tt_dsv41.sh                    # Legacy v1 launcher
│   └── openai_server.py               # OpenAI `/v1/chat/completions` & `/v1/models` bridge
├── app/                               # User interfaces
│   ├── web_chat.py                    # Web Chat UI (`:8080`)
│   └── mk41_chat_gtk4.py              # Native GTK4 desktop client
├── dsv41/                             # Original Nov 3 v1 TT-NN model/runtime modules
├── bench/                             # Original Nov 3 v1 benchmarks (`bench_real.py`, `gate_512.py`, ...)
└── results/
    ├── mk41/                          # Nov 15 raw silicon verdict & sweep JSONs
    │   ├── autoreg_sweep_results.json
    │   ├── diag_close_verdict.json
    │   ├── dmk_g2g3_verdict.json
    │   └── dspark_trace_bench_out.json
    └── *.json, runs_16.txt            # Original Nov 3 v1 benchmark logs
```

---

## Reproducible Setup, Serving & Silicon Verification

### 1. Environment & Hugepages / Host Memory
Requires `8x` Tenstorrent Wormhole B0 (`4x` PCIe `n300` dual-chip cards, `tt-metal v0.81.0-dev20261020`, `tt-kmd` with `1G` / `2M` hugepages and `iommu=pt`), plus host RAM for the `288.78 GB` `mlock`-backed packed MoE store + `202.8 GB` NVMe-mmap Engram table.

Build the runtime Docker image on top of a `tt-metal` `v0.81.0-dev20261020` checkout (see [`docker/Dockerfile`](docker/Dockerfile)):

```bash
docker buildx build -f docker/Dockerfile -t dsv41-tt:v081 --load "$TT_METAL_TREE"
```

### 2. Start the Persistent Host Weight Holder (`/dev/shm/mk41/mx`)
Before launching `MK41` decode or serving, ensure the `mlock`-pinned MoE expert store (`288.78 GB` in `/dev/shm/mk41/mx`) is resident so worker restarts attach with zero reload delay:

```bash
bash mk/harness/tools/store_holder.sh ensure
bash mk/harness/tools/store_holder.sh status
```

### 3. Production Serving Stack (`overhangd` + OpenAI API + Web/GTK4 UI)

**Option A — Full Daemon + OpenAI Server + Web Chat / GTK4 Desktop:**

1. Build and start the Rust daemon ([`daemon/overhangd.mk41.toml`](daemon/overhangd.mk41.toml), listens on `127.0.0.1:11545` and supervises [`engines/tt_mk41.sh`](engines/tt_mk41.sh)):
   ```bash
   cd daemon && cargo build --release && ./target/release/overhangd --config overhangd.mk41.toml
   ```
2. Start the OpenAI-compatible HTTP/SSE server ([`engines/openai_server.py`](engines/openai_server.py), listens on `:8000`) attached to the running daemon:
   ```bash
   python3 engines/openai_server.py --port 8000 --backend mk41 --attach-only
   ```
   *(Or omit `--attach-only` to have `openai_server.py` launch and supervise the backend directly.)*
3. Open a chat client:
   - **Web Chat UI (`http://127.0.0.1:8080`):** `python3 app/web_chat.py`
   - **GTK4 Desktop Client:** `python3 app/mk41_chat_gtk4.py`

**Option B — Direct Engine / Standalone Decode Harness:**
```bash
# Start the serve loop directly via tt_run:
bash mk/harness/tools/tt_run.sh --store mk/engine/serve/serve_loop.py
# Or run standalone decode harness directly:
bash mk/harness/tools/tt_run.sh --store mk/engine/decode/run_decode.py
```

### 4. Silicon Verification Gates & Benchmarks

Run static contract/trap lint and standalone silicon gates ([`mk/regress/physical_gate_20tps.py`](mk/regress/physical_gate_20tps.py)):

```bash
# Static kernel & contract linter
python3 mk/regress/lint.py

# Hardware purity check (0 CPU/GPU model FLOPs)
bash mk/harness/tools/tt_run.sh --store mk/regress/physical_gate_20tps.py --mode purity --backend dmk

# Multi-domain logit parity gate (code / prose_en / prose_zh / chat)
bash mk/harness/tools/tt_run.sh --store mk/regress/physical_gate_20tps.py --mode g2g3 --backend dmk

# Sustained decode speed & full-context gates
bash mk/harness/tools/tt_run.sh --store mk/regress/physical_gate_20tps.py --mode serve-speed --backend dmk
bash mk/harness/tools/tt_run.sh --store mk/regress/physical_gate_20tps.py --mode full-context --backend dmk
```

To reproduce the original November 3 v1 Python/TT-NN baselines (`dsv41`):
```bash
./run.sh bench/bench_real.py
./run.sh bench/gate_512.py
```

All raw silicon telemetry outputs from this release are preserved under [`results/mk41/`](results/mk41/) (`autoreg_sweep_results.json`, `diag_close_verdict.json`, `dmk_g2g3_verdict.json`, `dspark_trace_bench_out.json`) alongside the Nov 3 logs in [`results/`](results/).

---

## Licence & Credits

Apache-2.0 — see [`LICENSE`](LICENSE) and [`CREDITS.md`](CREDITS.md).

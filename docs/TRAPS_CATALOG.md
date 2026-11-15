# Tenstorrent Wormhole Engineering Traps Catalog (`tt-metal v0.65` -> `v0.81`)

A hardware-first reference of silicon, LLK, NoC, allocator, fabric, PCIe, and verification traps encountered while building and optimizing **DeepSeek-V4.1-Flash (`552B` MoE + `196B` Engram)** across **4x Tenstorrent n300 cards (`8x Wormhole B0`, `1x8` `FABRIC_1D_RING`)**.

Distilled for Tenstorrent `tt-metal` and `TT-NN` kernel developers from our `v0.65` and `tt-metal v0.81.0-dev20261020` (`e5b49d7b`) bring-up ledgers (`T001–T122` and `WH_TRAPS A01–H34`), stripped of internal test-harness trivia while preserving exact hardware limits, offsets, symptoms, and fixes.

---

## Reference: Measured Wormhole B0 Hardware & Software Constants (`tt-metal v0.81`)

All numbers below were measured directly on `4x n300` (`8x Wormhole B0`, `EPYC 8124P`, `512 GiB` DDR5, `iommu=pt`) running `tt-metal v0.81.0-dev20261020`:

| Metric | Measured Value | Notes |
|---|---:|---|
| **AICLK under load** | `985 MHz` | Calibrated `984.1 MHz` via differential cycle/wall-clock slope; do **not** assume `1,000 MHz` (`1.6%` error). |
| **DRAM bandwidth (bank-paired TRID streamer)** | `263.95 GB/s/chip` | `12` banks x `21.996 GB/s/bank` (`91.6%` of `288 GB/s` theoretical); host-timed `262.2 GB/s`. |
| **DRAM small-read saturation (`bfp4`, `576 B` tile)** | `>= 2` tiles (`1,152 B`) | Single `576 B` tile reads hit `233.74 GB/s/chip` (`19.48 GB/s/bank`, RISC issue-bound at `~29 cyc/read`); `>= 1,088 B` reaches full `263.95 GB/s/chip`. |
| **Min L1 ring for peak DRAM streaming** | `32,768 B` | `W=2 x R=2 x 8 KB` per bank (`16 KB` ring reaches `95.2%` = `251 GB/s`). |
| **Allocatable DRAM (`trace_region_size=0`, `l1_small=0`)** | `12.8492 GB/chip` | `12 x 1,070,773,184 B` (`12,849,245,184 B` single lockstep buffer); unreserved base `2,968,640 B/bank` (incl. `23 MB/chip` Tracy profiler when `ENABLE_TRACY=ON`). |
| **DMK shared arena (`v0.81`)** | `10.1054 GB/chip` | Holds `193,502` pages/bank (`4,300` MX expert slots at `45` pages/bank/slot) after `2.6798 GB/chip` residents + `64 MB` trace headroom. |
| **L1 allocator granularity (`v0.81`)** | `32 B` | `BankManager` applies DRAM `32 B` alignment to L1 allocations (`bank_manager.cpp`); top-down from `MEM_L1_SIZE - l1_small`. |
| **NCRISC IRAM code ceiling** | `16,384 B` (`16 KiB`) | Hard hardware instruction RAM cliff per BabyRISC (`dmk_w` sits around `14.66–14.68 KB`). |
| **Kernel local-memory room (`2 KiB` / `4 KiB` LDM)** | `912 B` (`TRISC0/2`) | `TRISC0/2`: `1,056 B` FW data (`cb_interface[32]`) + `80 B` FW stack; `TRISC1`: `1,936 B`; `BRISC`: `2,240 B` (`1,760 + 96 B`); `NCRISC`: `2,272 B` (`1,744 + 80 B`). |
| **Mesh H2D / D2H CQ copy (`1x8`, `iommu=pt`)** | `39.3 / 34.6 GB/s` | `45.7 GB/s` on `2.49 MB/chip` expert batches, `42.9 GB/s` at `18.9 MB/chip`; 1 card `14.6 GB/s` (`1L` `11.7`, `1R` `7.3`); stock `to_torch` = `0.09 GB/s`. |
| **Small host<->device CQ copy (`4 KB`, incl. sync)** | `40.1 us` H2D / `43.8 us` D2H | Enqueue-only H2D `19.3 us`. |
| **Host<->Device L1 mailbox RTT (`L` chip vs `R` chip)** | `2.43 us` (`L`) vs `302.9 us–242 ms` (`R`) | `L` p99 `3.49 us` (`6.93 us` via `D2HSocket` 2 MiB hugepage); `R` hits UMD remote-IO software path (bimodal `144–216 us` fast / `60–242 ms` slow). |
| **`1x8` Ring CCL (`5,120`-wide row)** | `74.68 us` (padded AR) / `18.5 us` (unpadded AG) | Custom `MK41` in-kernel `1x8` ring CCL (`6,144 B` packet payload): `7.12 us` (`1 KB` AG p50), `19.41 us` (`20 KB fp32` AR p50). |
| **Generic-op dispatch period (`64` cores, `1x8`)** | `111.2 us` eager / `3.89–4.66 us` traced | Traced: `3.89 us` on `L` chips, `4.66 us` on `R` chips (`2.6 us` common RT args, `2.0–2.2 us` 1-core); blocking `execute_trace` `219.2 us` (`14.71 us` pipelined). |
| **Dense `ttnn.matmul` peak (`M=2048, K=5120, N=2304`)** | `100.99 TFLOP/s/chip` | `bfp4 W x bfp8 A LoFi`; precision doctrine (`bf16 A`, `HiFi3 + fp32 Dst`) = `45.04` (`bfp4 W`) / `38.87` (`bfp8 W`) `TFLOP/s/chip`. |

---

## Subsystem 1: BabyRISC & Circular Buffers

### 1.1 `LocalCBInterface` Byte-vs-Word Unit Split
- **Hardware Rule:** On Tensix `TRISC` cores, CB interface pointers/limits are in **16-byte words**, whereas on `BRISC`/`NCRISC` dataflow cores (`dataflow_api.h`), `get_local_cb_interface(cb).fifo_limit` and `fifo_size` are already in **bytes**.
- **Trap & Symptom:** Applying `<< 4` (word-to-byte conversion) to `fifo_limit` / `fifo_size` on `NCRISC` pushes the computed ring base/end (`cb_base` / `cb_end`) `16x` out of L1 (`0x16a100 -> 0x16a1000` = `23.7 MB`). A dual-ring check triggers only when pointers wrap or exceed a threshold (e.g. `pos >= 12,289` in our `32K` KV indexer streamer), writing into adjacent L1 regions without raising a hardware fault.
- **Fix:** Use `cbi.fifo_limit` and `cbi.fifo_limit - cbi.fifo_size` directly in bytes inside `BRISC`/`NCRISC` kernels, and verify ring addresses with an explicit bounds assertion at initialization.

### 1.2 `NCRISC` `16 KiB` IRAM Limit & `TRISC` `2 KiB` Local Memory Tightness
- **Hardware Rule:** `NCRISC` instruction RAM has a strict `16,384 B` (`16 KiB`) cap. Meanwhile, `main.ld` places `.rodata` / `.srodata` (including C++ `switch` jump tables and generated `chlkc` 32-element descriptor arrays) inside each `TRISC`'s `2 KiB` local `.data` segment starting at `__fw_export_ldm_end`.
- **Measured Budgets:** Firmware data plus firmware call frames (`crt0` `16 B` + `main` frame `64/80/64 B`) occupy `1,136 B` on `TRISC0`/`TRISC2` (leaving `912 B` of kernel data+bss+stack), `112 B` on `TRISC1` (`1,936 B` free), `1,856 B` on `BRISC`, and `1,824 B` on `NCRISC` (`~2.2 KiB` free in LDM).
- **Fixes:**
  - Keep sparse op-code `switch` statements out of `TRISC` kernels (`switch` over `10..60` burns `204 B` on a sparse jump table; dense op codes `0..26` save hundreds of bytes).
  - Annotate heavy `NCRISC` dataflow helpers `__attribute__((noinline))` so template instantiation does not push `ncrisc.elf` text past `16,384 B`.

### 1.3 Zero Hardware Atomics & No FPU on Wormhole RISC-Vs
- **Hardware Rule:** Wormhole BabyRISCs compile as `-mcpu=tt-wh` (`rv32im_zmmul`, no `A` atomic extension, empty `atomic.o` in `wh-ilp32/libgcc.a`) and have no hardware floating-point unit (`int64` software divide costs `~170 ns`).
- **Trap & Symptom:** Helpers from newer architectures (e.g. Blackhole `sem_atomic_*` / `__atomic_fetch_add_4`) fail at link time with `undefined reference to __atomic_fetch_add_4`. Never verify "no AMOs" by grepping `objdump` mnemonics (`amoadd.w` dotted syntax fails naive regexes and `rv32im` disassembles AMO opcodes as `.insn`); inspect raw 32-bit instructions for `(w & 3) == 3 && (w & 0x7F) == 0x2F`.
- **Fix:** Replace RMW atomics with single-writer monotonically increasing epoch counters and L1 write fences; keep integer divides and FP math off `BRISC`/`NCRISC`.

### 1.4 Circular Buffer Concurrency, LTO ABI & Mixed Tile Geometry
- **One Producer & Static Allocation:** CBs are allocated **global-sequentially** across every descriptor in a program and charged against all participating cores (`~1.43–1.50 MB` per core). Only give CBs/semaphores to cores that actually execute a kernel (wider ranges corrupt dispatch assembly). Never let two RISCs push the same CB, never seed-then-fill, never `cb_wait_front` a self-rotated CB, never produce and consume inside the same `cb_reserve_back`/`cb_wait_front` acquire pair (pack completion gates on release -> deadlock), and advance ring slots strictly by divisors of capacity.
- **SFPU LTO Error (`relu_max_tile`):** Passing `sfpi` vector objects by value to `inline` helpers fails GCC LTO in large multi-op `TRISC` binaries (`error: cannot write SFPU object to memory`). Prefer `clamp_tile(x, -FLT_MAX, max)` (integer bit parameters) and re-link every role binary after adding SFPU ops.
- **Mixed `[1x32]` & `32x32` Tile Geometry:** `pack_reconfig_data_format(cb)` only reprograms the format, **not** tile dimensions: packing `32x32` tiles after a `[1x32]` op writes only `32` of `1,024` datums per tile (`3,968` stale datums in a 4-tile block with no fault). Always call `pack_reconfig_data_format<true>(cb)` + `reconfig_full_operand*` on transitions between `[1x32]` decode vectors and `32x32` weight/score tiles.
- **Mailbox Race:** In persistent-kernel mailboxes, sample **every** host control word for request `S` before publishing `S`'s ack/`ECHO`; otherwise the host can overwrite the next control word before `NCRISC`/`BRISC` reads `S`.

---

## Subsystem 2: Matrix Engine, LLK & SFPU Precision

### 2.1 Wormhole 8-Bit `rwc_dst` 4-Tile Wrap in SFPU Loops
- **Hardware Rule:** Wormhole's SFPU register-write-counter (`rwc_dst` stepped by `ADDR_MOD_2`) is **8-bit** (`256` face rows = `4` `32x32` FP32 tiles).
- **Trap & Symptom:** Under `dst_full_sync_en=True` (8 FP32 tiles in one bank), calling a single `_llk_math_eltwise_sfpu_start_(0)` loop over `n = 8` tiles wraps `rwc_dst` at `256` and silently corrupts tiles `4..7`.
- **Fix:** Split `n > 4` SFPU loops into two invocations: `_llk_math_eltwise_sfpu_start_<DST_SYNC_MODE>(0)` for tiles `0..3` and `_llk_math_eltwise_sfpu_start_<DST_SYNC_MODE>(4)` for tiles `4..n-1`.

### 2.2 Hardware Bug `#38306` (`HiFi4 + fp32_dest_acc_en`) & Fidelity Doctrine
- **Hardware Rule:** SrcA provides `5` mantissa bits and SrcB `7` bits per FPU phase (`HiFi2` adds SrcA low bits, `HiFi3` adds SrcB low bits; FP32 unpack into SrcA/SrcB truncates to TF32: `10` mantissa bits on SrcB, `9` on SrcA).
- **Trap & Symptom:** `HiFi4 + fp32_dest_acc_en=True` exhibits a config-dependent Wormhole hardware/LLK defect (`#38306`): e.g. at `K=5120`, `auto` (`bw20_sb4x1`) and `2d_bw10_sb1x3` measure `rel_l2 = 0.00198` vs `0.00169` for clean `HiFi3 + fp32 Dst` (`2d_bw16_sb1x3` shows no diff, hiding the bug on small scans). Meanwhile `HiFi2` on `bf16` activations truncates SrcB (`-0.27%/mul`, `0.00438` vs `0.00169`), and `16`-bit Dst double-rounds onto `2^(E-10)`, creating a `+0.3%..+2.2%` systematic positive magnitude drift growing with `in0_block_w`.
- **Precision Doctrine:**
  - `bf16` activations: **`HiFi3 + fp32 Dst`** (never `HiFi4 + fp32 Dst`).
  - `bfp8` activations + `bfp8` weights: **`HiFi2 + fp32 Dst`**.
  - `bfp8` activations + `bfp4` weights: **`LoFi + fp32 Dst`** (`HiFi3 == HiFi4` for `bfp4` weights).

### 2.3 MVMUL Group-Exponent Alignment & Outlier Spike Truncation
- **Hardware Rule:** Each `16`-term FPU dot runs as two **`8`-term groups**. Within each 8-term group, products are aligned to the group's maximum exponent sum (even if low-phase bits are zero) and rounded ties-away to `10` fraction bits below `emax`; the `Dst` accumulator then aligns onto `2^(E-23)` where `E = max(exp(Dst), emax_g0, emax_g1)` (with `Dst` rounded ties-away and group sums rounded half-up before normalization).
- **Trap & Symptom:** Even at `HiFi3 + fp32 Dst`, a chat delimiter or sink token producing `10x–50x` activation outlier channels inside an 8-element `K`-group shifts `emax`, wiping out the remaining 7 channels' bits (`KL` spikes on `chat` prompts).
- **Fix:** Residue-8 (`OP_MV_RS8`) places at most one nonzero activation element per 8-element `K`-group per pass (16 zero-repack `[1x32]` passes per tile sharing the original weight layout), eliminating intra-group shift error completely; keep `M=1` norms, routers, index scores, and mHC mixes in FP32.

### 2.4 Asymmetric Rounding (Packer `RNA` vs Host `RNE`), `v0.81` APIs & Pad Poisoning
- **Packer Rounding:** Wormhole packers convert FP32->BF16 and BF16->BFP8 with **ties-away from zero (`RNA`)**, whereas PyTorch / `ttnn.from_torch` host paths use **ties-to-even (`RNE`)**, and `BFP4` is `BFP8` truncated (`MXFP4 -> bfp4` introduces `11.6%` weight noise; all-zero face rows require explicit `E=0` when `E_row=0`). Match device goldens with an `RNA` model rather than `torch.bfloat16()`.
- **`UnpackToDestFp32` Isolation:** CBs marked `UnpackToDestFp32` must be read exclusively by unpack-to-Dst copy ops. Any FPU op reading an `UnpackToDestFp32` CB performs a `Float32->Float32` SrcA unpack, misconfiguring hardware and aborting `ttsim`.
- **`v0.81` Operand/API Traps:**
  - `matmul`: `in1 -> SrcA` (W), `in0 -> SrcB` (act).
  - `v0.81 REDUCE_ROW SUM/AVG`: swaps operands (scaler -> `SrcA`), requiring explicit `reconfig_data_format(scaler, icb)`; `reduce_init<PoolType, ReduceDim, is_fp32_dest_acc_en>` drops default template args (`enforce_fp32` became `is_fp32_dest_acc_en`), masks non-result datums until `reduce_uninit`, `REDUCE_SCALAR` applies its scaler twice (`sqrt(1/N)`), and `REDUCE_MAX` aborts `ttsim` unless every scaler datum is `1.0f` (`0x3F80`).
  - `init_short` preserves prior formats and same-format `reconfig_data_format` is skipped; `ttnn.matmul` auto-picks `HiFi2 + fp16 Dst` if `compute_kernel_config` is omitted, and `softplus_tile` switches between FP32 degree-8 and a coarse BF16 polynomial via `#ifdef INP_FLOAT32` (omitting `INP_FLOAT32=1` causes up to `9,825` ulp error and wrong top-6 routing).
  - `SFPMAD` truncates `a*b` to `26` bits + sticky (`482` ulp diff vs IEEE FMA in Horner chains); `silu_tile` flushes denormal `sigmoid(x)` for `x in [-91.8, -87.3]` (`53.8M` ulp error — clamp `x >= -87`).
  - **Pad Poison:** `ttnn.slice` and op outputs leave garbage (`Inf`/`NaN`) in padded rows; nonlinearities leave nonzero values (`sigmoid(0) = 0.5`). Whole-tile reductions (`M=1`) and `0 * Inf = NaN` through matmuls poison downstream states. Always zero/mask pad rows explicitly or read face-row 0.

---

## Subsystem 3: DRAM, L1 & NoC Dataflow

### 3.1 Per-Chip Harvesting-Aware DRAM Readers & TRID Pipelining
- **Hardware Rule:** Every n300 Wormhole B0 ASIC in a mesh can have a different harvested Tensix row (`CoreCoord(0,1)` vs `(0,2)`, etc.). Translated virtual coordinates hide this, so calling the legacy parameterless `get_optimal_dram_bank_to_logical_worker_assignment()` returns chip 0's map for all 8 chips.
- **Fix (`v0.81`):** Query `mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, c))` per chip and launch via `ttnn.MeshProgramDescriptor`. On each optimal core (12/chip), latch bank state with `noc_async_read_one_packet_set_state`, issue 32-bit bank-local offsets with `noc_async_read_one_packet_with_state_with_trid`, keep `3` TRIDs (`16–32 KB`) in flight, barrier only the oldest TRID, use a 4-block CB ring (`reserve(3*TPB)`), and derive slot index from the CB interface (not private counters) for trace-replay safety. Reading `>= 2` `bfp4` tiles (`>= 1,088 B`) saturates `22.0 GB/s/bank` (`263.95 GB/s/chip`).

### 3.2 NoC1 Ordering, Rectangular Multicast & Gather Barriers
- **NoC1 End-First Coordinates:** Wormhole `NOC1` hardware requires multicast destination rectangles specified `(end_x, end_y)` first and `(start_x, start_y)` second. Senders inside the receiver rectangle must use the no-loopback variant (`num_dests = rect_cores - 1`), and destination CBs must allocate at identical addresses across the core union (mind `v0.81` `32 B` L1 granularity!).
- **Gather Ordering:** Issue `noc_async_write_barrier()` **before** `noc_semaphore_inc` — data payload writes and atomic/semaphore increments can travel separate VCs/paths and reorder. Batch small row writes (e.g. stage 4 tiles before issuing bulk NoC writes).

### 3.3 `{AUX}` CQ `(7,0)` DRAM->L1 Write Overtaking
- **Hardware Rule:** On `{AUX}` CQ `(7,0)`, consecutive `ttnn.copy_host_to_device_tensor` writes—12-bank DRAM `mx_slot_ts` (`~235 KB/chip` = `2,350,080 B/chip` total across banks) followed by a `16 B` L1 `ready_ts` write to Role `S` `(1,7)`—can reorder on the NoC so `ready_ts` lands in L1 before all 12 GDDR6 banks commit.
- **Trap & Symptom:** Removing the fence between `mx_slot_ts` and `ready_ts` causes immediate `slot_crc_errors` on the megakernel consumer.
- **Fix:** Emit `ttnn.record_event(mesh, sub_device_ids=[aux_id])` strictly **between** `mx_slot_ts` DRAM writes and `ready_ts` L1 writes (`dmk_runner.py`).

### 3.4 `v0.81` DRAM Arena (`12.85 GB/chip`), Top-Down Code/Trace & Submesh Aliasing
- **`v0.81` vs `v0.65` Trace Deduction:** `v0.65` subtracted `trace_region_size` from **every** bank (`12x` penalty -> `~9.6 GB/chip` usable). `v0.81` splits `trace_region_size` across all 12 banks (`ceil(size/12)` page-rounded). With `trace_region_size=0`, each bank exposes `1,070,773,184 B` (`12.8492 GB/chip`, unreserved base `2,968,640 B`; `TT_METAL_DRAM_BACKED_CQ=1` deducts `16 MiB/bank`).
- **Top-Down Allocations & Offset Confusion:** FD kernel binaries (`2 KiB`/bank minimum -> `24.5 KB/chip`) and dynamic trace buffers (`>= 1 KiB`/bank -> `12.3 KB/chip`) allocate **top-down** above the bottom-up tensor arena; compile programs before allocating a near-full arena or reserve top headroom (`mesh.clear_program_cache()` frees binary DRAM). Also, `ttnn.get_memory_view(dev, BufferType.DRAM)` reports offsets relative to `get_allocator_base_address(dev, BufferType.DRAM)`, whereas `buffer_address()` is absolute.
- **Raw Pointer & Submesh Traps:** `ttnn.cb_descriptor_from_sharded_tensor` holds a raw pointer to the backing buffer (GCing the Python tensor segfaults `CircularBufferConfig`). Meanwhile, `create_submesh` builds a fresh `L1BankingAllocator` that aliases the parent mesh's L1 addresses—never hold active tensors on both simultaneously, and call `mesh.quiesce_devices()` between parent and submesh CQ work.
- **Context/KV Footprint:** `TILE` pads the last two dims to `32` (`[1, s, 4, d]` wastes `8x` memory/compute; use `[1, 4, s, d]`). Non-flash attention scales `O(T)` in L1 (use flash/online softmax + device `cur_pos` loop bounds), and caching dense `[chunk, n_c]` masks fragments DRAM past `40K` (generate per-chunk masks on-device from FP32 vectors, since BF16 integers lose precision past `256`).

---

## Subsystem 4: Dispatch, Programs & Trace Memory

### 4.1 Megakernel Persistence & Single-CQ `{MK}`/`{AUX}` Sub-Device Isolation
- **Dispatch Floor:** Eager 64-core `generic_op` launches on `1x8` are host-bound at `111.2 us` (`19.8 us` with common RT args), while traced programs step at `3.89–4.66 us` (`L`/`R` chips), blocking `execute_trace` pays `219.2 us` (`14.71 us` pipelined non-blocking), and `T(N)` bulges anomalously near `N = 50` programs/trace (`332–365 us`). An op-graph engine issuing ~7,200 ops/token hits a hard `~410–460 ms` dispatch ceiling regardless of matmul TFLOP/s.
- **Two-CQ Failure on `1x8` WH Ring (`T120`):** `num_command_queues=2` is unusable with an `8x8` compute grid under `FABRIC_1D_RING`: `DispatchCoreType.WORKER` throws `No more available dispatch cores` (needs `9` vs `7` available on MMIO chips), and `DispatchCoreType.ETH` collides with active ring routers (`0xabcdcd81` ETH wedge).
- **Working Pattern:** Run **1 CQ** split into 2 sub-devices: `{MK}` (`63` cores) and `{AUX}` (`1` core at `(7,0)`), set `set_sub_device_stall_group([aux_id])`, keep H2D paging batches `<= 1.57 MB/chip` L3-resident (`<= 7` programs queued on `{MK}`'s `launch_msg` ring per batch), and fence buffer reuse with `ttnn.record_event(mesh, sub_device_ids=[mk_id])`. **Crucial cleanup:** Always call `reset_sub_device_stall_group()` and `clear_loaded_sub_device_manager()` before invoking any full-grid `8x8` `ttnn` op (`matmul`, `rms_norm`), or `fd_mesh_command_queue.cpp:414` throws `TT_FATAL: sub_device_ids.size() == 1`.

### 4.2 Program-Cache Hash Collision & Trace Allocation Hazard
- **`generic_op` RT-Arg Hash Gap (`T086`):** `generic_op`'s program-cache hash includes `(core, args)` map count, **not** the length of each core's RT-arg vector. Launching two programs sharing kernel/CT-args/core-count with `16` vs `18` RT args prints `TT_FATAL` without raising and executes on stale/truncated RT args. Vary a compile-time arg (e.g. `mode`) or keep RT-arg count fixed; never iterate `ttnn.RuntimeArgs` (`for x in rt` auto-vivifies forever).
- **Trace Allocation-After-Capture (`FINDINGS #6`, `C14`):** Allocating ANY persistent buffer—or lazily created first-run op state for an unseen shape—after capturing a trace places it inside freed trace intermediates. Subsequent trace replays overwrite it, and the next eager op hangs the board (`tt-smi -r`). In `v0.81`, the allocator warning prints **only once per host thread for process lifetime**. Run 2 eager warm tokens covering every graph shape/parity into pre-allocated outputs, capture all traces together, and never allocate afterward.

---

## Subsystem 5: `1x8` Ring Fabric & CCL

### 5.1 Ring Topology, Cold-Boot Plane Training & Teardown
- **Topology Rule (`T121`, `D01`):** On `4x n300` QuietBox, only `MeshShape(1,8)` + `ttnn.FabricConfig.FABRIC_1D_RING` routes across all 8 chips (`MeshShape(2,4)` throws `no forwarding direction D0->D3`; `FABRIC_2D` rejects ring). Set fabric config **before** `open_mesh_device`, and always pass `reliability_mode=ttnn.FabricReliabilityMode.RELAXED_INIT` so a cold QSFP-DD external link that trains `1` of `2` lanes still builds a valid 1-plane ring (`STRICT_INIT` fails `Expected 2 routing planes`). Budget a `tt-smi -r` retry for intermittent FW/ETH init timeouts (~1 in 6–25 cold opens).
- **Process Lifetime & Safe Teardown (`T118`, `D04`):** Never call `close_mesh_device` inside a signal handler (not async-signal-safe -> ETH/ARC wedge requiring `tt-smi -r`). Also note `close_mesh_device` does **not** release the `MetalContext` UMD `/dev/shm/CHIP_IN_USE_*` singleton lock until process exit—never open a `1x1` and `1x8` mesh sequentially in one process; spawn isolated child processes.

### 5.2 Unpadded `M=1` Ring Collectives & Single-Chip Readback Hazard
- **Avoid Tile-Padded Collectives (`T025`, `T026`):** Padding a `[1, 1, 1, 5120]` decode row to `[1, 1, 32, 5120]` inflates ring payloads `32x`. Stock padded `all_reduce` (`74.68–107 us`) or `all_gather + fast_reduce_nc` (`143–169 us`) are dominated by unpadded row-major `[1, 1, 1, 5120]` `all_gather` (`18.5 us` traced, or `62.5 us` including stock `tilize+sum`) and completely eclipsed by custom in-kernel 1D-ring collectives (`6,144 B` packet payload: `7.12 us` `1 KB` AG p50, `19.41 us` `20 KB fp32` AR p50) with consumer-fused reduction.
- **No Single-Device Readback Under CCL:** Reading `get_device_tensors(t)[0]` alone under multi-CQ + per-layer CCL can wedge the remaining 7 chip queues (`27`-minute 120% CPU hang -> ARC core wedge); read all 8 shards or funnel final logits to PCIe-attached `L` chips on-device.

---

## Subsystem 6: PCIe H2D, Host Memory & L/R Chip Asymmetry

### 6.1 `L` (MMIO) vs `R` (Ethernet-Tethered) Chip Asymmetry (`T031`)
- **Hardware Rule:** Each `n300` has one PCIe-attached `L` chip and one Ethernet-tethered `R` chip. Host UMD L1 calls (`write_to_core` / `read_from_core`) to `L` chips hit direct PCIe BAR/TLB (`2.43 us` RTT), whereas host UMD calls to `R` chips serialize behind a global `NON_MMIO` interprocess mutex, round-robin over active ETH cores, and wait for base-FW context switches (`144–216 us` fast mode, `60–242 ms` slow mode!).
- **Fix:** Place **all** host control words, doorbells, completion acks, and logit readbacks on `L` chips (`2.43 us` RTT) and relay to paired `R` chips inside the kernel over the direct internal Ethernet link.

### 6.2 `iommu=pt`, Stream Service Refusal & `NOC0` Socket Trap (`T007`, `T030`, `T033`)
- **Host-IO Under `iommu=pt`:** With Linux `iommu=pt`, `v0.81` `H2DSocket` and `PinnedMemory > 4 KiB` are unusable, and `H2DStreamService` / `D2HStreamService` explicitly refuse Wormhole n300 (`TT_FATAL: is_ubb_galaxy() || arch == BLACKHOLE`). `D2HSocket` falls back to a persistent `2 MiB` hugepage ring (`6.93 us` RTT).
- **`D2HSocket` `NOC1` Silent Corruption (`T030`):** On Wormhole, `ttnn.WriterConfigDescriptor()` defaults to `BRISC` on `NOC1`, whereas `D2HSocket` hugepage metadata encodes PCIe coordinates in `CoordSystem::NOC0`. Using `WriterConfigDescriptor()` sends PCIe writes to mirrored coordinates, silently corrupting L1/DRAM and hanging host reads forever. Always launch socket kernels with `ttnn.DataMovementConfigDescriptor()` (`RISCV_0`, `NOC0`).

### 6.3 Host DRAM Ceiling, NUMA/Channel Interleave & Store Locking (`T040`, `T119`)
- **Host-Bound H2D Cap:** Despite `4x PCIe Gen4 x16` theoretical bandwidth, `1x8` mesh H2D saturates at `~39–45 GB/s` (`~14.6 GB/s` per card) because every staged byte consumes **3x host DRAM traffic** (source read + AVX2 `_mm256_stream_si256` staging write into hugepage + device DMA read) against a `~120–138 GB/s` 6-channel EPYC DRAM ceiling.
- **2-Channel Memory Cliff (`384..512 GiB`):** On `512 GiB` (`8x64 GiB`) 6-channel EPYC hosts, physical addresses `0..384 GiB` interleave 6-way (`~62.5 GB/s` NT-memcpy) while `384..512 GiB` interleave only 2-way (`~33.6 GB/s`). Lock weights inside `mlock`ed `/dev/shm` (`mk41-store`) so Linux page-cache activity cannot evict experts to slow `~1.8 GB/s` QLC NVMe reads (`0.13 GB/s` sustained writes—use `O_DIRECT`), and check `mincore` residency as **root** (`mincore()` on Linux `>= 5.2` falsely reports `100%` for read-only non-owned files!).

---

## Subsystem 7: Verification, Quality Gates & Benchmarking

### 7.1 Synthetic Benchmark Traps (`0x8000` Zero-KV & Uniform Entropy)
- **Zero-KV `0x8000` Tie Trap (`+3.5 Mcyc` artifact):** Zero-initialized `index_k` slots (`0x8000`) create massive synthetic ties (`4,096`-way tie resolution in candidate histograms and `16,384`-way block ties) that do not occur on real tokens—always populate KV/index caches across the full tested context before benchmarking decode speed.
- **Low-Norm Softmax Uniformity:** Feeding `randn * 0.02` into long-context softmax yields nearly uniform attention (`entropy == log(T)`), making PCC degrade artificially with `T` (`0.9975 @ 16K -> 0.9937 @ 128K`) with zero kernel bug; feed `O(1)` RMS-normed vectors with planted peaks and check attention entropy.

### 7.2 Measurement Discipline & End-to-End Decisive Gates
- **Timing Traps:** Wrapping each replay with device sync adds a `~800 us` sync-pair floor (high variance can even yield negative diffs). Replay `>= 20–200` iterations (avoiding `N ~ 50` trace bulge), sync once, convert cycles using load-calibrated AICLK (`985 MHz`), rank `matmul` configs by median of `>= 3` interleaved runs (single-shot noise reaches `10%`, sustained traced matmuls run `5–11%` slower than eager bursts), and verify device execution via negative control (removing `--device`).
- **Causality & Boundary Ties:** Always include a **bit-exact prefix test** (mutating suffix tokens must change `0` bits of prefix caches/outputs), score sparse `top-512` selections as tie-valid sets (`94.8%` of `20K+` queries tie at the boundary!), match CPU reference quirks (e.g. MKL 1-row GEMV pointer `mod 4096` summation order and ratio-2 odd/even `index_k` sourcing past `p > 1024`), and verify end-to-end fidelity on **`top1_decisive >= 0.98`** (positions with `ref_p1 - ref_p2 >= 0.10`) plus **mean `KL <= 0.05`** over `>= 1,800–2,048` tokens rather than raw top-1 or sublayer unit checks alone.
- **Simulator (`ttsim v1.12.1`) Specifics:** Timing is meaningless (`+1` cycle advances only per host read); `1x8` fabric requires `DPRINT` on 1 idle core (`SWITCH_INTERVAL=0`) + `TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS=900000`, `R`-chip host IO runs `~4.6 KB/s` (binaries `<= 8 KB`), slow-dispatch waits for all cores idle (mock CQ paging via UMD bank writes), and `UnpackToDestFp32` `copy_tile` aborts `ttsim` unless using a context-0 sim-legal unpack wrapper (verified bit-exact vs stock on silicon).

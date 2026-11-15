# Findings: traps we hit bringing DeepSeek-V4.1-Flash up on Wormhole

Thirty-two hardware, compiler, numeric, NoC, fabric, and measurement defects discovered while taking **DeepSeek-V4.1-Flash (`552B` MoE + `196B` Engram)** from initial `tt-metal 0.10` / TT-NN prototypes to a persistent 64-core C++ Decode Megakernel (`MK41`) on **4x Tenstorrent n300 (`8x Wormhole B0`)**.

- **Part I (#1–#20):** Original September `tt-metal 0.10` / TT-NN bring-up findings (preserved verbatim from v1 for historical context).
- **Part II (#21–#32):** `tt-metal v0.81` (`v0.81.0-dev20261020`, `e5b49d7b`) & persistent C++ DMK silicon discoveries. See [`docs/TRAPS_CATALOG.md`](docs/TRAPS_CATALOG.md) for the subsystem-indexed developer reference.

---

## Part I: Original `tt-metal` / TTNN Findings (#1–#20)

Twenty defects, and the method that caught each. **Five produced no error at
all.** If you run a large MoE on tt-metal, this is the file to read first.

These come from the September bring-up on tt-metal 0.10. The engine has since
moved to tt-metal v0.81, and some fixes below have been replaced. Numbers here
describe the engine of that time, not this release. See `README.md` for current
measurements.

### The five that were silent

The run is green, the log is clean, and the answer is wrong.

**1. Stock `ttnn.rms_norm` is wrong on this model's residual stream.**
Residual rows carry massive-activation channels (max 374 against an rms of 7).
On a 1300-row fixture: median per-row error 3.3%, worst 17%, 28% of rows over
5%. The fp32-accumulate variant does not fit L1 at width 5120. The four-op form
`x * rsqrt(mean(x*x) + eps) * w` measures 0.38%. The September engine used it for
every norm. Today's decode path uses `ttnn.rms_norm` at HiFi4 with fp32 for up to
32 rows, and the four-op form above that. Caught by the sublayer gate against a
float32 torch model.

**2. `ttnn.update_cache` corrupts the whole tile.**
On a `[1,1,128,512]` bf16 ring, writing index 40 changed rows 32..63 and the
written row was wrong. Replaced by an exact one-hot blend
`ring*(1-hot) + hot (x) kv` (three tiny ops; only a 128-float mask changes per
step, so it is trace-friendly). Decode now writes rows with a custom kernel
(`dsv41/kernels/rope_cache.cpp`). Caught by reading the ring back after one write.

**3. `ttnn.slice` leaves tile padding undefined.**
A NaN in a padded row times a zero one-hot is NaN. It poisoned the DSpark
drafter's key ring progressively, and drafts degraded over a run with no
error. Select rows with a zero-padded one-hot matmul instead. Caught by
diffing engine state against a clean run after every pass.

**4. Dropping a `+eps` that "cannot matter" in bf16 cost three decisive flips.**
Sinkhorn normalizes near-one-hot rows; some column sums are ~4e-6 and eps is
25% of the divisor. The sublayer gate did not move to five digits. The
end-to-end gate lost three top-1 tokens. Rule adopted: every numerics change
runs the end-to-end quality check, not only its sublayer gate.

**5. `rotary_embedding_llama` at its default math fidelity.**
Passed every sublayer gate (2-3%) and failed the end-to-end gate (four decisive
flips, decode KL 0.014 -> 0.052). `compute_kernel_config=HiFi4` fixes it.
Rotations touch every key. Same rule as item 4.

### The one that hangs the board

**6. "Allocating device buffers is unsafe due to the existence of an active
trace" is not a warning.**
Anything persistent allocated AFTER a trace capture can land in that trace's
freed intermediates: a later trace's kept outputs, an op's lazily created state
on a graph's first eager run, or a graph with a new SHAPE. The next replay
overwrites it. The next eager op that reads it hangs the device (eight
dispatch threads at 100%, or the main thread spinning; recover with
`tt-smi -r`). Rule: run every graph variant eagerly first, then capture ALL
traces in one go with outputs copied into pre-allocated buffers, then never
allocate again. Caught by a script that captures one sub-graph at a time and
replays it with eager work in between; the variant whose eager gap contained a
first-run graph hung on the next replay. `faulthandler.dump_traceback_later`
names the stuck op even with the GIL held. This defect returned three times (the
first traced decode, the DSpark 32-row draft graph, the K+1 verify graph).

### Layout and memory

**7. TILE layout pads the last TWO dimensions to 32.**
A residual stream stored as `[1, s, 4, d]` was eight times its size (1.34 GB
instead of 168 MB at s=4096) and every op processed the padding. Store small
dimensions before the sequence dimension: `[1, 4, s, d]`. mHC at s=2048 went
from 68 ms to 17 ms. Caught by reading `get_memory_view` per tensor.

**8. `ttnn.rms_norm` over the 20480-wide flattened mHC stream throws.**
"Circular buffers grow to 2.79 MB beyond max L1 1.5 MB". Use
mean-over-copies of mean-over-d, then rsqrt. Exact, and it scales.

**9. The attention-optimized `ttnn.softmax` asserts on some widths.**
"Size of cb: 80 must be divisible by the size of block". Its block is the
largest divisor <= 8 of the width in TILES; 420 tiles (block 7) dies. Hit at
24K context. Pad the width with -1e9 columns to a multiple of 256 (8 tiles).

**10. Dense reach masks per query chunk scale with context.**
A per-pass cache of `[chunk, n_c]` masks reached 1-2 GB at 40K context and was
the first 128K OOM. Build them on device per chunk from two float32 vectors
(`lt` + typecast). float32 because bf16 cannot hold integers above 256.

**11. `fill_cache` and `slice_write` reject bfp4.**
`fill_cache` takes FLOAT32/BFLOAT16/BFLOAT8_B only; `slice_write` goes through
tilize. Whole-tensor `copy_host_to_device_tensor` into fixed slots, and
in-place `ttnn.copy` device-to-device, are exact for bfp4 and bfp8 (18 slot
copies: 0.4 ms). Caught by a slot write probe.

### Numerics that are the model's, not ours

**12. The router must run in float32.**
bf16 picked a different top-6 SET on 7% of real tokens (6th-vs-7th biased
score gaps down to 1e-4); float32 on 1%. Two million weights: free.

**13. MXFP4 -> bfp4 is inherently 11.6% weight noise.**
E2M1 magnitudes in half-units are {0,1,2,3,4,6,8,12}; a 16-block holding both
a 12 and a 1 cannot sit on bfp4's uniform grid. bfp8 is exact. All-bfp4
failed the quality gate; the store is MIXED: encoder layers bfp8, decoder
layers bfp4. Caught by transcoding real weights and comparing matvecs.

**14. The ViT is bf16-fragile, and a 5% gate against a bf16 fixture cannot be
met by anyone.**
The reference's OWN bf16 ViT output is 7.8% off its fp32 self (small-norm
output rows); the aligner 4.3%. Two bf16 implementations differ by ~10%+.
What matched the reference's rounding points: attention scores kept in fp32
(a bf16 score of 20 is off by 0.06 = 6% on that weight), softmax in fp32,
RMSNorm statistics and the weight multiply in fp32 with one rounding, 2D RoPE
in fp32. The gate is now "error vs fp32 <= 2x the reference's own bf16 error".

**15. Speculative decoding cannot be "identical to greedy" across two kernel
paths in bf16.**
The multi-token verify pass matches single-token decode to KL 0.000-0.03 per
row and rollback is exact (states reload-identical), yet greedy argmax flips
at near-ties. Gate the verify path against the reference like any other path.

### Operational

**16. The 449 GB expert store and the 510 GB checkpoint cannot both live in
503 GB of page cache.**
Running the CPU reference evicts the store; the next mesh pass streams from
NVMe and a layer takes 5.5 s instead of 1.0 s. One prefill measurement was
wrong by 10x for exactly this reason. Warm the store before benchmarking.

**17. Reading one device's tensor from the mesh can hang.**
`get_device_tensors(t)[0]` then `to_torch` spun for 27 minutes at 120% CPU
with no progress; killing it wedged the board. Read all eight and pick one.
It costs 10 ms per token and does not hang.

**18. An intermittent hang at the start of full-model runs.**
About one run in six, at mesh open / fabric init or the first collective. Not
root-caused. `tt-smi -r`, rerun.

**19. Sublayer gates do not see rare-row damage.**
Items 4 and 5 both passed their unit gates. A gate on 394 decisive positions
was decided by 2-3 flips run to run of CODE, so the September end-to-end gate used
a 2048-token reference (1709 decisive positions; one flip = 0.06%). The check in this
release is the smaller 512-token one, so read its margin with that in mind.

**20. The gate metric itself saturates.**
Flat top-1 agreement measures text entropy, not engine fidelity. Use top-1
agreement on DECISIVE positions (reference margin >= 0.10) plus mean KL.

### What did not pay, with the reason

**DSpark speculative decoding (built, correct, off).**
A K-token verify pass pages the experts of ALL K drafted tokens whether or not
they are accepted. Decode here is expert-bandwidth-bound, not dispatch-bound,
so speculation multiplies exactly the bottleneck. Measured 0.48x in September.
In November, after kernel work, the best DSpark run reached 4.76 tok/s against
6.2 tok/s for plain decode on the same prompt. It is still slower. *(Update in Part II #31: moving `DMK` to `M=6` co-residency changes the math completely — `3,120–3,220` warm MX slots remain resident alongside the `0.606 GB/chip` drafter, projecting `29–39 tok/s` once wired end-to-end.)*

**Custom-kernel prefill (not built).**
Stock ops reach 95 tok/s at 8K passes; the fixed cost per pass is 13 s of
expert streaming (bandwidth-bound at 31 GB/s) plus ~4.4 ms/token of stock-op
glue. The kernel would be a grouped GEMM with fused gather and scatter. It is not
in this release. *(Update in `v2`: C++ `pgemm` `35.76 TFLOP/s/chip`, `pattn` `0.9966 ns/pair/chip`, and `moe_tp` `34.08 TFLOP/s/chip` prefill kernels are now built and silicon-verified, paired with `20L+20L` `CED` chunked prefill up to `1,048,576` context.)*

---

## Part II: `tt-metal v0.81` & Persistent DMK Silicon Findings (#21–#32)

Discoveries from replacing ~`7,200` `TT-NN` host ops per token with **`MK41`**, a persistent 64-core, 9-role C++ Decode Megakernel on `tt-metal v0.81.0-dev20261020` (`e5b49d7b`), plus `1M`-context `CED` prefill and `{AUX}` CQ expert paging.

**21. BabyRISC `LocalCBInterface` stores bytes, not 16-byte words — silent `<< 4` overflow (`23.7 MB`) broke `32K–1M` decode.**
On Wormhole B0 in `tt-metal v0.81`, `TRISC` circular buffer fields (`fifo_limit`, `fifo_size`, `fifo_wr_ptr`) are stored in **16-byte word units**, whereas `BRISC` and `NCRISC` `LocalCBInterface` (`api/dataflow/dataflow_api.h`) stores them **already in bytes**. Inside `mk/kernels/dmk/dmk_role_w.hpp`'s `stream_w0_ik_ncrisc`, shifting `(cbi.fifo_limit - cbi.fifo_size) << 4` and `cbi.fifo_limit << 4` expanded `CB_ik_stage` (`16,384 B` = `8 × 2,048 B` pages at `0x166100..0x16a100`) to `cb_end = 0x16a1000` (`23.7 MB`). Every prompt with `pos <= 12,287` hid the bug because each core processed `<= 2` tiles (`<= 16 KB`), allowing `cb_push_back` hardware wrap to mask `wa >= cb_end`. At `32K` (`pos = 32,640`, `L = 2` -> `64` tiles -> `my_tiles = 3`), tile 2 DMAed past `0x16a100`, left `fifo_wr_ptr` offset by `+8,192 B`, and on `L = 8` blasted zero-padded compressed `ik` pages directly across `OFF_idx_scores`, `OFF_idx_hist`, `OFF_logits + 1024`, `CB_ctrl_cb`, and `OFF_CHIP_MAP` / `OFF_TOK_BCAST`, hanging `W0` cleanly inside peer sync. Fix: read `cbi.fifo_limit` and `cbi.fifo_limit - cbi.fifo_size` directly in bytes and move peer indexer synchronization out of `OFF_logits + 1024` into dedicated atomic counters `c.cnt[41..63]`.

**22. Wormhole 8-bit `rwc_dst` (`ADDR_MOD_2`) wraps silently at `256` rows (`4` tiles) in 8-tile `FP32 Dst` SFPU LUT loops.**
With `dst_full_sync_en = True` (`PROD_DST_FULL_SYNC`, holding 8 FP32 `32x32` tiles in 1 bank on Role `Q`), calling a single `_llk_math_eltwise_sfpu_start_(0)` loop over `n = 8` tiles in `mx_lut_tiles_math` (`mk/kernels/dmk/cops.hpp`) advances `rwc_dst` (`8`-bit register-write counter stepped by `ADDR_MOD_2`) past `256` face rows (`4` tiles), silently wrapping back over tiles `0..3` and leaving tiles `4..7` corrupted. Fix: split `n > 4` SFPU loops at `idst = 4` (`_llk_math_eltwise_sfpu_start_<DST_SYNC_MODE>(0)` for `0..3`, then `(4)` for `4..n-1`).

**23. `{AUX}` CQ `(7,0)` NOC write overtaking — `16 B` L1 `ready_ts` overtakes `235 KB` 12-bank DRAM `mx_slot_ts` without `record_event`.**
When paging missing MoE experts asynchronously on single-CQ `{AUX}` sub-device `(7,0)` (`mk/engine/decode/dmk_runner.py`), calling `copy_host_to_device_tensor` for `mx_slot_ts` (`~235 KB/chip` = `2,350,080 B/chip` total slot across 12 GDDR6 banks) and immediately following it with a `16 B` L1 `ready_ts` write to Role `S` `(1,7)` allows the small L1 write to overtake unsettled 12-bank DRAM writes on the NoC, firing immediate `slot_crc_errors`. Fix: emit `ttnn.record_event(self.mesh, sub_device_ids=[self.aux_id])` strictly **between** `mx_slot_ts` DRAM writes and `ready_ts` L1 writes in both `_issue_zc_batch` and `_service_queued_jobs_ring`.

**24. Hardware bug `#38306` (`HiFi4 + fp32 Dst`), MVMUL group-exponent alignment, and packer `RNA` vs PyTorch `RNE`.**
`HiFi4 + fp32_dest_acc_en=True` injects a config-dependent `~1e-3` RMS error on specific matmul shapes/schedules (`K=5120` `auto` `bw20_sb4x1` / `2d_bw10_sb1x3` measures `rel_l2 = 0.00198` vs `0.00169` for clean `HiFi3 + fp32 Dst`, while `2d_bw16_sb1x3` shows none). Meanwhile, `16`-bit Dst double-rounds onto `2^(E-10)` (`+0.3%..+2.2%` systematic gain drift), and Wormhole hardware packers round `FP32 -> BF16` and `BF16 -> BFP8` **ties-away (`RNA`)** rather than `RNE`. Doctrine: always use **`HiFi3 + fp32 Dst`** for `bf16` activations (never `HiFi4 + fp32 Dst`), **`HiFi2 + fp32 Dst`** for `bfp8 x bfp8`, **`LoFi + fp32 Dst`** for `bfp4 x bfp8`, and match device outputs with an `RNA` model (`whemu` v2).

**25. `OP_MV_SPLIT_HIFI2` 8-lane shared-exponent truncation on chat outliers — cured without weight repacking by `OP_MV_RS8`.**
Wormhole Tensix `MVMUL` splits `16`-term dots into two `8`-term groups sharing one block exponent (`emax`) per 8 consecutive `K`-elements before rounding products to `10` fraction bits. When an afternoon tuning change restricted `WU_FL_RS8` on `mv_id == 12` (`ffn.gate` router) to only layers `28, 39` (`KL` spiked from `0.010` to `0.235`), restoring `WU_FL_RS8` across all 40 layers immediately recovered `top1_decisive = 1.000` (`KL = 0.016384`, `100/100` match on `cut256`). Even more subtly, profiling `chat` vs `code`/`prose_en`/`prose_zh` (`1.000`/`1.000`/`0.996` vs `0.9655`) pinpointed that chat delimiters (`<|end_of_sentence|>`, `<|User|>`, `<|Assistant|>`, `</think>`) generate `10x–50x` activation outliers inside 8-element `K`-groups, drowning neighbor channels in `OP_MV_SPLIT_HIFI2`. `OP_MV_RS8` (`mk/kernels/dmk/rs8_mv.hpp`) places at most 1 nonzero activation residue mod 8 per `[1x32]` pass using the exact same packed weight layout (`bct` unchanged) and accumulates directly into FP32 `Dst`, requiring **zero** repacking of the `288.78 GB` expert store.

**26. `NCRISC` `16 KiB` IRAM ceiling (`dmk_w` at `14.68 KB`), `TRISC` `2 KiB` `.rodata` pinch (`912 B` room), and zero RISC-V atomics.**
`NCRISC` instruction RAM holds at most `16,384 B` (`16 KiB`), leaving only `~1.7 KB` headroom in Role `W` (`14,660–14,680 B` compiled ELF text). Simultaneously, `main.ld` places `.rodata`/`.srodata` (including `switch` jump tables and generated `chlkc` 32-element CB descriptor arrays) inside each `TRISC`'s `2 KiB` local memory, where firmware data (`cb_interface[32] = 1,056 B`) + firmware call frames (`80 B`) leave just `912 B` of kernel data+bss+stack on `TRISC0/2` (`1,936 B` on `TRISC1`, `~2.2 KiB` on `BRISC`/`NCRISC`). Wormhole BabyRISCs compile for `rv32im_zmmul` with zero hardware atomics (`__atomic_fetch_add_4` fails link because `atomic.o` is empty) and software `int64` divides cost `~170 ns`. Dense op-code tables, `__attribute__((noinline))` dataflow helpers, and single-writer epoch counters are mandatory.

**27. `init_short`/same-format skipped reconfigs, `pack_reconfig_data_format<true>`, `v0.81` `REDUCE_ROW` swap, and `M=1` pad poison.**
Calling `pack_reconfig_data_format(cb)` only updates format, leaving tile geometry stale: switching from `[1x32]` decode vectors to `32x32` tiles packs only `32` of `1,024` datums per tile (`3,968` stale datums per 4-tile block with no fault) unless called as `pack_reconfig_data_format<true>(cb)` alongside `reconfig_full_operand*`. Similarly, `v0.81` `REDUCE_ROW SUM/AVG` swaps `scaler` onto `SrcA` (requiring `reconfig_data_format(scaler, icb)`), `reduce_init<Pool,Dim,is_fp32_dest_acc_en>` masks non-result datums until `reduce_uninit`, `UnpackToDestFp32` CBs must never feed FPU ops, `softplus_tile` needs `#ifdef INP_FLOAT32` (`9,825` ulp drop without it), `silu_tile` flushes denormal `sigmoid` for `x in [-91.8, -87.3]` (`53.8M` ulp), and stale pad-row `Inf`/`NaN` (`0 * Inf`) or nonzero nonlinearity pads (`sigmoid(0)=0.5`) silently corrupt whole-tile reductions.

**28. Per-chip harvesting-mask DRAM reader pinning (`263.95 GB/s/chip`) & `NOC1` end-first multicast laws.**
Because individual `n300` ASICs have distinct harvested Tensix rows hidden by logical coordinates, calling the legacy parameterless bank-assignment query pins slow off-bank cores on 7 of 8 chips. Querying `mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, coord)` per `MeshCoordinate` with `ttnn.MeshProgramDescriptor`, 3-TRID pipelining (`noc_async_read_one_packet_set_state` + 32-bit `..._with_state_with_trid`), and `>= 2` `bfp4` tiles (`>= 1,088 B`) reaches `21.996 GB/s/bank` = **`263.95 GB/s/chip`** (`257.46 GB/s/chip` `bf16` resident stream). On `v0.81`, splitting `trace_region_size` across all 12 banks unlocks **`12.849 GB/chip`** (`1,070,773,184 B/bank`, vs `9.6 GB` on `v0.65`) with **`32 B`** lockstep L1 allocation granularity (`bank_manager.cpp`). Meanwhile, `NOC1` multicast destinations must be given **end-first**, senders inside receivers require `num_dests = rect - 1`, and gathers require `noc_async_write_barrier()` before `noc_semaphore_inc`.

**29. `n300` `L`-chip (`2.43 us`) vs `R`-chip (`144 us–242 ms`) asymmetry, `1`-CQ `{MK}`/`{AUX}` sub-devices, and `NOC0` sockets.**
Host UMD L1 calls on PCIe-attached `L` chips complete in **`2.43 us`** (`p99 = 3.49 us`), whereas UMD calls to Ethernet-tethered `R` chips serialize behind a global `NON_MMIO` mutex and ETH base-FW switches (`144–216 us` fast mode, **`60–242 ms`** slow mode). Worse, `num_command_queues=2` fails on `1x8` `FABRIC_1D_RING` with an `8x8` grid (`WORKER` lacks dispatch cores; `ETH` collides with active routers and wedges `e1-6` at `0xabcdcd81`), and `H2DStreamService`/`D2HStreamService` refuse Wormhole (`TT_FATAL`). Solution: keep all host doorbells/D2H on `L` chips (`DataMovementConfigDescriptor` `NOC0` for `D2HSocket`, never `WriterConfigDescriptor` `NOC1`), relay to `R` over ETH in-kernel, run **1 CQ** with `{MK}` (`63` cores) + `{AUX}` (`1` core at `(7,0)`), call `clear_loaded_sub_device_manager()` before full-grid `ttnn` ops, and keep `mlock`ed weights off slow QLC/2-channel memory (`384..512 GiB` on `512 GiB` EPYC).

**30. Unpadded `1x8` ring collectives (`7.1–19.4 us`) vs `TILE`-padded collectives (`75–270 us`) + `RELAXED_INIT`.**
Stock padded `TILE` collectives move `32x` wasted rows for `M=1` (`74.68 us` best padded `AR`, `126.77 us` padded `AG`, `270 us` stock `AG+sum` in v1). Unpadded row-major `[1,1,1,5120]` `all_gather` drops to `18.5 us` (`62.5 us` with stock `tilize+sum`), and `MK41`'s in-kernel `1x8` ring CCL (`6,144 B` payloads) hits **`7.12 us`** (`1 KB` `AG` p50) and **`19.41 us`** (`20 KB fp32` `AR` p50) with consumer-fused reduction. Always pass `FabricReliabilityMode.RELAXED_INIT` when opening `FABRIC_1D_RING` so cold external QSFP-DD links training 1 of 2 lanes still initialize (`T121`), and run `1x1` vs `1x8` mesh opens in separate subprocesses because `close_mesh_device` leaves `UMD /dev/shm/CHIP_IN_USE_*` locks open (`T118`).

**31. MoE routing flatness (`Zipf ~0.17`) & `{AUX}` prefetch queue flooding vs `pf_cancel = 1` and `DSpark M=6` co-residency.**
Load-balanced MoE routing exhibits high entropy (`Zipf ~0.17`, consecutive overlap `0.37`, `10–17%` naive LRU hit rate), so static or over-eager speculative paging wastes PCIe bandwidth. Running with `pf_cancel = 0` (`prefetches = 43.5/tok`, `demands = 18.8/tok`, `6`-slot batches) pumped **`1,171 MB/tok`** across `{AUX}` (`~55 ms > 50.7 ms` compute), forcing `poll_ready` to `11.84 Mcyc` (`15.65 tok/s`). Enabling `pf_cancel = 1` + sub-batching (`<= 2` experts per `ready_ts`) stabilizes sustained `4K` decode at **`17.13 tok/s`** (`17.39` median, `46.818` misses/tok), while tightening router margin gating across all ranks + non-blocking CQ admission unlocks `20.8+ tok/s`. Equally, while naive op-graph speculative decoding lost (`0.48x`) due to paging amplification, fitting `DSpark` (`0.606 GB/chip`) alongside `3,120–3,220` warm `MK41` MX slots and batching `K=5` drafted tokens (`21.23 ms` draft) into one `M=6` persistent megakernel verify (`~66.2 ms`) cuts per-token amortized paging cleanly, projecting **`29–39 tok/s`**.

**32. Synthetic zero-filled KV (`0x8000`) `4,096`-way ties (`+3.5 Mcyc` artifact), `~800 us` sync-pair trap, and `985 MHz` load AICLK.**
Zeroing KV/indexer buffers (`runner.store.zero_kv()`) and warming only `128` tokens at `32K` leaves `32,640` all-zero `ik` slots (`bf16(0) = 0x8000`), triggering a synthetic `4,096`-way tie-breaker cascade in candidate histograms (`hist[0x80] > 896`) and `16,384`-way merges that adds **`+3.5 Mcyc`** (`~3.5 ms/tok`) of phantom work (`bench_autoreg_20tps.py` at `32K` vs real populated `CED` caches). Likewise, `randn * 0.02` softmax tests collapse entropy to `log(T)`, per-replay `synchronize_device()` pairs inject **`~800 us`** of jitter, `execute_trace` `T(N)` bulges near `N = 50` (`332–365 us`), and Wormhole sustained `AICLK` runs at **`985 MHz`** (`984.1 MHz`), not `1,000 MHz`. Always benchmark against populated non-zero KV caches, multi-iteration trace sweeps (`N != 50`), and load-calibrated cycles.

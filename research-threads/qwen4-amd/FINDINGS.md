# Qwen4-35B-A3B on MI300X (gfx942): findings log

A running log, newest first. Each entry is one finding with its evidence label
([`EVIDENCE.md`](../../EVIDENCE.md)), the file that supports it, and what it could feed:
an **article** (meowcoder.com/study), an **OSS model** (Hugging Face `tc3oliver`), or an
**upstream** contribution. A finding moves here only once its source file exists; a number
appears here only after it appears in `data/`. Entries are not edited to read better later:
a correction is a new entry that names the one it corrects.

Labels: **Observed** (runtime, binary or upstream page reported it), **Measured** (matched
pair), **Derived** (arithmetic), **Inferred** (consistent mechanism, not isolated),
**Not established**.

## 2026-12-10

### F60. aiter#9383 review: the gfx942 split-K rule over-reached on low-tile shapes; narrowed to splits of 2-4 at model_dim <= 4096
- A reviewer (valar-cop) asked whether shapes with few stage-1 N tiles (inter_dim 128/256, top-8) lose a large split
  under the rule. They do. Where main's heuristic picks split 8 (M = 2 and 4 on E128/I128, E256/I128; M = 2 on
  E128/I256 at D2048 and D4096), the first revision `e369e2cc4` was slower by +4.7% to +15.2% (median of 3 pairs, every
  pair the same sign). Where main picks 2 or 4 it was faster by 1.8% to 8.2%, except E128/I256/D4096 at M = 4 (split
  4, +0.9%). **Measured** (`data/raw/moe-memset/ksplit-lowtile.csv`).
- With the gate moved to drop only splits of 2-4, the split-8 cells match main (-0.4% to +0.6%) and the split 2-4 cells
  keep -2.2% to -8.3%, except E128/I256/D4096 at M = 4 (+0.0%). On a DeepSeek-V3-like shape (E256/I256/D7168, main splits 14/7/4/2/2 at M = 1-16) dropping
  split 4 at M = 4 was +6.8% slower, while dropping split 2 at M = 8 and 16 was -2.6% and -4.3%. **Measured**
  (`ksplit-lowtile-narrow.csv`).
- Pushed revision `639fa4be1` (2026-12-11) drops a split only if it is 2-4 and `model_dim` <= 4096. Against main, 114
  gfx942 snapshot keys change (238 before), all `per_1x128` at padded M 2-16, D 2048-4096; the TP8 grid shapes
  H4096/I192/E128 at M = 2 and H7168/I256/E256 now match main. The Qwen4 shape (splits 4/2/2 at M = 2/4/8, D2048)
  resolves as before. **Observed** (dispatch snapshot and unit tests).
- So the earlier microbenchmark (`moe-memset.md`), end-to-end (F51) and GSM8K rows still describe this revision.
  **Inferred** from identical dispatch; the Qwen4 shape was not re-timed on `639fa4be1`.
- Why the cut sits at split 4 and D 4096: a fixed cost (workspace memset, separate `silu_and_mul`) against the K work
  the split spreads; larger splits and longer K recover more. **Inferred**; only D 2048, 4096 and 7168 were timed, and
  the D7168 boundary rests on one shape.
- **Not established**: whether D7168 would gain from dropping split 2 in a separate rule (two cells say yes; not
  proposed), and any behaviour on CU counts other than 304.
- Feeds: upstream (aiter#9383, open at the time of writing); article (a reviewer's untested-shape question
  reversed part of a rule that every tested shape supported).

## 2026-12-08

### F59. Close-out of the AMD thread: no default-path direction cleared its gate; PR states updated
- Phase 1 of the follow-up (tasks #51-#55) found no change on the recipe's default path (AITER on, MTP3) that clears
  the 3% rule end to end: F55 (residual < 3%), F56 (QSA routing waits on AITER), F58 (shared-expert gate flat).
  **Derived** from those entries.
- vllm#72420 (F29) closed on 2026-12-08 without merge: −1.1% to −2.0% c=1 is below the size the program now
  treats as worth a PR (F49's lesson). aiter#9384 and #9419 stay draft; their bodies now say vLLM does not reach these
  paths on gfx942 (F56). aiter#9383 is being rebased after ROCm/aiter#9251 changed the gfx942 dispatch snapshot.
  **Observed**.
- aiter#9383 rebased onto AITER main `8d9dd98e9` (head `e369e2cc4`): the same 238 gfx942 snapshot keys change, all
  `per_1x128` CK stage 1 at padded M >= 2; a CPU dispatch query over the 106 tuned cu304 `per_1x128` rows, including
  #9251's FlyDSL rows, resolves identically on main and the branch; the Qwen4 shape moves from ksplit 4/2/2 to 0 at
  M=2/4/8. **Observed** (dispatch only; no timing rerun after the rebase).
- Article material is collected in [`article-notes.md`](article-notes.md).
- Correction to F52: its recipe bench rows (c=1 331 / 358 / 331, c=16 2174 tok/s) are a single arm, so they are
  **Observed**, not Measured.

### F58. vllm#43190's fused shared-expert gate gives nothing on the default path: the shared expert already runs on an overlapped stream (follows F57)
- Recipe command (nightly, AITER on, official FP8), one GPU, ABAB x3, random 1,024 in / 256 out, median TPOT stock vs patched: MTP off c=1
  4.642 vs 4.663 ms (+0.5%), c=8 8.266 vs 8.312 (+0.6%). The 3% gate declared in task #55 is not met. **Measured**
  (`data/raw/shared-gate-e2e/speed.jsonl`). A probe confirmed every start ran the patched Triton gate (>=10,000 calls,
  0 fallbacks). **Observed**.
- Control with `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` in both arms, c=1: 5.110 → 4.842 ms (−5.2%), near F57's bound.
  **Measured**. vLLM runs the shared expert on an aux stream for batches up to 256 tokens on ROCm too (source read,
  **Observed**); that the overlap hides the gate tail is **Inferred** from the two pairs (no overlapped trace taken).
- MTP3: c=1 3.609 vs 3.480, c=8 6.977 vs 6.477, but stock alone spans 3.28-3.75 ms at c=1 (F39). **Not established**.
- Correctness: GSM8K 5-shot 1319, pooled strict 0.8772 stock vs 0.8741 patched, McNemar p >= 0.11 (within noise);
  real-weight relative L2 lower than stock in all 6 cells. **Measured** (`gsm8k.jsonl`, `l2-realw.jsonl`).
- Consequence: F57's isolated-graph bound was off the critical path. No comment on #43190, no PR. Prefill steps above
  256 tokens run the shared expert serially and might gain: **Not established**.
- Feeds: article (an isolated kernel bound is not an e2e bound when the kernel is already overlapped).

### F57. The shared-expert gate tail is the one default-path glue item above 3%: an open vLLM PR fuses it, bound ~4.2% of c=1 TPOT
- With AITER on, the official checkpoint runs the shared expert as `Qwen3MoeMLP` inside `FusedMoE`, ending in
  `sigmoid(expert_gate(x)) * out`: a gate GEMV plus three elementwise launches per layer. AITER's shared-expert fusion
  refuses this checkpoint because routed and shared quantization differ (F26). **Observed** (source read, nightly image).
- Graph replay, 40 layer instances, us per layer, default → vllm#43190 (Triton row-fused gate, open, no review):
  M=1 8.23 → 3.44, M=4 9.54 → 3.69, M=8 13.69 → 3.62. At M=1 that is ~191 us per step, ~4.2% of the 4.58 ms c=1
  TPOT. **Measured** (kernel times, `data/raw/moe-glue/shared-gate-ceiling.jsonl`) / **Derived** (share of TPOT).
- Not established: the end-to-end gain. It is an isolated-graph bound; the matched e2e run is task #55.
- Feeds: upstream (gfx942 data on vllm#43190 if the e2e passes its 3% gate; no new PR).

### F56. Routing gfx942 QSA prefill to AITER in vLLM waits on AITER: vllm#67036 owns the call site, gated to gfx950
- vllm#67036 (open, no review) sends prefill chunks of 768 rows or more to AITER FlyDSL when AITER reports the path
  available **and** the GPU is gfx950. Availability needs ROCm/aiter#7556's helpers, which AITER main does not have,
  so the route is inactive on every released AITER. **Observed** (PR diff, AITER main snapshot, 2026-12-08).
- Its 768-row cut and once-per-step slot table cover the vLLM side of F48's host cost. **Inferred** (design read; the
  right cut on gfx942 is untested).
- For gfx942 to join: AITER must lift #7556's gfx950-only strided K/V rule and accept pool pages whose row count is not
  a multiple of 4 (the served per-head stride is 11,050 rows), then one gate term changes in vLLM. **Observed** (source).
- Decision: no separate vLLM PR; aiter#9384 and #9419 stay draft; the task #18 branch stays parked as a fallback.
  Details: `qsa-gfx942.md`, "Routing on vLLM main, 2026-12-08".
- Feeds: upstream (sequencing only; a comment draft for #67036 is held, not posted).

### F55. What AITER adds to the c=1 decode "other" bucket is already explained; the unexplained residual is under 3%
- Of the ~630 us AITER adds to `other` in the c=1 MTP-off trace, 418 us is per_1x128 activation quant (80 launches,
  `moe-router.md`) and 215 us the split-K workspace memset (40 launches, `moe-memset.md`). Shared-expert glue is 569 us
  of `elementwise` (F57). **Observed** (`data/raw/aiter-other/attribution.csv`, from the existing trace).
- Residual: model-runner step glue outside the layers 161 us (2.5% of kernel time), QSA indexer top-k 46 us, QSA
  `output.zero_()` 46 us (0.7% each). Scaled to graph-replay launch cost, ~2.5% of c=1 TPOT. **Derived**. No item meets
  the 3% rule, so nothing was benchmarked.
- Owner labels other than the two QSA items come from kernel names. **Inferred**.

### F54. Correction to F53: on natural text MTP3 is 0.86x of MTP-off c=1 TPOT, against 0.72x on random tokens, so the recipe gain over stock is ~1.4x, not ~2x
- Recipe config (nightly, AITER on), one GPU, ABABAB, served (Rust frontend), 1,024-token prompts cut from this thread's
  own notes, median TPOT MTP3 vs off: c=1 3.99 vs 4.61 ms (0.86), c=8 7.97 vs 8.30 (0.96); random tokens on the same
  servers: c=1 3.31 vs 4.62 (0.72), c=8 7.20 vs 8.27. Every cell's server request count as expected. **Measured**
  (`data/raw/recipe-profile/served.csv`). Served acceptance length on text: 1.93-2.02 (`served-acceptance.csv`).
- So F53's "about 2x over stock at c=1" holds for random 1024/1024 only; on text the recipe's gain over stock is about
  5.73 / 3.99 = 1.44x TPOT. **Derived**, and not a pair: the stock arm is F35's session.
- Kernel profile of the recipe (8 traced steps per arm, one session): an MTP3 step is +42% kernel time at c=1
  (dense GEMM +969 us, MoE GEMM +479, HC +417, GDN +317) and +39% at c=8; launches 1,176 → 1,364 (c=1). Largest default-path
  kernels under MTP3 at c=1: 4-row `wvSplitK` variants (8.4 / 7.8 / 5.6%), `gr_skinny_down_hc4` 7.3%, CK MoE stage 1
  6.8%. **Observed** (`recipe-profile.md`, `data/raw/recipe-profile/`); the tracer inflates kernel sums 1.2-1.4x.
- Not established: how verify and draft passes split the MTP3 step (the trace does not separate them).
- Feeds: article (benchmark choice changes MTP's gain by a factor of two); upstream (vllm#72457 states its workload).

### F53. Overall at c=1: AITER and MTP3, both already in the official recipe, account for nearly all of the gain over stock; our own kernel changes add 2-4% on top
- Matched within one session (F35, one GPU, MTP off, random 1024 in / 256 out): stock (AITER off) TPOT 1.251x
  of AITER on, i.e. 4.584 x 1.251 = 5.73 ms and 203.9 / 1.251 = 163 tok/s; AITER on 4.584 ms, 203.9 tok/s;
  + our runtime and checkpoint changes 4.409 ms, 213.4 tok/s. Stock → our best stack, MTP off: 1.30x TPOT.
  **Measured** (ratios) / **Derived** (ms and tok/s for stock) (`data/raw/combined-stack/`).
- The recipe as rendered for MI300X (vllm#72457: AITER on, MTP3, nightly image, random 1024 in / 1024 out):
  c=1 median 319 tok/s (296-322), TPOT 3.33 ms (`data/raw/recipe-mi300x/results-rendered.jsonl`). Against F35's
  stock arm that is 1.96x tok/s and 1.72x TPOT. **Derived**, and not a pair: different session, image and output
  length, and MTP3 c=1 varies about 20% run to run (F35). Read it as an order of magnitude, about 2x.
- At c=8 / c=32 the gaps shrink: AITER on is 1.06x / 1.12x over stock, our changes a further 3.7% / 1.4% (TPOT 0.963 / 0.986 of AITER on; c=32 ranges overlap, F35).
- Kernel changes on the default path each move c=1-8 TPOT by 1-3% (F29, F45/F46, F51); the larger kernel gains
  (F36 −9.7%, F47 1.33-1.50x, F42 1.06x) sit on paths the default vLLM stack on gfx942 does not run. **Derived**.
- Not established: that any single further kernel change on the default path would exceed ~3% at c=1. F19's
  1,394 launches per step suggest the remaining time is spread thin; that launch count is the limit is **Inferred**.
- Feeds: article (where a 2x on MI300X actually comes from).

### F52. On MI325X (gfx942, 304 CUs) the recipe serves as on MI300X and all three AITER changes hold, the QSA ones by more
- Recipe (vllm#72457, MI325X render of `17fa93a2`, FP8 + nightly, same command as MI300X): `/v1/models`,
  reasoning, tool call pass; pass-key 9/9 (2K/35K/143K); GSM8K 5-shot 0.9545 (1319, 0 invalid); MTP accepted
  length 2.67, acceptance 55.6%; c=1 331 / 358 / 331 tok/s, c=16 2174 tok/s; every phase's request count as
  expected. **Observed / Measured** (`data/raw/mi325x/1-recipe/`).
- aiter#9383 split-K: per call main → branch M=1 −0.6%, M=2 −2.3%, M=4 −6.4%, M=8 −10.2%, M=16 +0.3%; rule fires
  (get_cu_num 304), 12 tests pass. **Measured** (`2-ksplit/summary.csv`).
- aiter#9419 QSA 304 row vs 80-CU row, 8 shapes: geomean 1.195x, min 0.997x (32K/8192), max 1.64x (16K/8192)
  — larger than MI300X's 1.06x over 28 shapes; resolves to ("gfx942", 304) without the warning. Ran on the image's
  AITER with the three QSA files overlaid, not a main build. **Measured** (`3-qsa304/summary.json`).
- aiter#9384 head-major, HK=2 main → branch: 8K 1.15x, 16K 1.66x, 32K 1.34x, 64K 1.30x; HK=1 unchanged; outputs
  equal across arms. **Measured** (`4-headmajor/summary.csv`).
- One GPU, one run per item, on a second machine; not matched in time with the MI300X numbers.
- Feeds: upstream (MI325X rows for vllm#72457, aiter#9383, #9384, #9419).

### F51. aiter#9383 measured end to end on the actual branch built from AITER main: c=2/4/8 TPOT −1.8/−2.0/−2.5%
- Both arms run AITER main `f3f7f029a` (Python package and JIT build mounted over the image's AITER); the branch
  arm adds only the two changed files of `66783dfc8`. Official FP8, TP1, AITER on, MTP off, ABAB x 3 on one GPU,
  every cell's request count checked. Median TPOT main → branch: c=1 4.503 → 4.508 ms (+0.1%), c=2 5.271 → 5.178
  (−1.8%), c=4 6.273 → 6.147 (−2.0%), c=8 8.135 → 7.930 (−2.5%), c=16 control 9.418 → 9.501 (+0.9%; pairs −0.5 to
  +2.3%). c=2/4/8 are faster in all three pairs. **Measured** (`data/raw/moe-memset/ksplit-branch-e2e.csv`).
- The earlier port onto the image's AITER gave c=8 −3.7% (F43); whether the gap is the AITER version or run-to-run
  variation is **Not established**. The split values each arm chose were not logged in this run.
- Feeds: upstream (aiter#9383 body: these numbers replace the image-port e2e).

### F50. aiter#9383's no-split rule is as accurate as the default on real weights, and GSM8K does not move
- Real checkpoint FP8 experts (layers 0/20/39), real captured MoE inputs and router top-8, branch JIT build vs
  main's two files, ABAB in one lease: rel L2 vs fp32 dequant at M = 1/2/4/8/16, branch / main: 0.0303 / 0.0303,
  0.0304 / 0.0307, 0.0311 / 0.0312, 0.0300 / 0.0300, 0.0298 / 0.0298. Branch vs main differ by ~0.013 at M=2-8
  (the split vs non-split change; same-arm noise ~0.004, either arm's error ~0.03). **Measured**
  (`data/raw/moe-memset/ksplit-correctness-realw.jsonl`).
- GSM8K 5-shot, 1,319 items, AITER on, one GPU, main / branch / branch / main, every server log 1,319 requests:
  strict 0.8749, 0.8832 (main) vs 0.8719, 0.8734 (branch), flexible pooled 0.8548 both; McNemar p ≥ 0.23 for every
  pair. A difference below ~1 point is **Not established**. The branch arm was the rule ported onto the image's
  AITER 0.1.29.post1, not a main build (`ksplit-correctness-gsm8k.jsonl`).
- Feeds: upstream (aiter#9383 correctness evidence).

### F49. vllm#72433 (F36's tuned Triton MoE config) is closed: AITER is the default MoE path on ROCm
- A reviewer requested changes, citing that official recipes set `VLLM_ROCM_USE_AITER=1`, so the Triton
  fused-MoE config is read only with AITER off. The PR was closed on 2026-12-08. **Observed** (PR page).
- The objection holds on our own numbers: AITER on runs c=1 at about 4.6 ms TPOT (F44, F45), faster than the
  tuned Triton path's 5.20 ms (F36). F36's measurements stand; what was wrong was the choice of target. The
  remaining use case is deterministic serving with AITER MoE off (F44), which was judged too narrow to argue.
- Selection rule going forward: an upstream change is chosen only if it helps the default configuration of
  the official recipe. vllm#72424 (tuner prune) is unaffected and stays a draft.
- Feeds: article (measure the path users run); upstream (closed).

## 2026-12-07

### F48. The QSA AITER prefix-hit regression (F30, F42) is host time: plan and gather launches, not GPU kernels
- The 592-token hit prefill step is host-bound: the GPU finishes 0.2 ms after `execute_model` returns in every
  arm, and the ten QSA layers' GPU time is about equal (off 4.10, gather 3.88, perhead 4.37 ms). AITER adds 16
  launches per layer (perhead 32). **Observed** (profiler, `data/raw/qsa/prefix-hit-trace/trace-*.jsonl`).
- Host split per hit step, gather / perhead (ms): plan 2.11 / 3.55, gather index build and launches 2.28 / 3.36,
  other QSA host 0.64 / 0.60, minus off's Triton forward −1.52, residual outside the op +2.22 / +5.13; sum
  5.74 / 11.12 against TTFT deltas 5.31 / 10.93 (off 90.85, gather 96.16, perhead 101.78 ms). **Measured**
  (`probe.jsonl`; repeated in `probe-events.jsonl`). The QSA op alone is 55-74% of the delta.
- The residual tracks the growth of the op's GPU span; a host wait on GPU work queued behind it is
  **Inferred**, where the host waits is **Not established**. GC is ruled out.
- Untested (**Not established**): a query-length threshold that keeps short prefills on Triton; building the
  gather index once per step instead of per layer.
- Feeds: call-site design note for any gfx942 QSA wiring (vllm#67036 territory); article.

### F47. AITER's gfx942 packed QSA prefill loses at HK=2 because K/V of the two heads are interleaved; a head-major layout recovers most of it
- The gap is all in `sparse_prefill_direct_packed_bf16_d256`: at 16K one HK=2 call takes 759 µs against 263 µs
  per HK=1 call. Counters: L2 hit 60% vs 85%, DRAM read requests 26.4M vs 4.8M for one HK=1 call
  (9.6M for the two). **Measured**
  (`data/raw/qsa/hk2-profile/kernels.jsonl`, `counters.jsonl`). That the 512 B per-head interleave of packed
  K/V breaks L2 locality is **Inferred**.
- Packing K/V head-major (one contiguous region per head; one file,
  `aiter/ops/flydsl/kernels/qsa/sparse_prefill_direct_packed.py`): HK=2 at 16K 847 → 567 µs, 32K 1121 → 873,
  64K 1382 → 1076 (two HK=1 calls: 616 / 830 / 1061); 8K 555 → 543; output bitwise equal to main. L2 hit after
  the change 81.4% (16K), 59.0% (32K). **Measured** (`timing.jsonl`, `counters.jsonl`), main and the change in
  the same session on two GPUs, not on one.
- Re-timed on one GPU, main (QSA files of `f3f7f029a`) and the change alternating, 3 rounds: HK=2 8K 570 → 549 µs
  (1.04x), 16K 862 → 573 (1.50x), 32K 1192 → 868 (1.37x), 64K 1498 → 1123 (1.33x); output hashes equal for the
  HK=2 call and both HK=1 calls. **Measured** (`data/raw/qsa/hk2-profile/interleaved-one-gpu.jsonl`).
- Not covered: 128K (raw-K/V path, still 1.66x slower than two calls), 16,384-row chunks (still 9-11% slower),
  serving e2e, an HK=1 bitwise test.
- Feeds: upstream (draft [ROCm/aiter#9384](https://github.com/ROCm/aiter/pull/9384), open at the time of
  writing; independent of aiter#7556, which edits the same file); article.

### F46. On AITER main the F45 sort gain halves (~1% c=1 TPOT, Derived), because main's default sort is already faster
- Main's opus sort runs 5.1-5.4 µs at M=1-8 (image 7.0-7.8). FlyDSL one-shot is faster only up to M=8 on main
  (M=1 5.12 → 4.03, M=8 5.41 → 4.43 µs/call) and 0.4-0.65 µs slower at M=9-16 (it walks tokens in 8-row
  chunks), so a main-based rule caps at M ≤ 8. **Measured** (`data/raw/moe-router/main-ceiling*.jsonl`).
- ~45 µs per c=1 step, ~1% TPOT: **Derived**, not measured end to end on main. KL unchanged within noise
  (`main-kl.jsonl`); per-expert sets identical (`main-sort-check.jsonl`).
- F45's −2.2% therefore holds for the image's AITER only. Decision: the AITER branch is kept locally
  and not opened as a PR for now; the gain is below what is worth a reviewer's time without an e2e on main.
- Feeds: article (an image-measured gain that does not transfer to upstream main).

### F45. Routing AITER's decode MoE sort to FlyDSL's one-shot kernel (M ≤ 16) cuts c=1 TPOT 2.2% on MI300X
- A dispatch rule in `aiter/fused_moe.py`: on gfx942, with no EP mask, no device token count and no forced
  backend, a sort goes to FlyDSL only when it runs one-shot (M ≤ 16 here), otherwise to opus. Sort time
  7.04 → 4.03 µs/layer. Multiphase is avoided (it lacks aiter#7349 in this image; open aiter#7354).
- e2e, official FP8, AITER on, ABABAB on one GPU, every server log with exactly its 284 requests: c=1 TPOT
  4.574 / 4.578 / 4.600 → 4.460 / 4.495 / 4.479 ms (−2.2%, 3/3), c=8 −1.0% (ranges overlap), c=32 −0.1%
  (stays on opus by design). **Measured** (`data/raw/moe-router/e2e.csv`). The ~100 µs/step fits 3.0 µs x 40
  layers. **Derived**.
- Per-expert token sets are identical at M=1-32; only order within an expert changes, and `fused_moe` output
  differs at the atomic floor. **Observed**. e2e quality was not graded; staying within F39's existing
  nondeterminism is **Inferred**.
- A fused gate+sort+q1 kernel is bounded at ~3.7 µs/layer (~3% c=1, **Derived**); not prototyped.
- Feeds: upstream (AITER dispatch PR candidate); article.

### F44. Follow-up to F39: the only deterministic option found costs +16.7% c=1 TPOT; the CK stage-2 atomic add is the likely source
- In the CK MoE path used here, stage 2 (down projection) writes its output with `AtomicAdd` and stage 1
  with `Set`. **Observed** (kernel template). That the atomic accumulation order causes F39 is **Inferred**.
- `AITER_FLYDSL_FORCE_REDUCE=1` does not restore repeats (0/12); `VLLM_BATCH_INVARIANT=1` does not start
  with this model ("not supported for GDN_ATTN"). **Observed**. No non-atomic CK stage-2 switch was found.
- `VLLM_ROCM_USE_AITER_MOE=0` is repeatable (two servers agree within ~0.4%) and costs c=1 TPOT 4.62 → 5.39
  ms (+16.7%) with MTP off, 3.52 → 3.85 ms (+9.4%) with MTP k=3. **Measured**
  (`data/raw/mtp/moe-off-tpot.jsonl`). c > 1 was not tested.
- Recipe c=1 throughput under the rendered MI300X command, 3 reps: 296 / 319 / 322 tok/s (median 319); the
  Python-frontend control 291 / 361 / 316. F34's 336 was a single run inside that spread. **Measured**
  (`data/raw/recipe-mi300x/results-rendered.jsonl`). The MI300X recipe entry is draft
  [vllm#72457](https://github.com/vllm-project/vllm/pull/72457), open at the time of writing.
- Feeds: upstream (AITER MoE determinism issue, held with the other comments); article.

### F43. Follow-up to F37: keeping AITER's split-K only in the M=1 bucket gets the full c=2-8 gain; on two more shapes splitting never wins
- `fused_moe` passes the next power of two of M to `get_ksplit`, so M=9 (bucket 16) does not split; the
  `heuristic_ksplit` column of `ksplit-microbench.csv` used unpadded M and is wrong for non-power-of-two M
  (timings unaffected). **Observed** (source read and timing).
- `get_ksplit` patched to split only in the M=1 bucket, ABAB x 3 on the fixed `ab_seq.sh`, MTP off, every
  server log with exactly 240 requests, median TPOT: c=1 +0.3%, c=2 −1.8%, c=4 −2.1%, c=8 −3.7%, in line with
  F37's global-flag bound. **Measured** (`data/raw/moe-memset/ksplit-patched-e2e.csv`). An earlier run of this
  arm had two rounds shared with another job (330 and 348 requests against 240) and is discarded. F37's
  MTP-off rows were rechecked: all 6 server logs show exactly 240 requests.
- Synthetic weights, E128/top-8/I768 and E64/top-6/I1408: wherever the default splits (M=1-4) no split is
  6-10% faster. Across 33 shape x M cells the split wins only at the model's M=1 (4%). **Measured**
  (`ksplit-shapes.csv`). Counting 2 x inter tiles halves the losing cells (12 → 6 of 33); a "split only if
  tiles ≤ 64" rule rests on one cell and is **Not established**. Other CU counts, real weights for the
  extra shapes, and MTP were not tested.
- Feeds: upstream (draft [ROCm/aiter#9383](https://github.com/ROCm/aiter/pull/9383), open at the time of
  writing: no split at padded M ≥ 2 on gfx942 304-CU block-scale stage 1); article.

### F42. QSA on gfx942, AITER side: a 304-CU calibration row gains 1.06x geomean; the strided-K/V gain is the per-head split; the strided pool cannot read vLLM's served cache (corrects F30's prefix-hit numbers)
- 304-CU calibration, sweep 4 (28 shapes, 8K-128K x chunks 2K-16K, 8 rounds), vs the shipped 80-CU row:
  `union_min_rows=4096, pack_tokens_per_row=0, union_ratio=5` gives geomean 1.061, max 1.48 (16K/16384),
  min 0.976; `union_ratio=4` gives geomean 1.058, min 0.991; `union_ratio=6` falls to 0.698 (a cliff).
  Errors unchanged. **Measured** (`data/raw/qsa/aiter-platform-sweep/sweep4.jsonl`). BF16 only; not served.
- aiter#7556's strided pool vs gather + one HK=2 call: 1.15-1.40x at ≥16K, but one HK=1 call per KV head
  on packed contiguous K/V is equally fast (pool within 2% of that control, except 25% slower at
  128K/2048); at 8K the split loses (0.85-0.89). **Measured** (`data/raw/qsa/strided2-*-gfx942.jsonl`).
  Why the HK=2 schedule loses on gfx942 is **Not established**.
- The pool refuses vLLM's served QSA cache: the per-head page is padded to the hybrid page size, 11,050 rows,
  and the pool needs rows_per_page % 4 == 0, so every call fell back to the gather. **Observed**
  (`data/raw/qsa/e2e-prefill-perhead/pool-fallback-log.txt`).
- e2e with the per-head split on stock AITER (rounds off/gather/perhead/perhead/gather/off): TTFT 32K
  0.986 / 0.904 / 0.883 s (perhead 2.4% under gather, both rounds); 8K no gain. Prefix hit 0.0883 /
  0.0966 / 0.0978 s: both AITER arms ~9% slower than off in every round; the split does not change it.
  **Measured** (`data/raw/qsa/e2e-prefill-perhead/scenarios.jsonl`). Cause **Not established**.
- Correction to F30: its prefix-hit medians, excluding rep 0, are 0.0897 → 0.0932 s (0.962), not
  0.090 → 0.094. The direction stands.
- Feeds: upstream (the ("gfx942", 304) row, exact-match only, is draft
  [ROCm/aiter#9419](https://github.com/ROCm/aiter/pull/9419), open at the time of writing; per-head dispatch
  parked); article (a microbench gain attributed to the wrong change).

### F41. `benchmark_moe.py` understates in-model fused-MoE gains at small M because its 10 captured calls share one routing; the tuner's picks are unaffected
- Kernel time per call at M=1, first + second GEMM, default → tuned (F36 shape): in the model 23.43 + 8.13
  → 12.36 + 5.78 µs (−42.5%); standalone with independent routing per call −41.9% (40 weight sets) and
  −43.2% (1 weight set); `benchmark_moe`'s shared routing 15.49 + 6.25 → 10.22 + 4.57 (−32.0%). Whole-call
  timing dilutes it further: shared 44.0 → 37.0 µs (−15.8%), independent 54.7 → 41.1 µs (−24.7%, 13.5 µs
  saved per call vs 13.4 µs per layer in the model). At M=128 every method gives −16%. **Measured**
  (`data/raw/fmoe-tune/mb-methodology.jsonl`).
- That re-read expert weights stay in L2/MALL and the default config suffers more from HBM latency is
  **Inferred**; no cache counters were collected.
- Re-tuning bs 1/4/8 with per-call routing picks different configs that tie the originals (−0.7% to +1.1%,
  3 interleaved reps). **Measured**. So the tuned file is unaffected; other shapes **Not established**.
- Decision: no vLLM PR (it would change reported speedups only). Feeds: article (benchmark methodology).

### F40. The 3-4x lower TTFT under MTP at c=8/32 (baseline.md) is a synchronisation artefact of fixed-length benchmarks
- With fixed output length and `--ignore-eos`, MTP-off requests finish together and their replacements
  prefill as one batch of 8 (~290 ms TTFT); MTP desynchronises request speeds, so replacements prefill
  alone (~100 ms). Prefix-cache hits were 0 in every cell. With `--random-range-ratio 0.5` on output length,
  MTP-off c=8 TTFT drops to 88 ms, against 98-103 ms with MTP k=3. **Measured** (one run per cell;
  `data/raw/mtp/ttft-*.jsonl`); the mechanism is from client-side per-request TTFT clusters only.
- MTP does not make prefill faster. Feeds: article (benchmark hazard: fixed-length runs inflate TTFT).

### F39. AITER's fused MoE makes temperature-0 decoding non-repeatable on MI300X, which is why MTP acceptance varies (F35)
- 12 fixed prompts, temperature 0, c=1, 256 tokens, 3 passes per server. AITER off with MTP k=3: 3 fresh
  servers × 3 passes give identical output hashes and acceptance 0.5088 every time. AITER on: no prompt
  repeats on the same server (0 of 12); aggregate acceptance 0.500-0.523, per request 0.36-0.67.
  **Observed** (`data/raw/mtp/acceptance.jsonl`).
- It is the base path, not MTP: AITER on without MTP is also non-repeatable. Only
  `VLLM_ROCM_USE_AITER_MOE=0` restores exact repeats (acceptance 0.5237); disabling AITER linear, RMSNorm
  or MHA alone does not, and `AITER_KSPLIT=1` does not. **Observed** (consistent with F22).
- Which operation inside AITER's MoE is order-dependent is **Not established**; c > 1 and
  `VLLM_BATCH_INVARIANT` were not tested.
- Feeds: article (MTP benchmarks on AITER need many rounds); upstream (AITER MoE determinism issue).

### F38. Retracted: the "server unreachable with MTP k=1 + AITER on at c=4" was two benchmark scripts colliding
- Not reproducible: official FP8, AITER on, MTP k=1, c=4, 6 benches of 16 requests per server, on the nightly
  and on `qwen4-gfx942`: 6/6 complete, `/health` fine, no error lines. **Observed**
  (`data/raw/mtp/f38-repro.jsonl`).
- The failing runs used `scripts/fusion/ab_seq.sh`, which hardcodes port 8311 and container name `ab-S` and
  removes the container after each cell. Two jobs (the F37 MTP arm and the #35 sort e2e) ran it at the same
  time; their cell boundaries are seconds apart, 7 of 18 MTP cells failed 0/32, and 4 of 6 server logs are
  empty. A prior run without the second job was 18/18. The collision itself was not captured: **Inferred**
  (`data/raw/mtp/f38-collision-timeline.jsonl`).
- Consequences: the F37 MTP k=1 cells are invalid; any number from runs of that script during the overlap
  window is unusable until its server log shows the requests arrived.

### F37. AITER's CK MoE split-K heuristic splits at M=2-8 on this shape, where no split is faster
- `get_ksplit` returns 8 / 4 / 2 / 2 / 2 for M = 1 / 2 / 4 / 6 / 8 on E256, top-8, inter 512, 304 CUs, and
  0 from M=12. Per `fused_moe` call, `AITER_KSPLIT=1` vs default: M=1 +4.2% (split wins), M=2 −5.4%, M=4
  −4.2%, M=6 −6.1%, M=8 −8.1%, M=12-32 ±0.4% (same path, control). Forcing splits at M ≥ 12 is 2-16%
  slower. **Measured** (`data/raw/moe-memset/ksplit-microbench.csv`).
- e2e, official FP8, AITER on, one server per GPU, ABAB × 3, MTP off, TPOT: c=2 5.336 → 5.266 ms
  (−1.3%), c=4 6.332 → 6.211 (−1.9%), c=8 8.198 → 7.988 (−2.6%), c=16 control −0.3%; c=1 flat.
  **Measured** (`ksplit-e2e.csv`). Output differences between settings are at the atomics noise level;
  quality was not graded.
- A rule "split only when tg_num × 8 ≤ cu_num" (M=1 only here) fits this one shape on one GPU; whether it
  holds for other shapes or CU counts is **Not established**.
- Feeds: upstream (AITER heuristic change or tuned `ksplit` rows; needs a second shape first); article.

### F36. A tuned Triton MoE config for MI300X (E=256, N=512, FP8 block) cuts default-stack c=1 TPOT 9.7%
- vLLM's default ROCm path (AITER off) has no MI300X config for this shape. With the tuned 16-key JSON,
  one GPU, ABAB × 3, all rounds clean, median TPOT: c=1 5.76 → 5.20 ms (−9.7%; 165 → 181 tok/s), c=8
  8.71 → 8.55 (−1.9%, rounds −2.3 / +0.1 / −1.9%, within noise), c=32 14.60 → 14.15 (−3.1%), c=128
  33.68 → 32.13 (−4.6%). GSM8K 5-shot 1,319: 0.881 → 0.886. **Measured**
  (`data/raw/fmoe-tune/serve-triton-e256n512.jsonl`). 3-4 Triton JIT compiles per server fell into some
  timed windows in both arms; the table uses medians.
- In-model trace at batch 1: `fused_moe_kernel` 1.26 → 0.72 ms per decode step (80 launches, −43%),
  against a 0.56 ms TPOT drop; at batch 8, 0.15 ms against 0.17 ms. **Measured**; the match is
  **Derived**. The tuned grid at batch 1 is 4× larger; that the parallelism explains it is **Inferred**.
- The standalone `benchmark_moe` microbench shows only −13% at M=1 (never slower at any M); why it
  understates the in-model gain is **Not established**.
- Feeds: upstream (draft [vllm#72433](https://github.com/vllm-project/vllm/pull/72433), open at the time of writing; closed 2026-12-08, F49); article (tune and validate in the model, not only in
  `benchmark_moe`).

### F35. Stacked, our runtime and checkpoint changes give −3.8% c=1 TPOT over AITER-on stock: under the 5% release gate
- Full-build trees, one GPU per block, arm order 0123 / 3210 / 0123, gate declared before the run in
  `combined-stack.md`. TPOT relative to arm 1 (official FP8, AITER on), MTP off: arm 0 (AITER off)
  1.251 / 1.058 / 1.121 at c=1 / 8 / 32; arm 2 (+ `wvSplitK` vllm#72420 at `b679d14d`) 0.989 / 0.994 /
  1.000; arm 3 (+ shared-expert block FP8 variant S with AITER shared-expert fusion) 0.962 / 0.963 / 0.986
  (c=32 ranges overlap). c=1: 4.584 → 4.409 ms, 203.9 → 213.4 tok/s. **Measured**
  (`data/raw/combined-stack/`).
- The two steps add up (−1.1% and −2.7% at c=1) with no visible interaction. **Derived**.
- Quality, arm 3 vs arm 1: KL 0.01866 vs 0.01785, top-1 0.9036 vs 0.9089; GSM8K n=400 0.9725 vs 0.9675
  (McNemar p = 0.63). No resolvable difference. **Measured**.
- MTP k=3 at c=1 is unresolved: within-arm spread ~20%, and TPOT follows the logged draft acceptance,
  34-48% for the same arm and prompts, which is larger than any arm difference. **Observed**. Ranking
  arms under MTP is **Not established**.
- Decision: no Line B release on this evidence. About 2.7 of the 3.8 points need the checkpoint; the rest
  reaches users through the runtime PR.
- Feeds: OSS model (negative release decision); article (what a third of a 2.7%-per-step stack is worth;
  MTP acceptance noise as a benchmarking hazard).

### F34. The upstream nightly serves Qwen4-35B-A3B-FP8 on one MI300X once the recipe drops `--monokernel` (follows F32)
- The recipe's AMD command (AITER on, `--monokernel`, MTP k=3 AMD override) on the nightly image stops at
  engine start with a validation error: `--monokernel` supports gfx950 only. A clean refusal, not a
  kernel fault. The recipe's MXFP4 `--quantization-config` is gfx950-only by the recipe's own text and
  was left out. **Observed**.
- Same command without `--monokernel`, AITER on: `max_model_len` auto = 1,048,576 with 5.97M KV tokens;
  thinking, tool call and image input work; pass-key 9/9 at 2K/8K/35K and 5/50/95% depth; GSM8K 5-shot
  1,319, thinking off = 0.9575 (the B200 verify PR #72007 reported 0.955). **Measured** (task #30).
  Full run (nightly, AITER on, MTP k=3): pass-key 12/12 at 2K/35K/143K/572K; GSM8K 0.954 (AITER off
  0.956); MTP mean acceptance length 2.66; image input partial (one of four objects missed). Output tok/s
  AITER on / off: c1 336 / 284, c16 1918 / 1799, c64 3845 / 3659. **Measured**, one run per cell; the
  AITER-off arm ran at the same time on another GPU, so the on/off ratio is not a matched pair.
  Recipe change committed locally (task #30), awaiting verification.
- Feeds: upstream (recipe "verify MI300X" PR: nightly image override, no `--monokernel`, no MXFP4);
  article.

### F33. A single-launch hyper-connection kernel on gfx942 is correct but not faster than AITER's two kernels
- A HIP kernel doing a whole HC site in one launch (combine, RMS, down + inject GEMMs, SiLU, up GEMM,
  gated mean; 130 blocks; design after aiter#9307 for RDNA4) matches the AITER `gr_skinny_*_hc4` pair
  bitwise at M=1-3 (4.8e-7 at M=4). **Measured** (random inputs, not run in the model).
- 78 chained sites, cold weights, graph replay, median per site: M=1 10.98 vs 10.19 µs (AITER), M=2
  15.71 vs 12.31, M=4 25.06 vs 14.49. Kernel time alone at M=1 9.94 vs 10.02 µs. **Measured**
  (`hc-gemm-fusion.md`, `data/raw/hc-gemm-fusion/`).
- The in-kernel block handoff costs about 3 µs, about what the kernel boundary costs. **Derived** from
  cut-down builds. That the cause is the cross-XCD memory path (separate L2 per XCD) is **Inferred**.
  A single shared atomic counter cost about 7 µs (128 serialized atomics).
- Ceiling: at most ~1 µs per site, ~80 µs per step (< 2% of TPOT). Not integrated.
- Second design (260 blocks, one shared atomic arrive counter): bitwise equal at 1/2/4/8 tokens, 0
  mismatches over 2,000 launches with a side-stream matmul, but per site in an 80-site chain AITER vs
  this design is M=1 8.8 vs 28.1 µs, M=2 10.8 vs 28.5, M=4 13.8 vs 34.9, M=8 19.6 vs 48.0. **Measured**
  (`data/raw/hc-gemm-fusion/single-launch-260block.jsonl`). The AITER arm reads 8.8 here and 10.19 in the
  first harness at M=1: compare within a harness only. Serialized atomics across the 8 XCDs as the cause
  is **Inferred**; whether more CUs shorten the load phase is **Not established**. Stopped by its
  pre-set rule.
- Feeds: article (on MI300X a grid-wide handoff costs about a kernel launch); upstream (negative, a
  data point for aiter#9307's CDNA question).

### F32. The upstream ROCm nightly image carries gfx942 code for every vLLM native extension; the in-tree Qwen4 recipe omits MI300X
- `vllm/vllm-openai-rocm:nightly-899943466f2d` (upstream main, 2026-12-07): `_C`, `_C_stable_libtorch`,
  `_moe_C_stable_libtorch` and `_rocm_C` list gfx942 code objects (`clang-offload-bundler --list`; the
  bundles are compressed, so `strings` finds nothing). **Observed**.
- vLLM main carries `recipes/models/Qwen/Qwen4-35B-A3B.yaml` (Qwen4 support merged in #71659): AMD
  entries are MI350X/MI355X only and point to `vllm/vllm-openai-rocm:qwen4`, which is gfx950-only (F1),
  so the recipe as written fails on MI300X. **Observed** (source read).
- Whether the nightly serves Qwen4 correctly on MI300X is **Not established** until task #30's serve run.
- Feeds: upstream (recipe "verify MI300X" PR with an image override); article (the dedicated image vs
  the nightly on gfx942).

### F31. Correction to F28: the decode MoE memset is the CK stage-1 split-K workspace zero, and removing it gains nothing at c=1
- The fill is not `moe_buf.zero_()` (F28's inference was wrong): a `Tensor.zero_` trace shows no MoE call,
  and the fill sits between the input quant and the stage-1 GEMM. At M=1 `get_ksplit` returns 8 for this
  shape, so CK stage 1 runs split-K over a zeroed fp32 workspace that `silu_and_mul` then reads. With
  `AITER_KSPLIT=1` the 200 fills and the separate `act_and_mul` disappear. **Observed** (control).
- Per layer at c=1 (eager): split-K 12.6 µs (GEMM 8.1 + memset 2.0 + act 2.5) vs non-split 13.1 µs.
  e2e, official, AITER on, one server per GPU, ABAB × 3, `AITER_KSPLIT=1` vs default: TPOT c=1 +0.2%
  (noise), c=8 −2.2% (rounds do not overlap), c=32 −0.8% (overlap). **Measured**
  (`moe-memset.md`, `data/raw/moe-memset/`). A fold keeping split-K has a ceiling of ~80 µs/step
  (~1.7%). **Derived**.
- Decision: no memset PR. Lead: the default split-K choice may be wrong near M=8 on this shape; a scan
  over M 4-32 is needed before any change. Graph-mode memset duration was not measured.
- Feeds: upstream (negative; split-K heuristic lead); article (a 4% kernel that is not 4% of time).

### F30. QSA sparse prefill via AITER on gfx942 (F12): 1.07-1.16x TTFT up to 128K, but a prefix-cache hit is 4% slower, and an open gfx950 PR claims the same call site
- One GPU, rounds off/on/on/off, every prefill routed to AITER: TTFT 8K 0.255 → 0.221 s, 32K 1.010 →
  0.913, 64K 2.063 → 1.899, 128K 4.247 → 3.968 (1.07x); ordering holds in every round. Mixed batch (8
  decode streams + a 16K prompt): long-prompt TTFT 0.515 → 0.450 s, decode TPOT 9.11 → 9.01 ms.
  **Measured** (`data/raw/qsa/e2e-prefill-threshold/`).
- Prefix-cache hit (18K prompt resent, ~2K recomputed): 0.090 → 0.094 s, slower in every on round,
  against a microbench where attention alone is 1.89x faster at that shape. **Measured**; the cause (host
  plan overhead per call, the K/V gather) is **Not established**.
- Microbench with the gather: 1.89x at 16K down to 1.03x at 128K (chunk 2048), max |diff| ≤ 7.8e-3, no
  crossover below 128K. **Measured** (`data/raw/qsa/prefill-threshold-gfx942.jsonl`).
- The gather exists because gfx942 `qsa_sparse_prefill` takes `kv_slots` only over a contiguous
  [P, HK, 256] pool and vLLM's cache interleaves K and V (source read). AITER's gfx942 prefill is tuned
  for an 80-CU part and logs a warning on 304 CUs; headroom there is **Inferred**.
- Overlap: vllm#67036 (open, conflicting) wires the same call site for gfx950 only, with strided K/V
  (aiter#7556, gfx950 only). An independent gfx942 PR would duplicate the call site.
- Feeds: upstream (coordinate on #67036, or add strided K/V to AITER's gfx942 prefill, which removes the
  gather); article.

### F29. A gfx942 wvSplitK retune (YTILE 1 for bf16 K ≥ 2048, cases for 6-8 rows) cuts c=1 TPOT 2.0%
- Decode issues 485 dense-GEMM launches per step over 15 shapes: the 7 trunk projections plus the HC GEMMs
  8192×256 and 272×8192 (161 calls/step), router 256×2048, shared-expert gate 1×2048, GDN `in_proj_ba`
  64×2048 and lm_head. **Observed** (eager profiler). Graph-captured calls never reach Python, which is
  why a Python-side shape hook records nothing under CUDA graphs.
- Kernel sweep, cold MALL: vLLM sends ≥ 6 rows to hipBLASLt at up to 2× the 5-row `wvSplitK` time; on
  gfx942 bf16, YTILE 1 is 4-19% faster than the current tile on K ≥ 2048 (qkv_proj 9216×2048, 1 row:
  13.5 → 10.9 µs); YTILE 1 with UNRL 4 spills at 6-8 rows (3-5× slower). A draft dispatch cuts dense-GEMM
  time per step 3.6% / 2.1% / 9.3% at 1 / 4 / 8 rows; no shape worse by > 3% except o_proj at 8 rows
  (+0.38 µs). **Measured** (`wvsplitk-m8.md`, `data/raw/skinny-gemm/`). Under CUDA graphs only 1/2/4/8
  rows run. At 10-12 rows `wvSplitK` gains nothing and at 16 it loses on every shape, so the useful
  range is 6-8 (activations stop fitting LDS when K×N > 32K). **Measured**.
- e2e, official FP8, AITER on, one server at a time, arms alternated × 3: TPOT c=1 4.592 → 4.502 ms
  (−2.0%), c=8 8.206 → 8.114 (−1.1%); GSM8K 0.8506 → 0.8522 (McNemar p = 0.94). **Measured**. The e2e arm
  ran the same kernels from a standalone build through a `utils.py` overlay, not the full-build draft.
- Full builds, upstream main `6e6d799` vs the PR branch, one GPU, ABAB × 3: TPOT ratio AITER on c=1
  0.987 (3/3 pairs), c=8 0.996 (within spread); AITER off c=1 0.988, c=8 0.986. **Measured**
  (`data/raw/skinny-gemm/e2e-fullbuild.csv`). Smaller than the overlay's −2.0%: different base and
  tighter bounds. The e2e ran one revision before the final bounds (one call site at 1 row differs).
- Not established: MTP k=3 cells (acceptance length moved up to 5% between arms).
- Overlap: nothing upstream covers gfx942; vllm#69879 (gfx1100, 6-8 rows) touches the same switch.
- Independent verification of the final commit `b679d14d`: tests 520 passed / 2,534 skipped; c=1, 4 reps vs main,
  matched in time but main always first in each rep, PR lower in 4/4 pairs, mean ratio 0.989
  (`data/raw/skinny-gemm/verify-b679d14d-e2e.csv`). **Measured**. Opened as draft
  [vllm#72420](https://github.com/vllm-project/vllm/pull/72420), open at the time of writing; closed 2026-12-08 (F59).
- Feeds: upstream (vllm#72420); article (where the dense-GEMM third of decode goes).

### F28. The 215 µs/step memset at c=1 decode is launched inside each layer's routed experts
- **Superseded by F31**: the owner inferred below is wrong; see F31 for the controlled attribution.
- `fillBufferUnAligned`: all 200 launches in a 5-step eager trace fall inside `mlp.experts` ranges
  (40 layers × 5 steps), none elsewhere. **Observed** (`record_function` ranges, `shared-expert-fp8.md`).
- Candidate owner from source: `moe_buf.zero_()` in AITER `fused_moe` on the atomic GEMM2 path taken when
  the sort block size is not 16. **Inferred**: no control disabled the zeroing.
- Feeds: upstream (fold the zeroing into the sort kernel or take the BM16 path; ~4% of c=1 TPOT is at stake,
  Derived from 215 µs over 4.58 ms).

### F27. Official FP8 + shared expert in block FP8 + AITER shared-expert fusion: −2.8% c=1 TPOT, under the 3% gate
- Variant S: official checkpoint with the shared expert's 120 tensors (40 layers) in block FP8 [128,128],
  all other shards byte-identical; the fusion engages on layers 0-39. **Observed** (server log).
- One server per GPU, ABAB × 3, official (AITER on, flag off) vs S (AITER on, flag on): median TPOT c=1
  4.578 → 4.449 ms (−2.8%), c=8 8.218 → 7.970 (−3.0%), c=32 12.693 → 12.459 (−1.8%; round ranges
  overlap). **Measured** (`data/raw/shared-fp8/`).
- Quality: KL vs official 0.0186 (official with AITER on 0.0172, floor arms 0.0148-0.0168); GSM8K n=400
  0.975 vs 0.9725; tool-call n=200 0.865 vs 0.850, CIs overlap. **Measured**, no resolvable difference.
  MTP, thinking mode and long context: **Not established**.
- Decision: not a release candidate on its own (pre-declared gate 3% at c=1). It stacks with other gains;
  revisit as a component of a combined release. F26's −3.7% (two servers sharing a GPU) is the less
  reliable of the two numbers.
- Feeds: OSS model (component, borderline); article.

### F26. AITER's shared-expert fusion refuses the official checkpoint; with an FP8 shared expert it cuts c=1 TPOT 3.7%
- `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` folds the shared expert into the routed AITER MoE as expert
  257 and moves the gate sigmoid into the top-k kernel, removing the shared-expert gate/mul/act glue. On the
  official FP8 checkpoint it is skipped on all 40 layers ("FP8 ignores routed and shared experts
  inconsistently"), because the shared expert is BF16 and the routed experts FP8; it engages on all 40
  layers of trunkA, where the shared expert is block FP8. **Observed** (server log; `moe-glue.md`).
- trunkA, AITER on, flag off vs on, one GPU, two servers at 0.45 memory each, benches A B B A A B × 3,
  bus id checked: median TPOT c=1 5.110 → 4.921 ms (−3.7%), c=8 8.285 → 8.010 ms (−3.3%), within-arm
  spread < 0.4%. **Measured** as a ratio only; absolute TPOT is inflated by the shared GPU
  (`data/raw/moe-glue/speed.csv`).
- KL vs official FP8 (AITER on): official 0.0172, trunkA + flag 0.0230; trunkA without the flag was
  0.0242 in the default stack (AITER off), so not a matched comparison. All near the floor (F17). No task score, MTP or long-context run with the flag: **Not established**.
- Implication, **Inferred**: a checkpoint that quantizes only the shared expert to block FP8 (on top of
  the official one) would get this fusion; F17 shows no resolvable KL cost for that component (0.0173
  vs control 0.014-0.016). Not yet built or measured.
- Feeds: OSS model (shared-expert-FP8 variant); upstream (the flag is silently inert on the official
  checkpoint; worth a docs note or an issue); article.

### F25. At decode sizes no FP8 trunk GEMM path beats BF16 on gfx942 once its quant kernel is counted (explains F14)
- Trunk GEMM time per decode step, summed over the 7 fused trunk shapes (170 GEMMs per token), weights
  cold in cache, each FP8 row including its activation-quant kernel: M=1 BF16 (vLLM `wvSplitK`) 1,055
  µs; block-FP8 Triton 3,043; block AITER CK 2,341; PTPC hipBLASLt 1,692; PTPC AITER CK 1,721;
  per-tensor `wvSplitKQ` 1,061. M=8: BF16 1,665; block AITER 2,394; PTPC hipBLASLt 1,736. The quant
  kernel alone is 2.7-3.1 µs, the per-kernel floor, as long as a whole BF16 GEMM on 4 of the 7 shapes.
  **Measured** (`gemm-skinny.md`, `data/raw/gemm-bench/`).
- Without the quant kernel, FP8 would win: `wvSplitKQ` 711 vs 1,080 µs at M=1 (−34%; exists only for
  M ≤ 4), PTPC `_scaled_mm` 1,174 vs 1,665 at M=8 (−29%). **Measured**. Roofline: BF16 reaches 2.69
  TB/s overall; an ideal FP8 trunk saves at most 474 µs per step (≤10.3% of TPOT), of which 325 µs is
  the floor of 130 small calls that only fewer kernels can remove. **Derived**. After the bench-to-serving
  discount, fused-quant `wvSplitKQ` is about 3-5% at c=1 (**Inferred**).
- BF16 time jumps at M=6, where `wvSplitK` stops (n ≤ 5) and hipBLASLt takes over; MTP verify and c=8
  decode sit there. **Measured**; a `wvSplitK` for M 6-16 as an upstream opportunity is **Inferred**
  (task #20).
- Loading (source read): `Fp8Config` has one global `weight_block_size`, so it cannot mix block experts
  with a per-channel trunk; compressed-tensors has no FP8 path for the Qwen4 PLE. Any FP8-trunk arm
  needs a runtime change.
- Feeds: article ("the quant kernel is the floor"); upstream (BF16 `wvSplitK` for M 6-16; weight-only
  FP8 skinny GEMM for gfx942; norm + quant fusion); OSS model: no FP8-trunk release.

### F24. On gfx942 AITER already fuses hyper-connections for decode; the remaining glue is in the MoE block (follows F19)
- An HC site at c=1 decode is 3 launches / 11.2 µs with AITER on (two FlyDSL skinny GEMMs, 5.67 + 4.14
  µs, plus a 1.84 µs pointwise combine) and 5 launches / 23.9 µs with it off; the HC chain falls from
  about 1,865 µs (22.7% of kernel time) to about 877 µs (13.7%) per step. **Observed** rows,
  **Derived** totals (two profiled runs of 8 steps, not matched in time;
  `data/raw/hc-fusion/chain-decode1.csv`). Part of F18's AITER gain is this.
- A whole-site fused HC kernel is not worth starting: the two kernels read 8.65 MB per site at
  0.8-1.0 TB/s (latency-bound), the byte floor is 1.6 µs per site, and the K=8192 reduction followed
  by the up projection needs a grid sync. **Inferred**.
- Larger remaining target: MoE glue per layer, a `fillBuffer` memset (215 µs/step), the shared-expert
  gate sigmoid (206) + multiply (163) and the shared-expert activation (200); fusing the gate pair
  alone is an estimated 2.5-5% of kernel time (**Derived**, upper range). The step's wall span exceeds
  kernel time by 17.7%, so launch gaps add to it. The memset's owner: **Not established**.
- Feeds: kernel line (task #22); article.

### F23. AITER's emsort fused-MoE kernel gives wrong output on gfx942 for Qwen4's shape
- Forced through `aiter.fused_moe` (one-row `AITER_CONFIG_FMOE`) on E256/k8/H2048/I512, FP8 fnuz
  block, BF16 activations, M = 1-64: `fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3`
  has relative L2 error 7.7-22.4 against an fp32 reference, with no NaN and no fault; the control
  `..._1tg_32x128` and the sibling `..._16x128_flat_pf3` are at 0.043-0.045 (the FP8 floor). Each
  case's log confirms the forced kernel ran. **Observed** (synthetic inputs, AITER 0.1.29.post1;
  `data/raw/fmoe-tune/emsort-repro.jsonl`).
- Consistent with aiter#8779 (wrong emsort output on gfx942, open). The tuner faults (F6) did not
  reproduce with real inputs, consistent with aiter#8408's harness bug.
- Feeds: upstream (supporting data for aiter#8779; posting is the owner's decision); article (a tuned
  table must exclude this kernel on gfx942).

### F22. Mechanism for F15: hipBLASLt picks a different BF16 kernel per M; AITER's MoE is not repeatable
- `F.linear` on Qwen4 shapes, first 512 rows of an M-row product against the M=512 product, bitwise:
  `out_proj` (2048×4096) differs in 252 / 269 of 512 rows at M=1024 / 4096 (max abs 0.0156) and
  matches at M=2048; HC `input_mix_weight_down` (256×8192) matches at 512/1024 and differs in 34 rows
  at 2048/4096; HC up matches to 4096 and differs at 8192. The profiler shows the hipBLASLt kernel
  changing with M (`out_proj`: MT64x64x128 at 512, MT128x64x128 at 1024, MT128x112x128 at 2048,
  MT192x160x64 at 4096). **Measured** (`data/raw/kl/gemm-m-dependence.txt`); that a different
  K-accumulation order is the cause is **Inferred** (kernel internals not read). Why sequence 0 of an
  8-sequence call still matches its alone result is not explained.
- With `VLLM_ROCM_USE_AITER=1`, the same 8-sequence call repeated in one engine gives different values,
  and every sequence including 0 differs from alone (per-sequence KL 0.0035-0.0106); the default
  Triton MoE path repeats exactly. **Observed**, one session (`data/raw/kl/aiter1-batch-diag.txt`).
- Consequence: KL or accuracy claims with AITER on need repeats; batch invariance on ROCm needs a
  fixed-algorithm GEMM path or hipBLASLt solution pinning.
- Feeds: upstream (a batch-invariance note or issue for ROCm; AITER MoE determinism); article.

### F21. Triton's ROCm backend aborts compiling one fused-MoE config, and that kills vLLM's MoE tuner
- Tuning `fused_moe_kernel` for E=256,N=512 FP8 block on gfx942, every job from batch 16 up aborted
  (rc 134) with `Bad machine code: Virtual register defs don't dominate all uses` / `LLVM ERROR`
  (Triton 3.8.0 in the image). The crash is attributed to config `BLOCK_M128 BLOCK_N256 BLOCK_K32
  GROUP_M1 num_warps=1` by reconstructing the search order (**Derived**); the abort itself is
  **Observed**. `benchmark_moe.py` catches only `OutOfResources` and `RuntimeError`, so one compiler
  abort ends the whole job; small batches never reach that config because their pruned space excludes
  it. Workaround here: a per-config journal with restart-and-skip; crashed configs are listed.
- Update: the abort reproduces standalone, one config compiled per process with a fresh Triton cache,
  same LLVM error. BM128 BN256 G1 num_warps=1: crashes at BK32 waves_per_eu 0 (M 16 and 4096), BK32
  wv1, BK64 wv0, and the abort can also exit as rc 139; passes at BK32 wv2/wv4, BK128 wv0, and with BK32
  wv0 fixed at num_warps 2/4/8, BN128, BM64 or BM256. **Observed**. This narrows the attribution above to a
  family (num_warps=1, large tile, low waves_per_eu) rather than one config.
- M-dependence: the same 3 configs compile and run at M=8 (2.5-3.7 ms per call) and abort at M=16, back to
  back on one GPU. **Observed** (`data/raw/fmoe-tune/llvm-abort-repro.jsonl`, session `m8-pair`). M=8 is
  where vLLM switches to `naive_block_assignment` (M × top_k × 4 ≤ E), and the M=8 TTIR has one load and
  four pointer operands fewer. That the abort needs the sorted-token variant is **Inferred** (the flag
  was not toggled alone at a fixed M).
- Tuning-tool fix: ROCm pruning of the num_warps=1, BM×BN ≥ 128×256 family (11 distinct aborting configs, all
  inside it; every tuned best kept) opened as draft [vllm#72424](https://github.com/vllm-project/vllm/pull/72424),
  open at the time of writing. Existing Triton issue: triton#12136.
- Feeds: upstream (vllm#72424; triton#12136); article.

### F20. Tuned AITER decode rows for Qwen4 on gfx942 are slower than the default (follows F6)
- AITER on, default vs tuned rows (tokens 1-512, all 1-stage ASM), one GPU, ABAB × 3, all rounds
  clean: output tok/s c=1 −3.3% (TPOT 4.64 → 4.81 ms), c=8 +1.2%, c=32 −3.3%, c=128 −0.2%; repeats
  within about 1%. GSM8K 1,319 strict 0.8757 vs 0.8795. The server log confirms each arm's table.
  **Measured** (`data/raw/fmoe-tune/serve-aiter-e256k8.jsonl`).
- Why: at every token tier the tuner logged `stage1 and stage2 should be valid together` and rejected
  every 2-stage CK candidate on its own accuracy check, so it never compared against the 2-stage path
  the runtime default uses for decode, which serves GSM8K normally. **Observed** (tuner log); that the
  rejection is a harness problem rather than real inaccuracy is **Inferred**.
- No AITER PR from these rows. Feeds: article (a tuner that cannot see the default path); possibly an
  AITER issue on the 2-stage accuracy check for gfx942.

### F19. A c=1 decode step is 1,394 kernel launches, and dense BF16 GEMMs are the largest share
- First-pass kernel trace (rocprofv3, official FP8, AITER off, c=1 decode): 1,394 launches per step,
  8.2 ms summed kernel time over a 7.6 ms step. By op: dense GEMM (wvSplitK and others, 485 launches)
  34%, MoE GEMM 15%, elementwise 15%, hyper-connection 14%, MoE router/quant/sum 12%, GDN 4%, QSA 3%.
  **Observed** (one trace; AITER-on and MTP traces pending; `kernel-profile.md` to follow).
- GDN and QSA, where most upstream gfx942 work is aimed, are 7% of this step together; the BF16 trunk
  GEMMs (F3) and the HC/elementwise chain are 63%. That this ranking holds at higher concurrency and
  with AITER on: **Not established**.
- Feeds: kernel line (BF16 trunk GEMM tuning, task #20; HC/elementwise fusion); article.

### F18. Turning AITER on makes MI300X decode about 23% faster at c=1, and it is off by default
- Official FP8, one GPU per cell, bus id checked in-container, median of 3: ISL 1024 c=1 decode 165
  → 203 tok/s (TPOT 5.8 → 4.6 ms), c=32 1,902 → 2,159 tok/s; ISL 8192 c=32 946 → 1,036 tok/s.
  **Measured** (`baseline.md` to follow). The two arms ran on different GPUs in parallel cells, so the
  ratio is not a matched-in-time pair; hf-scout's same-GPU pairs (F14) show the same direction
  (official 5.72 → 4.58-4.61 ms at c=1).
- `VLLM_ROCM_USE_AITER` is off by default and the image does not set it (F6).
- Feeds: article (one environment variable, about a fifth of decode time); upstream only as a docs or
  recipe note, since the default is a maintainer decision.

### F17. Component sensitivity on a BF16 reference: the noise floor is the model's, and experts are the costly component
- A transformers 5.26 BF16-dequantized reference (exact full-vocab KL, 22 arms, one corpus, one seed)
  against vLLM's FP8 serving gives KL 0.0159 / top-1 0.912, the same size as vLLM's own
  serving-setting shift (F15). Any 2^-9 relative perturbation of one trunk component (a BF16
  half-ulp) gives 0.014-0.016; 2^-12 and smaller vanish in BF16. So about 0.016 is this model's
  resolution limit for a single-component arm, not a vLLM artefact. **Measured**; mechanism
  **Inferred** (`data/raw/sensitivity/noise-*.jsonl`).
- Arms against that reference (control 0.014-0.016): routed experts INT4 g32 RTN 0.0336 and MXFP4
  (emulated) 0.0488 are clearly worse; GDN FP8 0.020, PLE INT4 0.0203 and the trunkA set
  0.0218-0.0222 sit 0.004-0.007 above control; QSA FP8 0.0167, shared expert 0.0173 and PLE FP8
  0.0171 cannot be told from control. Per-channel vs block FP8 differ by at most 0.0007 (not
  resolved). Fake-quant trunkA 0.0218 vs the real checkpoint in vLLM 0.0242. **Measured**; additivity
  not tested; INT4/MXFP4 are uncalibrated requantizations of FP8 values
  (`data/raw/sensitivity/`, `options.jsonl` in the `bit_alloc` format).
- Where the F15 divergence starts, in eager mode: the first differing module in 8- and 16-sequence
  calls is a hyper-connection input-mix projection (a small BF16 GEMM), at about 1e-8 relative,
  growing to about 1e-3 by layer 39. Not one MoE or attention kernel. `VLLM_BATCH_INVARIANT=1` refuses
  to start (`not supported for GDN_ATTN`). The graph-mode threshold itself is not located.
  **Observed** (`data/raw/kl/layer-divergence-eager.txt`).
- Feeds: OSS model (an expert-precision change must beat 0.034 KL to be worth its kernel; QSA and
  shared expert can drop to FP8 at no resolvable quality cost); article (a quantization claim on
  this model needs to clear about 0.016 KL first).

### F16. Two vLLM servers sharing one MI300X hung together under concurrent load
- Two `qwen4-gfx942` servers co-resident on one GPU (`gpu_memory_utilization` 0.45 each,
  `max_num_seqs` 32), both serving batched load (about 14-16 running requests each), stopped at the
  same second: GFX activity 100%, 0 tokens/s for more than 10 minutes, both engines silent; the GPU
  recovered when the containers were removed. Alternating traffic (one server loaded at a time) did
  not hang. **Observed**, n=1. Mechanism **Not established**.
- Rule adopted: timed pairs serve one arm at a time.
- Feeds: article (operational note); upstream issue only if it reproduces.

### F15. Batch composition changes Qwen4's logits on gfx942 by about the size of a quantization step
- With identical weights and kernels, changing batch or graph settings moves mean KL by about 0.015
  and top-1 agreement to 0.90-0.92 over 32,704 positions (`enforce_eager` 0.0168; `max_num_seqs` 8
  0.0148; 64 0.0163); the same settings run twice give exactly 0. In a 64-sequence call, sequences
  1-3 differ from the same prompt run alone while sequence 0 is identical. **Measured** (one seed,
  one GPU, 512-token sequences; `quality-instrument.md`, `data/raw/kl/`). Cause: **Not established**.
- Consequence: every KL comparison in this thread runs both arms at `max_num_seqs=1` with identical
  settings; arm differences under ~0.015 at other settings are not resolved.
- The dependence is deterministic per step composition: a sequence equals its alone result in calls of
  2 or 4 sequences, and differs in every row in calls of 8 or 16; repeating a call, or the same prompt
  twice within a call, gives identical values. **Observed** (`data/raw/kl/batch-threshold-diag.txt`).
  Candidate mechanisms under test: chunked-prefill boundaries, M-dependent MoE kernel configs.
- First use: trunkA (F13) against official at `max_num_seqs=1` gives mean KL 0.0242, p99 0.312, top-1
  0.896 (code 0.0074, tool_json 0.0112, prose 0.0190, wikitext 0.0595); official against itself, three
  repeats, exactly 0. **Measured** (`data/raw/kl/trunkA-vs-official.jsonl`). That is about 1.6x the
  batch-composition shift, so trunkA is not shown to be worse than a numerically perturbed official.
- Feeds: article (the noise floor a quantization claim must clear); possibly upstream (batch
  invariance on ROCm), once the cause is isolated.

### F14. The all-FP8 trunk decodes slower than the official checkpoint on MI300X (follows F13)
- Official FP8 vs trunkA, input 1024, output 256, MTP off, one GPU, arms alternated A O O A A O,
  3 reps, rep spread under 0.2%: AITER off, TPOT c=1 6.90 vs 5.72 ms (A slower by 20.5%), c=8 9.58 vs
  8.72 ms (about 10% slower). AITER on (first attempt): c=1 5.07 vs 4.61 ms, c=8 8.25 vs 8.24 ms.
  **Measured**, with one design caveat: both servers were resident on the GPU during timing; a
  one-server-per-rep rerun is pending.
- 25% fewer weight bytes per token did not become time: at M = 1-8 the block-FP8 GEMMs with dynamic
  per-token-group activation quantization cost more than the BF16 GEMMs they replace (**Inferred**,
  GEMM microbenchmark pending).
- Fails the predeclared speed gate (≥5% faster). Not a release in this form.
- Quality, same harness and GPU, one arm served at a time: GSM8K 5-shot on all 1,319, A 0.8415 vs
  official 0.8620 (−2.05 pp; 81 only-A vs 108 only-official, exact McNemar p = 0.058), which fails the
  predeclared −1.5 pp margin; tool calls (n=200) 0.865 vs 0.890, within the −3 pp margin, 0 malformed
  in both. AITER-on speed final: c=1 TPOT 5.08 vs 4.58 ms, c=8 1.012x. **Measured**
  (`data/raw/fp8-trunk/`). Which projection carries the loss: **Not established**.
- Feeds: article (bytes are not time on gfx942: a clean negative); upstream (skinny-M FP8 GEMM tuning
  for these shapes); OSS model only if a different FP8 scheme wins the microbenchmark.

### F13. An all-FP8 trunk loads and generates on gfx942; FP8 `lm_head` needs a runtime change (follows F3)
- Variant A quantizes 260 trunk tensors (GDN `in_proj_qkv/z`, `out_proj`; QSA `q/k/v/o`,
  `index_qk_proj`; shared expert `gate/up/down`) to the experts' own block-FP8 convention
  (`float8_e4m3fn`, `scale_inv = block amax / 448`, round-to-nearest, no calibration); `in_proj_a/b`,
  router, HC, PLE, embeddings and MTP are untouched. vLLM instantiates all 170 trunk linears as
  `TritonFp8BlockScaledMMKernel` / `Fp8LinearMethod` (official: BF16), and greedy completions are
  coherent. **Observed** (`fp8-trunk.md`, `data/raw/fp8-trunk/`).
- Per-token weight bytes at batch 1, MTP off: 5.64 GB → 4.22 GB (−25.1%); stored size 60.16 → 58.75
  GB. **Derived**. That decode time falls with it: **Not established** (matched-speed run pending).
- Variant B (+ FP8 `lm_head`, −34.2% bytes) fails to load: this vLLM's `Fp8Config` does not handle
  `ParallelLMHead` (`no module or parameter named 'lm_head.weight_scale_inv'`), and an online
  per-channel FP8 setting for `lm_head` is silently ignored. **Observed**.
- Feeds: OSS model (candidate MI300X release, gated on KL, speed and tasks in task #13); upstream
  (FP8 `lm_head` support, and the silent ignore); article.

### F12. AITER's uncalled gfx942 sparse-prefill kernel is faster than vLLM's Triton path (follows F5)
- On Qwen4 prefill shapes, AITER's FlyDSL `qsa_sparse_prefill` against vLLM's Triton
  `qsa_sparse_paged_attention`: 2048-row chunks 2.78x at 8K, 1.58x at 32K, 1.28x at 128K; full
  prompts 3.92x / 1.25x / 1.05x. Output within 1 bf16 ulp of Triton, both within 2.3e-3 of an fp32
  reference. **Measured** (matched in time, eager, synthetic selection; one MI300X;
  `data/raw/qsa/prefill-gfx942.jsonl`).
- Blocker: AITER wants contiguous BF16 K/V `[tokens, kv_heads, 256]`; vLLM's cache interleaves K|V
  per token, so a gather is needed each step. The gather costs 43-383 µs per layer and cuts the 128K
  chunk gain to 1.03x; the 8K chunk keeps 2.70x. **Measured**. A zero-copy path needs strided K/V
  or the paged-pool API of aiter#7556 on gfx942 (**Inferred**). End-to-end TTFT: **Not established**.
- End to end, prototype (opt-in flag, gfx942, contexts ≤ 32K routed to AITER with a K/V gather) on
  vs off, one GPU, order off/on/on/off, 8 warm requests from 2 server starts per arm: TTFT 0.252 →
  0.220 s at 8K (1.145x), 0.993 → 0.904 s at 32K (1.099x); GSM8K-50 49/50 in both arms, same item
  wrong. **Measured** (`data/raw/qsa/e2e-prefill-proto/`). Not yet run: mixed prefill+decode batches,
  32K-128K, prefix-cache hits.
- Feeds: upstream (vLLM wiring for short and mid contexts; AITER stride support), article.

### F11. Routing gfx942's FP8 indexer to AITER is correct but slower at decode sizes (follows F4)
- With the one-line gate fix (accept `current_platform.fp8_dtype()`), AITER's scorer selects exactly
  the same token sets as vLLM's Triton scorer and an fp64 top-k: 246/246 rows over 18 cases (ctx
  8K/32K/128K × batch 1/8/32, synthetic); logits max |diff| 3.8e-6. **Observed** (synthetic data).
- Speed: whole selection 0.70-0.85x of Triton at batch 1-8, parity at 32×32K, 1.21x only at 32×128K;
  scorer kernel alone about 8-10 µs on AITER against 3-6 µs on Triton at small shapes.
  **Measured** (matched in time, arms rotated in one process). Both arms used AITER's top-k in place
  of vLLM's C++ top-k (gfx950-only in the stock image); a rerun with the native top-k on the overlay
  is pending. Update: the rerun with vLLM's native top-k on the overlay image gives 0.70-0.89x at
  batch 1-8, 1.03x at 32×32K, 1.21x at 32×128K, token sets still identical on 246/246 rows
  (**Measured**, `data/raw/qsa/scorer-gfx942-native-topk.jsonl`). End to end, 32K prompt, batch 1,
  one GPU, order base/patched/patched/base: TPOT 5.862 ms base vs 5.960 ms patched (+1.7% slower);
  GSM8K-50 49/50 in both arms with the same item wrong (**Measured** / **Observed**,
  `data/raw/qsa/e2e-extoverlay/`).
- So the gate "omission" of F4 is, on these numbers, the faster default for decode; a fix is worth
  proposing only with a shape threshold (**Inferred**).
- Feeds: article (a fallback that turned out faster); upstream only with a threshold.

### F10. The gfx942 overlay covers every native op this model can reach
- Of 294 native op names the image's python references, the overlay built from upstream `5aea30579`
  for gfx942 lacks only `fused_kda_chunk`/`fused_kda_prologue` (Kimi, not reachable here). Other
  names absent from both are CPU/XPU/NVIDIA-only or CUDA-guarded. **Observed** (op-registry diff,
  [`runtime/BUILD.md`](runtime/BUILD.md)).
- The stock image's `_C` lacks the six `octave_*` ops (Octave KV quantization) that its own QSA
  python calls; the overlay has them. Octave KV is the one KV option the dispatch map lists as
  CDNA3-only. Whether it runs correctly on gfx942 is **Not established**.
- Feeds: article (a day-0 image's binary and its python disagree); later, a KV-quant arm on MI300X.

### F9. Correction to F8: the benchmark_moe FP8 dtype fix is already an open PR
- [vllm#72285](https://github.com/vllm-project/vllm/pull/72285) (phambinhfin, opened
  2026-12-06, draft at the time of writing) makes the same one-line change F8 describes, validated by
  its author on gfx942 with other MoE models. F8's "No open PR fixes it" was wrong: the search
  missed it. **Observed** (PR page, checked 2026-12-07). F8's description of the bug stands.
- Consequence: the planned vLLM PR carries only the MI300X config of F7 and cites #72285 as the
  local prerequisite for tuning.

### F8. vLLM's MoE tuning script cannot tune block-FP8 on gfx942
- `benchmarks/kernels/benchmark_moe.py` hardcodes `quant_dtype = torch.float8_e4m3fn` in `run()`
  (vLLM main `978ffa43ba` and the image's copy). `use_fp8_w8a8` compares against
  `current_platform.fp8_dtype()`, which is `float8_e4m3fnuz` on gfx942, so the flag is False and every
  config fails at `assert A_scale is None`. A one-line change to the script's own `FP8_DTYPE` lets
  batch-1 tuning complete. **Observed** (reproduced on one MI300X; details to `fmoe-tune.md`).
- No open PR fixes it. How the existing gfx942 FP8 block configs on main were tuned is
  **Not established** (they may predate the hardcode).
- The image's copy also lacks the `Qwen4MoeForConditionalGeneration` config entry that vllm#72143
  added on main, and the image ships no `ray`. **Observed**.
- Feeds: upstream (one-line fix alongside the MI300X config of F7); article (the tuning tool itself
  did not run on the target arch).

### F7. vLLM's default MoE path on MI300X runs an untuned Triton config for this shape
- With `VLLM_ROCM_USE_AITER` unset, the startup log selects `TritonExperts` (FP8 fnuz) and
  warns that `E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json`
  is missing; Triton falls back to its default config. **Observed** (startup log).
- No MI300X file for N=512 or N=128 exists on vLLM main, and none is in flight; the N=256 MI300X
  file was tuned for DeepSeek-V3 (hidden 7168) and is the one Qwen4 at TP2 would pick, because the
  filename carries no hidden size. **Observed** ([`upstream-survey.md`](upstream-survey.md)).
- The same shape is shared by Qwen3.5/3.6-35B-A3B. Gain on MI300X: **Not established**, A/B pending
  in `fmoe-tune.md`.
- Feeds: upstream (vLLM config PR, precedent vllm#72143 for gfx1151); article (a missing JSON file
  as a default-path tax).

### F6. With AITER on, the MoE switches backend, and gfx942 has no tuned AITER rows for this shape
- `VLLM_ROCM_USE_AITER=1` selects `AiterFp8BlockExperts` (**Observed**, startup log). AITER main has
  no `gfx942,304` row for E256/top-8/I512 in any dtype; #9326 adds only the FP8 prefill tier.
  **Observed** ([`gap-feasibility.md`](gap-feasibility.md)).
- The AITER flag is off by default and the image does not set it, so "Qwen4 on MI300X" means two
  different MoE stacks depending on one environment variable. **Observed** ([`dispatch-map.md`](dispatch-map.md)).
- One ASM candidate (`fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3`) faults the
  tuner on gfx942; it maps to known upstream issues (aiter#8408 harness, #8779/#7750 wrong output on
  gfx942, #8894). **Observed**. Emsort rows are excluded from any tuned table here.
- Feeds: upstream (AITER tuned rows), article.

### F5. AITER ships a gfx942-only QSA sparse-prefill kernel that nothing calls
- `aiter/ops/flydsl/qsa_sparse_prefill.py` in AITER 0.1.29.post1 is gfx942-only and its documented
  limits cover Qwen4's shapes; neither the image nor vLLM main dispatches to it. **Observed** (source
  read, [`dispatch-map.md`](dispatch-map.md)). Speedup: **Not established** (microbenchmark in
  `qsa-gfx942.md`).
- Feeds: upstream (vLLM dispatch PR), article.

### F4. vLLM's FP8 indexer check rejects gfx942's FP8 type and falls back to Triton
- `amd/ops/qsa.py` accepts only `float8_e4m3fn` for the AITER indexer path; gfx942 uses
  `float8_e4m3fnuz`, so the indexer runs vLLM's Triton scorer instead. **Observed** (source read).
  That this is an omission rather than a deliberate guard is **Inferred**; correctness and latency of
  the AITER path on gfx942 are pending in `qsa-gfx942.md`.
- Feeds: upstream (small vLLM fix), article.

### F3. The official FP8 checkpoint quantizes only the routed experts and the n-gram table
- `quantization_config.modules_to_not_convert` lists every GDN and attention projection, the shared
  expert, HC, router and `lm_head`: the whole per-token trunk stays BF16. **Observed** (checkpoint
  config). At batch 1 the BF16 trunk is about 82% of per-token weight bytes. **Derived**
  ([`hf-model-survey.md`](hf-model-survey.md)); that decode time follows those bytes on MI300X is
  **Not established**.
- On gfx942 the small-batch BF16 GEMM fast path (`wvSplitK`) covers only up to 5 rows; MTP verify
  batches of 6-128 rows go to hipBLASLt defaults, where gfx950 has a second kernel and Qwen4-tuned
  GEMMs. **Observed** (source read, [`dispatch-map.md`](dispatch-map.md)).
- Feeds: OSS model (an all-FP8-trunk build for MI300X, `fp8-trunk.md`, KL and speed pending);
  article.

### F2. Nobody has published a Qwen4 build targeted at MI300X
- Of 500 Hub results for "Qwen4-35B", none mentions gfx942, MI300X or MI325X. AMD's
  `amd/…-Quark-MXFP4` targets MI350/MI355 (MXFP4 W4A4 has no gfx942 kernel). The vLLM Qwen4 recipe
  lists only MI350X/MI355X. **Observed** ([`hf-model-survey.md`](hf-model-survey.md),
  [`upstream-survey.md`](upstream-survey.md)).
- Feeds: OSS model (first MI300X-targeted build, if it beats the official FP8 on speed at matched
  quality); article.

### F1. The `qwen4` ROCm image cannot run on MI300X as shipped
- Its vLLM native extensions (`_C`, `_C_stable_libtorch`, `_moe_C_stable_libtorch`, `_rocm_C`) carry
  gfx950 code objects only; `clang-offload-bundler --list` shows no gfx942 bundle, and the first
  native op on MI300X fails with `hipErrorInvalidImage`. Torch, Triton and AITER JIT kernels run.
  The image's provenance file states `gpu_arch: gfx950`. **Observed**.
- Workaround: the native extensions rebuilt from upstream vLLM `5aea30579` csrc (the image's base
  commit) for `gfx942;gfx950`, overlaid in [`runtime/Dockerfile.gfx942`](runtime/Dockerfile.gfx942).
  This is a deviation: the image's own vLLM fork is not public, so its csrc is not the one built.
  Every gfx942 run in this thread uses that overlay and says so.
- Feeds: article (day-0 images are arch-specific even when every GPU is visible); upstream
  (possibly an issue on the image's arch list, owner's decision).

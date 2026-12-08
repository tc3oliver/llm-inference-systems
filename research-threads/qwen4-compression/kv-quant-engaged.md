# Can KV quantization be made to engage on Qwen4's QSA layers, and does it hold at long context?

**Status (2026-12-07): POC and the reduced 64K and 131K stage ran 2026-12-07: the patch engages and costs no measurable TTFT or 65K decode; greedy output departs within 15 tokens; served-request memory saving not resolved. Nothing running; any upstream note stays a draft.**

Written 2026-12-07, before any run of this experiment. Follows `kv-state-quant.md`, whose five arms were all inert.

## Why the earlier arms did nothing (source read, oMLX at upstream `546aa681`, read-only)

`Scheduler._turboquant_eligible` returns true only if every layer's cache passes an inner `_ok(c)`. `_ok` starts with
`if getattr(c, "preserve_auxiliary_kv_state", False): return False`, and `QSAKVCache` (the Qwen4 full-attention cache)
sets that attribute to true so that a packed cache cannot drop the indexer's raw keys. One refused layer refuses the
whole model, for every scheme, so `_apply_turboquant_kv_convert` is never reached: that is the "enabled" log line with
no "converted N cache layers" line and `turboquant_kv_bits=None` in the cache signature seen in the earlier run. The
check does not look at the scheme. Source reading plus the earlier log; Inferred, not isolated by a control. The model
already has the right class for the uniform schemes: `QSAKVCache.to_quantized` returns `QSAQuantizedKVCache`, which packs
K/V and keeps the indexer state in float. Nothing in the scheduler called it. TurboQuant (non-uniform) has no such class
and cannot carry the indexer keys, so it stays out of scope here.

## Patch under test

The smallest change is three parts: exempt the QSA classes from `_ok` when the scheme is affine4 or affine8, convert a
`QSAKVCache` through its own `to_quantized` in the two convert routines (skip-last honoured), and teach the byte
estimator and the SSD layer-type table about `QSAQuantizedKVCache`. Upstream PR jundot/omlx #6015 is exactly that
(one commit, base `546aa681`); I did not write a second version. The research worktree is that commit with the
production routed-decode patch (#5998) cherry-picked on top, i.e. the production build plus #6015, on branch
`research/qsa-kv-affine`. It is unmodified by me, stays in the research worktree, and is not offered upstream by this
thread. The PR's own `test_affine4_integration.py` and `test_qwen4_qsa_decode_gather.py` pass there (161 passed, 8
skipped); a unit test is not a measurement and does not enter the ladder.

## Stored bytes per layer, from the runtime's own classes (Measured, class level)

`tools/optkit/kv_bytes_probe.py` builds one `QSAKVCache` of the real shape (2 KV heads, head dim 256, bf16; indexer
keys dim 128) with random values, calls `to_quantized(group_size=64, bits)`, and sums `nbytes` as the runtime counts
it (K/V plus indexer). CPU only. It measures what the classes store, not a served request, and says nothing about whether
the scheduler converts the layers (the POC checks that).

| Tokens | float, one layer | affine4, one layer | affine8, one layer | 10 layers float | 10 layers affine4 | 10 layers affine8 |
|---|---|---|---|---|---|---|
| 32,768 | 75.6 MB | 27.4 MB (36.2%) | 44.2 MB (58.4%) | 756 MB | 274 MB | 442 MB |

Skip-last (default) leaves one of the ten layers in float. From the same numbers (Derived): float 756 MB; affine4 with
skip-last 9 x 27.4 + 75.6 = 322 MB (saves 434 MB, 57%); affine4 all ten 274 MB (saves 482 MB, 64%); affine8 with
skip-last 9 x 44.2 + 75.6 = 473 MB (saves 283 MB, 37%). The indexer keys (8.5 MB per layer at 32K) are not quantized
and are 31% of what remains at affine4. Scaling is linear in tokens: 64K doubles, 128K quadruples (about 1.7 GB saved).

## What this changes for production

Weights are 33 GB. The KV saving at 32K is about 0.43 GB (1.3% of weights), at 64K about 0.87 GB, at 128K about 1.7 GB.
A single-request production at 32K gains little memory. The gains that could matter are at 128K contexts, with several
resident conversations, and in the SSD prefix cache, which stores the same blocks: if the quantized blocks are stored
quantized, the cache holds about 1.8 times more tokens per byte. That last point is Inferred from the PR's type
registry change, not measured here. Against that stands a cost to measure: dequantizing ten layers of K/V every decode
step.

## POC (one GPU job, research port, kill early)

Arms off and affine4 (skip-last default), same checkpoint (oQ4h-hc8, MTP off, SpecPrefill off, thinking off) and the
research build above. Order off, affine4, affine4, off (two rounds of `tools/optkit/kv_arms.py` with the arm order
rotated), so the pair is matched in time. One cold 32K prompt per cell, 128 output tokens, greedy; then the
`tools_long` task at 32K, 25 items per arm, after timing.

Engagement is checked first and decides everything else:
1. the server log shows a "converted N/40 cache layers" line for the affine4 arm (expected 9 of the 10 QSA layers with
   skip-last), and the cache signature reads `turboquant_kv_bits=4.0`;
2. the off arm shows neither.
If affine4 shows no conversion, the POC stops there: the patch did not engage and nothing else is read.

Measured per arm: output SHA-256 and first divergence index at 32K (outputs themselves are not kept), TTFT, decode
tok/s, ps RSS (a lower bound that cannot resolve a 0.4 GB cache, not used as the memory result), and the
`tools_long` score. The KV-bytes result is the probe table above plus the engagement check; a served-request memory
reading is reported only if the server exposes one.

**Kill criteria, declared now:** engagement absent; or `tools_long` 32K score of affine4 more than 5 points below off
(25 items per arm, point estimate); or KV bytes saved under 30% (the probe says 57% to 64%, so this fires only if the
scheduler converts fewer layers than expected). Any of them ends the thread and is reported at once. 25 items cannot
resolve 5 points (a Wilson interval at 25 items is roughly 20 points wide), so passing means "not clearly worse", not
"lossless"; a greedy output that diverges within 128 tokens is reported as such, not read as a quality loss by itself.

## If the POC passes

Needle and `tools_long` at 32K, 64K and 128K for off and affine4 (affine8 too if affine4 is rejected on quality),
TTFT, decode and peak memory per length, three rounds with the arm order rotated, cold cache before every timed
request. Reading rule as `kv-state-quant.md`: under 3% speed difference is no effect; memory is read against the
Derived saving. 128K needs a context window of at least 131,072 tokens on the server; if the build caps lower, 128K is
reported "not run".

## Not established

That the scheduler converts the layers (the POC's first check); that affine4 K/V is harmless for retrieval or tool use
at any length; anything about decode speed; that the SSD cache stores the quantized blocks; that any of this matters at
production's single-request 32K, where the Derived saving is 1.3% of weights.

## POC outcome (2026-12-07)

Build: the production build plus upstream PR #6015 (someone else's PR; this is data for it, and any comment on it waits
for the owner). oQ4h-hc8, MTP and SpecPrefill off, thinking off, off and affine4 (skip-last), order off, affine4,
affine4, off (`data/raw/kv-quant-engaged/raw.jsonl`, 4 rows, matched in time), one cold 33,460-token prompt per cell,
128 output tokens, greedy; then `tools_long` per arm (`evals-off.jsonl`, `evals-affine4.jsonl`), run one arm after the
other, so the quality pair is not matched in time.

| | off | affine4 |
|---|---|---|
| TTFT, two cells | 20.11, 20.09 s | 20.10, 20.09 s |
| decode tok/s, two cells | 98.0, 98.7 | 98.6, 98.5 |
| ps RSS GB (not a memory result) | 32.4 (first cell 2.2, a mid-load sample) | 32.2, 32.2 |
| output SHA-256 prefix | 7a1a40c8, 7a1a40c8 | c8a46e2c, c8a46e2c |
| `tools_long` | 97 of 100 | 97 of 100 |

**Engagement: yes (Observed).** The affine4 arm logged "affine4: converted 9/40 cache layers to 4.0-bit, skipped last
KVCache layer" on every request, nine of the ten QSA layers as predicted; the off arm logged no conversion. The patch
does what the source reading said, and it is the first run in this thread where a KV setting changed the served model.

**Speed: no difference (Measured, matched in time).** TTFT is equal to 0.02 s and decode differs by 0.2%, under the 3%
bar. Dequantizing nine layers each step costs nothing visible at 33K.

**Output: different, deterministic (Observed).** The off arm reproduces the hash of the earlier 33K run (`7a1a40c8`);
affine4 gives another hash, identical in both of its cells. The 128 greedy tokens diverge from off somewhere; the
divergence index was not recorded (hashes only), and per the rule this alone is not read as a quality loss.

**Quality: no drop on this slice (Measured, not matched in time).** `tools_long` is 25 cases of 4 turns, 100 scored
turns per arm, prompts of 56,887 to 57,493 tokens by the server's count (the eval's size estimate undercounts, so
this is about 57K, not 32K). Both arms score 0.97 (Wilson 0.915 to 0.990 over 100 turns, which treats turns of one case
as independent; they are not, so the true interval is wider). Both miss cases 5 and 10 on turn 0; off also misses case
17, affine4 case 23. Kill rule "more than 5 points below off": not met, drop 0.0 points. This cannot resolve a
difference of a few points; it says "not clearly worse".

**KV bytes saved: Derived 57%, not measured on a request.** With nine layers converted the probe table gives 434 MB
saved at 32K (322 of 756 MB kept) and about 0.87 GB at 64K, matching the converted-layer count. ps RSS (32.2 against
32.2 and 32.4 GB) cannot resolve 0.4 GB and is not used; no served-request memory reading was taken. Kill rule "under
30% saved": not met on the Derived figure.

**Verdict.** None of the three kill criteria fired, so the POC passes and the 32K, 64K, 128K stage is justified. What
is established: the patch engages, costs no measurable speed at 33K, and does not lower a 100-turn tool-use score at
57K. Not established: lossless output (the greedy text differs), retrieval at any length, memory measured on a served
request, and anything at 64K or 128K. For production the Derived saving at 32K stays about 1.3% of weights (see above).

## Stage 2, reduced (predeclared 2026-12-07, before any run of it)

The POC passed. This stage was cut to at most 45 minutes of GPU because production memory is not binding: 64K and
128K only, `tools_long` skipped, one build and checkpoint as the POC (the production build plus #6015, oQ4h-hc8, MTP and SpecPrefill
off, thinking off), arms off and affine4 (skip-last).

Prompt sizes: timing prompts use the code generator at targets 64,000 and 128,000 (about 65.4K and 130.7K tokens by the
server's count, ratio 1.021 as at 32K). Needle prompts use the eval's own filler, which the model's tokenizer counts at
1.73 tokens for each token the eval assumes, so targets 37,800 and 75,500 give about 65K and 131K tokens; the real count
is read from the server's usage and recorded.

Design: per length, two rounds with the arm order rotated (off, affine4, affine4, off), cold cache before every timed
request, 128 output tokens, greedy, one warm-up of the same prompt per cell (not counted). Each length is its own
`harness.run`, so a failure at 128K keeps the 64K rows. Then the needle task per arm: 4 samples per length (depths
0.125, 0.375, 0.625, 0.875), arms run one after the other, not matched in time.

Added measures:
- **Served-request memory.** The server exposes no MLX active or peak memory, so a sampler records system-wide wired
  plus compressor memory (`harness.server.wired_plus_compressor_gb`) once per second for the whole timing phase
  (`mem-samples.jsonl`). A cell's reading is its peak over the request window minus the median of the 15 s before it.
  System-wide, so other processes add noise; per-process RSS is not used. A difference between arms is read only if it
  exceeds three times the spread between the two cells of one arm; otherwise it is reported "not resolved". Derived
  expectation: float KV 3.0 GB against 1.3 GB at 131K (1.7 GB saved), 1.5 against 0.65 GB at 65K (0.87 GB saved).
- **Where outputs diverge.** Every cell records its completion text to a sidecar outside the repository. The grader
  tokenizes the off and affine4 outputs with the served model's tokenizer and records the first differing token index
  (and the shared prefix length), per length. Only indices and counts enter the repository, never the text.

Reading rules (same as above): speed under 3% is no effect; retrieval at 4 per length can only expose a collapse and
not measure accuracy, so a gap of two or more of four at a length is reported as "worth a larger run", and nothing
smaller is read. Stop and report at once if affine4 retrieves 0 of 4 at a length where off retrieves 3 or more, or if a
cell fails to complete.

Not established, as before: lossless output, accuracy of retrieval, and anything about a longer needle set or multiple
resident conversations.

## Stage 2 outcome (2026-12-07)

Run as predeclared (`data/raw/kv-quant-engaged/stage2/`; graded by `scripts/grade_kv_quant.py`). The log shows "affine4:
converted 9/40 cache layers" for the affine4 arm. Cells are named 62k and 125k from their targets (64,000 and 128,000);
the server counted 65,328 and 130,966 prompt tokens. Per cell, two rounds in the order off, affine4, affine4, off.

| | 65K off | 65K affine4 | 131K off | 131K affine4 |
|---|---|---|---|---|
| TTFT, two cells (s) | 40.05, 40.03 | 39.88, 39.90 | 82.51, 82.48 | 82.29, 82.26 |
| decode tok/s, two cells | 93.5, 94.1 | 94.2, 94.0 | 74.4, 73.6 | 74.3, 82.7 |
| first token differing from off | | 7 | | 1 |
| needle, 4 per length (prompt tokens) | 4 of 4 (65.2K to 65.4K) | 4 of 4 | 4 of 4 (130.2K to 130.6K) | 4 of 4 |

**Speed (Measured, matched in time).** TTFT is 0.4% and 0.3% lower with affine4, under the 3% bar. Decode at 65K is
equal. At 131K one affine4 cell decoded at 82.7 tok/s against 74.3 for its twin and 73.6 to 74.4 for off; the end-to-end
times of the two affine4 cells are equal (84.0 and 83.8 s), the cause of the outlier is not known, and the 131K decode
comparison is not resolved.

**Divergence (Observed).** Each arm's two repeats produce identical text (deterministic), and the two arms differ. The
first differing token is index 14 at 33K (the earlier POC), 7 at 65K and 1 at 131K, one prompt per length. The outputs
differ from the start of the answer at every length, and the index falls as the context grows. That is three single
prompts, so no trend is claimed; per the rule it is not read as a quality loss by itself.

**Needle: no collapse (Measured, arms one after the other).** 8 of 8 for off and 8 of 8 for affine4, 4 per length. With
4 per length this can only expose a collapse; no gap of two or more appeared, and the stop condition (affine4 0 of 4
where off retrieves 3 or more) did not fire.

**Memory: not resolved.** The sampler recorded system-wide wired plus compressor memory (1,113 samples). Per cell, peak
minus the median of the 15 s before the request:

| cell | pre-request GB | peak GB | delta GB |
|---|---|---|---|
| off 65K | 45.98, 47.75 | 45.00, 47.37 | -0.98, -0.38 |
| affine4 65K | 45.68, 45.17 | 45.56, 45.17 | -0.12, 0.00 |
| off 131K | 50.52, 53.55 | 54.46, 55.30 | 3.95, 1.75 |
| affine4 131K | 48.32, 48.91 | 49.41, 51.24 | 1.09, 2.33 |

The 65K deltas are zero or negative: the same-size warm-up request just before each cell leaves its buffers pooled, so
the timed request allocates nothing new. At 131K the within-arm spread is 2.2 GB (off) and 1.2 GB (affine4) against a
between-arm difference of means of 1.1 GB, under the three-times rule, so no memory difference is read. The Derived
saving of 0.87 GB and 1.7 GB is neither confirmed nor refuted. The raw peaks at 131K read 4.6 GB lower for affine4
(49.4 and 51.2 against 54.5 and 55.3), but the pre-request levels also differ by 3.5 GB between the off cells and the
level is system-wide, so this is not read as the cache saving.

**Verdict.** The patch engages and costs no measurable TTFT at 65K or 131K, retrieval does not collapse at either, and
decode at 65K is unchanged. What it saves in memory on a served request was not resolved, and the greedy output departs
from off within the first 15 tokens at every length tested. Nothing here shows a quality loss and nothing shows
lossless. Not established: accuracy of retrieval (4 per length), `tools_long` at these lengths, decode speed at 131K, and
the served-request memory. For the owner: any note for upstream PR #6015 stays a draft until approved; this thread has
posted nothing there.

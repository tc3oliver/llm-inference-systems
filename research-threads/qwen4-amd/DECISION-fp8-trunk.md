# Decision: FP8 trunk (trunk A) for Qwen4-35B-A3B on MI300X

**Drop, 2026-12-07.** The rules were predeclared in [`fp8-trunk.md`](fp8-trunk.md#predeclaration-2026-12-07-written-before-any-grading-run)
before any run, and trunk A meets one of their drop conditions. It is also slower than the official checkpoint, which
removes the only reason to accept a quality cost. Numbers and evidence labels are in
[`fp8-trunk.md`](fp8-trunk.md#grading-result-2026-12-07). Data is in [`data/raw/fp8-trunk/`](data/raw/fp8-trunk/)
and is described in [`data/README.md`](data/README.md#rawfp8-trunk).

## Against the rules

| gate | outcome |
|---|---|
| Q1 KL | fails past the drop line: excess mean KL 0.0242 on `all` against the 0.020 drop threshold; `wikitext` 0.0595; top-1 −10.4 pp |
| Q2 GSM8K | fails: −2.05 pp against a −1.5 pp margin (McNemar p = 0.058); not past the −3 pp drop line |
| Q3 tool calls | passes: −2.5 pp against a −3 pp margin; 0 malformed in both arms |
| S1 TPOT c=1 | fails: A/O 1.109 with AITER on, the setting where O is faster (1.205 with AITER off); a gain of ≥ 5% was required |
| S2 TPOT c=8 | passes: A/O 1.012 against ≤ 1.02, inside the rep spread |

Drop applies because Q1's excess is above 0.020. On its own, Q2 would have led to iterate rather than drop. The
speed result rules out iterate anyway: iterate assumed that quality could be bought back while a speed gain was kept,
and there is no speed gain.

## What this does and does not say

- **Measured.** On this image (`vllm/vllm-openai-rocm:qwen4-gfx942`, vLLM `0.35.0.dev0+g683f0b06219e`) and on one
  MI300X, putting the main trunk's linears in 128×128 block FP8 reduces weight bytes per token by 25.1% and makes
  decode 10–20% slower at c=1. Its distance from the official model is about 1.5 times the official model's own
  batch-composition noise.
- **Inferred, not isolated.** At M ≤ 8 on gfx942, the block-FP8 GEMMs with dynamic activation quantization cost
  more than the BF16 GEMMs they replace, so the trunk was not where decode time goes.
- **Not established.**
  - Whether a tuned skinny-M a8w8 block-scale GEMM would reverse the speed result.
  - Whether a partial trunk (for example, the shared expert only) would pass quality.
  - Anything about the FP8 `lm_head` (trunk B), which this runtime cannot load.

## What would reopen it

All three of the following would be needed. None is planned in this thread.

1. A gfx942 FP8 GEMM path for the trunk shapes at M ≤ 8 that is faster than BF16, measured in isolation first.
2. A per-component quality ablation showing a subset with excess KL ≤ 0.010.
3. A new predeclared grade of that subset, run the same way.

Without (1), no trunk FP8 variant can pass S1, whatever its quality.

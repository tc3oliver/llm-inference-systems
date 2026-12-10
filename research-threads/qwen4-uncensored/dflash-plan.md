# DFlash2 on the Qwen4-35B-A3B-Uncensored checkpoints: predeclaration

Written 2026-12-11, before the first request to any DFlash2 server. Question: does DFlash2 speculative decoding work correctly with
the quantized checkpoints of this thread, and is it faster than the model's own MTP head on an Apple M4 Max with 64 GB? The answer
decides whether the model card recommends DFlash and whether the quantization is tuned for it.

## What the code says (read, not measured)

Read at tag v0.8.6rc1 and at upstream main sha `a0d4cc78`. Evidence level: read from source; nothing here was run yet.

- DFlash2 is not a separate engine. The draft replaces the MTP head as the proposal source inside the Lightning MTP batched verify path.
  Verification, acceptance, cache rollback and emission are shared with MTP. The draft takes hidden states captured from five target
  layers (19, 23, 27, 31, 35 in the RadixArk draft) and proposes a block of up to 8 tokens, 4 by default for a causal DFlash2 draft.
- Attachment is by setting: `dflash_enabled` plus `dflash_draft_model` (a path), mutually exclusive with `mtp_enabled`. The only
  compatibility checks found are the target `model_type` (`qwen4_moe` is listed), hidden size and vocabulary size agreement through the
  draft loader, a refusal of drafts with a reduced vocabulary, and the layer ids against the target depth. Nothing compares the draft
  with the checkpoint's weights, so a draft trained on another checkpoint loads without a warning.
- Qwen4 opts in to row-exact verification (`_omlx_mtp_row_exact_verify`). For a single row the verify arithmetic is meant to equal
  one-row decode, so greedy output should equal autoregressive output exactly. The code comment says the same for MTP. With more than
  one row in the batch the row-exact mode is off (it is armed only for `inputs.shape[0] == 1`), so ties may flip there.
- Under sampling the path keeps draft log-probabilities for stochastic acceptance and residual sampling, that is rejection sampling,
  which preserves the output distribution rather than the token sequence. Not tested here: this study only runs greedy.
- v0.8.6rc1 has no vocabulary narrowing. Main (`a0d4cc78`, from #6260) adds `speculative/dflash/vocabulary.py`: the draft ranks candidates
  on head rows chosen by the script of the last 64 tokens (ranges of ids dominated by one script, groups of scattered tokens, and the added
  tokens), falling back to the whole head for any token outside a segment. The docstring says the target still verifies over the whole
  head, so it can change proposals, never output. Traditional Chinese falls under the `cjk` script; whether its segment is a contiguous
  range or a scattered group in this tokenizer, and what it does to acceptance, is not known and is measured (step 3 of the speed screen).
  It also quantizes the draft to 4-bit group 64 by default.

## Arms

Runtime: v0.8.6rc1 first. Main at `a0d4cc78` only if rc1 passes correctness and a difference between them matters for the recommendation.
Checkpoints: `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (the oQ4e), `tc3oliver/Qwen4-35B-A3B-Uncensored-oQ4h-hc8-mtp` (the oQ4h-hc8),
and for acceptance only the official `Qwen4-35B-A3B-oQ4e-mtp` on this machine. Draft: `RadixArk/Qwen4-35B-A3B-Dflash2` at revision
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, `model.safetensors` sha256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
Decoding arms: autoregressive (`mtp_enabled` false), MTP depth 1, 2, 3, DFlash2 (default block, default draft quantization).
Held fixed: KV settings, PLE residency, memory guard 50 GB, loopback port, thinking off, greedy, same server binary for all arms of a pair.

## Correctness check

Pair = the same checkpoint, the same runtime, the same server start; autoregressive then DFlash, temperature 0, 256 new tokens (512 for
the long-output kind). Prompt kinds: generated code, generated English prose, generated Traditional Chinese (built from templates in the
script, no captured text), a tool-calling request with a generated tool schema. Five prompts per kind. Also: one image request (generated
image), a `stop` string request, prompts of about 8K and 32K tokens, and two and four concurrent requests (each compared with its own
solo autoregressive output).

Comparison is on token sequences taken from the per-token `logprobs` the server returns, never stored as text. Per request, stored:
kind, match length in tokens, total length, finish reason on both sides, and for a divergence the top-1 minus top-2 log-probability gap of
the autoregressive arm at that position. Classes, fixed now:

- identical: the whole sequence and the finish reason match.
- tie: the first divergence has an autoregressive top-2 gap of at most 0.05 nats. That is a numerical tie between two top tokens, not a defect.
- defect candidate: a first divergence with a larger gap, a differing finish reason, a malformed or different tool call, or an error.

A control comes first: the autoregressive arm repeated against itself on the same prompts. If that control is not identical the
comparison is limited by run-to-run nondeterminism, and the tie threshold is re-derived from the control before anything is classified.
A defect candidate is reduced to the smallest prompt that reproduces it and examined before any speed number is read. If DFlash fails,
the reproducer goes to the team lead and nothing is posted upstream.
Reading: one pair per prompt is a Measured match length, not an estimate of a divergence rate. Twenty prompts per checkpoint cannot show the
rate is small, only that it is not large.

## Speed screen

Screening only: no claim follows from it (PROGRAM.md); a decision needs fresh prompts and the larger benchmark the team lead hands to benchprep.
Arms: autoregressive, MTP depth 1, 2, 3, DFlash2, on the oQ4e and the oQ4h-hc8. Prompt kinds: code, prose, Traditional Chinese, tool JSON,
four distinct prompts per kind, 256 output tokens requested with instructions that make every run reach the cap, greedy. Visiting order is
rotated between three blocks, and each visit unloads and reloads the model with an uncounted warm-up request. Each hold of the shared lock
stays under 20 minutes. Recorded per request: output tokens, TTFT, decode tokens per second, accepted tokens per step and the drafted and
verify latencies where the runtime reports them (else null), and the server's peak physical memory with the draft loaded, sampled at 0.25 s
(a lower bound). A comparison across oMLX versions is not a matched pair: the draft is compared with MTP only inside one runtime.

Acceptance on the official checkpoint: same prompts, same runtime, DFlash only, the official oQ4e against our oQ4e. The two differ in more
than the edit (publisher, calibration), so a lower acceptance on ours is Measured but not attributed to the layer-8-to-33 edit; only a
difference larger than the spread between prompts is read as a difference at all.

## What would change the plan

- Identical greedy output is not expected from batched verification with concurrent rows; ties there are reported, not hidden.
- If DFlash on the uncensored checkpoint accepts fewer than half the tokens per step that it does on the official one, the next question is
  whether a draft fine-tuned on this checkpoint is worth training; that is not started here.
- Stop the screen early if DFlash is slower than autoregressive on all four kinds for one checkpoint.

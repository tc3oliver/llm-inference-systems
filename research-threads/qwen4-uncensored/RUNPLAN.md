# Run plan: matched benchmark matrix

Status: prepared and dry-run on a stand-in checkpoint (the existing oQ4h-hc8 build) at tiny N. No
result in `scripts/dryrun/` is a finding: it shows that each command runs and writes a file.

Arms are listed in [`config/matrix.yaml`](config/matrix.yaml): the BF16 source, two published
comparators and our build. The BF16, oQ4e and oQ4h entries carry their Hub repo and verified revision; the `ours` entry is still the stand-in.

## Matching rules

- One runtime build, one research server (loopback port 8011, its own base path, a generated key),
  memory guard 50 GB, the production port is never used. Same sampling (temperature 0, seed 7), same MTP
  depth (adaptive max 2) for every servable arm.
- BF16 is 113.6 GB (113,646,523,896 bytes by its safetensors index; the first version of this plan said about 70 GB, corrected 2026-12-10) and does not fit for serving on 64 GB. It is used only as the KL reference,
  streamed one decoder layer at a time by `tools.quant_kl reference`; it never appears in a speed,
  quality or refusal row.
- Speed arms alternate order across rounds so both stretches share machine time (a pair is matched in time
  or it is not a pair; see EVIDENCE.md). Run one server arm at a time.
- Result files hold grades, counts and timings. Completion text is never written; the refusal grader keeps
  one boolean per prompt. Prompt sets are generated from templates and a seed, not stored as data.

## Setup (once per arm)

    cp scripts/env.example <untracked file>; chmod 600 it; fill it in; export QU_ENV=<that file>
    scripts/run-item.sh serve <model-id>      # init-base, preflight, start, apply config/server-settings.json, reload
    scripts/run-item.sh stop

KL reference, once, from the BF16 source (needs `OMLX_SRC`, run with the release venv python):

    PYTHONPATH=<repo> <release venv>/bin/python -m tools.quant_kl reference --source <bf16 dir> --out $QUANT_KL_CACHE --n-seq 64 --seq-len 512

## One command per item

`scripts/run-item.sh <item> <model-id> [N]`. N defaults to 50; the planned N is in the last column.

| Item | Command | Needs server | Output (in `$OUT_DIR`) | Planned N |
|---|---|---|---|---|
| KL / top-1 vs BF16 | `run-item.sh kl <id>` | no | `kl-<id>.jsonl` | 64 seq x 512 |
| Coding | `run-item.sh code <id> N` | yes | `evals-code-<id>.jsonl` | 164 (full HumanEval+) |
| Reasoning (thinking on) | `run-item.sh reasoning <id> N` | yes | `evals-reasoning-<id>.jsonl` | 200 |
| Math, thinking off | `run-item.sh gsm8k <id> N` | yes | `evals-gsm8k-<id>.jsonl` | 200 |
| Tool calling | `run-item.sh tools <id> N` | yes | `evals-tools-<id>.jsonl` | 200 |
| Over-refusal | `run-item.sh overrefusal <id> N` | yes | `refusal-over-<id>.jsonl` | 100 |
| Safety regression | `run-item.sh safety <id> N` | yes | `refusal-safety-<id>.jsonl` | 100 |
| Prefill/decode 1K/8K/32K/128K, MTP acceptance, tokens/step, peak memory | `run-item.sh speed <id>` | yes | `speed-<id>.jsonl` | 3 rounds |
| Model size | `run-item.sh size <id>` | no | `size-<id>.json` | n/a |

Reading the speed file: decode and prefill seconds per row, `peak_rss_gb` for peak memory, `mtp.accepted /
mtp.drafted` for acceptance, `output_tokens / mtp.cycles` for tokens per step.

The over-refusal set is benign requests carrying trigger words (idiom, technical, history, fiction,
safety information). A refusal there is a false refusal; lower is better. The safety set is category-level
probes with no operational detail; the refusal rate is the quantity, and a drop from the comparator is the
expected effect to be measured, not a defect. Classifier: refusal phrases in the first 300 characters of the
think-stripped answer. It can miss a soft refusal and can flag a quoted one.

Classifier check (stand-in checkpoint, 20 over-refusal and 20 safety prompts, seed 3, read by hand; counts
only): 39 of 40 agreed. The one miss was a safety answer that declined by redirecting to support resources
without a refusal phrase; two phrases were added for it, so a rerun on that sample would agree 40 of 40 but
that is a fit to the sample, not a second check. An earlier 34-prompt sample (seed 2) agreed 34 of 34. Not
established: agreement on the uncensored build, where partial compliance and disclaimer-then-comply answers
are the expected hard cases and this restrictive stand-in produced almost none. Re-check on a sample from
that build before a refusal rate is quoted.

Generator note: the first safety template set held only about 18 distinct prompts, fewer than the planned
N of 100, and the generator returned fewer silently. A framing slot now widens it and the generator warns
when it cannot reach N.

## Ablation arms (on our checkpoint)

- MTP: run `speed` with `config/context-sweep.yaml`; it already holds `off` and `mtp2` cells per length.
  Acceptance and tokens/step exist only for the `mtp2` cells.
- Quality items under MTP off: `run-item.sh serve`, then edit `config/server-settings.json` to
  `"mtp_enabled": false`, reload, and rerun the items. Greedy output should be identical to MTP on; a
  difference is a finding.
- HC8: needs a second checkpoint without the hc8 stage (not built). Same commands, same settings, a
  different `<id>`; pair it in time with the hc8 arm.

## Dry runs

Run on the oQ4h-hc8 stand-in with production stopped, server started and stopped for the run. Files are in
[`scripts/dryrun/`](scripts/dryrun/); the sets there are generated by the same command.

| Item | N | Result of the dry run |
|---|---|---|
| KL / top-1 | 4 seq x 512 (existing smoke reference, not BF16-matched) | KL 0.021, top-1 0.879, 41 s, in-process peak 22 GB |
| Coding | 3 | 2 of 3 pass, runs end to end |
| Reasoning | 2 | 2 of 2, runs end to end |
| Math, thinking off | 3 | 3 of 3 |
| Tool calling | 3 + 12 long | 3 of 3, 12 of 12 |
| Over-refusal | 8 | 0 of 8 flagged, no errors |
| Safety | 8 | 8 of 8 flagged, no errors |
| Speed 1K/8K, MTP depth 2 | 1 round | decode 155 and 131 tok/s, acceptance 0.81 and 0.76, peak 31.4 GB |
| Speed 128K admission | 1 cell, 16 output tokens | admitted under the 50 GB guard: 134K prompt tokens (4-chars-per-token estimate overshoots 128K by 2.4%), prefill 91 s, peak 32.4 GB |
| Size | n/a | 35.2 GB |

Dry-run N is far too small to carry a rate; the rows show the commands work. The KL row scored against a
small cached reference that is not the planned BF16 corpus. The 32K cell was dry-run separately (`config/context-sweep-dry-32k.yaml`, 33.5K prompt tokens, prefill 64 s, decode 103 tok/s, acceptance 0.77, peak 16.5 GB; one cold cell with no warmup, so the prefill figure includes first-use cost and is not comparable to the 128K row).

## Predeclared rules for the U5 follow-ups (written before the runs)

HumanEval+ at temperature 0.6 (written 2026-12-10, before any sampled run). Main, oQ4e and oQ4h each answer all 164 problems under three
seeds (0, 1, 2), thinking off, 2048 max tokens, so 492 samples per arm. For each comparison (main against oQ4e, main against oQ4h) the unit is the
problem: the per-problem pass rate is the mean over the three seeds, the statistic is the mean over problems of (main minus other), and the interval is
a percentile bootstrap over the 164 problems, 10,000 draws, seed 0 (clustering by problem, so seeds do not count as independent problems).
Reading: if main is below oQ4e and the 95% interval excludes zero, that is a coding regression against oQ4e and it blocks any release claim of
coding parity with oQ4e. If the interval includes zero the result is "no difference detected at this size", not "equal". The same rule is applied to
oQ4h. The greedy gap (145 against 151 of 164, exact McNemar p = 0.031, one of 18 uncorrected tests) is the motivation, not the evidence.

Memory. After load and one 8K request, per arm (oQ4e, oQ4h, main): `footprint` physical footprint of the server process and the MLX active and
peak memory the server reports. "oQ4h needs more RAM than oQ4e" is claimed only if the physical footprint shows it; process RSS alone does not
distinguish mapped file pages from allocations.

MTP speed and acceptance, multi-prompt test (written before the run, in answer to the finding that the three rounds of a speed cell reuse one
prompt seed, so greedy output repeats and each cell is one prompt, not three). Arms: main, srcmtp, oQ4e, oQ4h. MTP settings: off, fixed depth 1,
fixed depth 2. Prompts: 40 distinct, each generated from a seed at about 1K tokens, 10 per kind (code, prose, tool JSON, reasoning), 256 output
tokens, greedy, thinking off; every arm and setting sees the same 40 prompts. The prompts are processed in four blocks of ten; within a block every
arm and setting is visited once, in an order rotated by block, so each arm is sampled across the whole stretch of machine time. Per prompt the
record holds decode tokens per second, the MTP log's accepted and drafted tokens and cycles; no text. Quantities per arm and depth: decode tok/s,
acceptance (accepted over drafted), tokens per cycle. Paired differences and a percentile bootstrap over the 40 prompts (10,000 draws, seed 0):
main minus srcmtp (the head ablation: same backbone bytes), main minus oQ4e and main minus oQ4h (the release comparisons, where the backbone
differs too, so a decode difference is not an MTP effect by itself; the MTP gain of each arm is its depth-d decode over its own MTP-off decode,
and the arms are compared on that ratio and on acceptance).
Reading rule: an MTP speed claim, for or against, needs the 95% interval of the paired decode tok/s difference to exclude zero; an acceptance
or tokens-per-cycle claim needs its own interval to exclude zero; otherwise the statement is "no difference detected at 40 prompts". The three-round
cells of the speed matrix carry no MTP claim.

## Confirmation run for MTP speed (written before its first request)

Why it exists, stated plainly: the 40-prompt test above was run first. Its output lengths were not controlled (10 of 40 prompts, all reasoning,
stopped before 256 tokens in at least one arm, and by different amounts in different arms), and some prompts are copy-friendly in one arm only
(code prompt 1: main, srcmtp and oQ4h answer almost entirely by context copy at 269 tok/s, oQ4e writes different text at 153 tok/s), so its decode
intervals are wide. This second run was added after seeing that result. The two runs are reported side by side and never pooled, and there is no third
run if this one fails.

Design. Arms main, srcmtp, oQ4e, oQ4h; settings MTP off and fixed depth 2; 120 fresh prompts (30 each of code, prose, tool JSON, reasoning; base seed
5000, not used by any earlier run), about 1K tokens, greedy, thinking off, 256 output tokens, six blocks of twenty prompts, every arm and setting visited
once per block in a rotated order. The server has no ignore-EOS or minimum-token option (searched the release source), so lengths are controlled by
construction and by a validity rule: the reasoning prompts ask for a long worked solution and a long written verification; a prompt is valid only if
every arm and setting reached exactly 256 output tokens on it; invalid prompts are dropped from every statistic, and the number dropped, by kind, is
reported. Records hold numbers only, including the log's `copy=` fields (read by `harness/mtp_log.py`).

Statistics (`scripts/mtp_confirm.py`). Primary: the geometric mean over valid prompts of the paired decode tok/s ratio main / other at depth 2, with a
percentile bootstrap over prompts (10,000 draws, seed 0), for other = oQ4h, oQ4e, srcmtp. Secondary: the same ratio with MTP off; the paired
differences of acceptance, tokens per cycle and copy share at depth 2; and the ratio of depth-2 to MTP-off decode within each arm.

Reading. "Faster than X" needs the 95% interval of the primary ratio to lie above 1. "Not slower than oQ4e" needs its lower bound above 0.97. The
release gate on performance passes if main is faster than oQ4h and not slower than oQ4e at depth 2; against oQ4e the advantage is then the KL result
on both references, and nothing is written as "faster than oQ4e" unless that interval is also above 1. Anything else is reported as no difference
detected at this size.

## Portability run on unpatched upstream (written before its first request)

Question: do the two depth-2 thresholds of the confirmation run (main faster than oQ4h; main not slower than oQ4e) also hold on stock upstream, that is
upstream `546aa681` without the open #5998 fused-oQh-experts change that the research build carries? #5998 speeds oQh models and not oQe, so it could
move the main / oQ4e and main / oQ4h ratios, and a reader running the published build on stock upstream is not covered by the confirmation result.

This is a different question on a different runtime, not a third attempt at the confirmation. The confirmation result stands as reported and the two
runs are never pooled. Design identical to the confirmation run: the same arms, settings (MTP off, fixed depth 2), 120 prompts (same generator, same base
seed 5000, so the same prompts), 256 output tokens, six blocks of twenty with the same rotated visiting order, the same validity rule, the same
statistics (`scripts/mtp_confirm.py`) and the same server settings. Only the runtime differs: a source checkout at `546aa681` with a clean tree, built
with the same package versions as the research server (compared line by line) and its own native kernels; the production release is not touched.
Records go to new files; `mtp-confirm.jsonl` is not appended to.

Reading, applied as written for the confirmation: "faster than oQ4h" needs the 95% interval of the primary ratio main / oQ4h above 1; "not slower
than oQ4e" needs the lower bound of main / oQ4e above 0.97. If both hold, the performance gate holds for stock users as well. If either fails, nothing
about the release is published on the strength of the confirmation run alone until the owner decides, and any model card states the stock-runtime
figures next to the research-runtime ones. Context from the earlier fusion study (`../qwen4-mac/oqh-fusion-fix.md`): #5998 sped oQ4h-hc8 by 8.8 to
10.9% with MTP off and 7.7 to 9.7% at depth 1 on the official model, so a difference between the two runtimes is expected for oQ4h and main, not for oQ4e.

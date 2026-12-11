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

## Matched-head controls on an official release (written before its first request)

**Withdrawn by the owner on 2026-12-11, before any request was made against it.** No small run and no full run of this section was or will be
made, and its control directories were never completed (the queued graft job was cancelled; no weights were written). The text below is kept as
written. The speed and quality contrasts against published competitors in it are not run; `scripts/mtp_arms.py` and `scripts/verify_graft.py` stay in
the repository, unused.

Why it exists. The release condition is now a reproducible speed or quality advantage over same-class competitors on an unmodified official oMLX
release, with no clear capability regression, and the official MTP update must not be mistaken for the effect of our quantization. The published
competitors carry the older MTP head, ours carries the new one, so a speed difference between our build and a published one mixes the head and the
quantization. Two control arms separate them. Hc8 (the `main` arm) is not published and is kept here as a reference only. Earlier sections stand
unchanged; none of them was run on a release.

Runtime. oMLX v0.8.5, tag commit `318f6c65`, built from the release tag exactly as `brew install omlx --with-custom-kernel` builds it (the formula's
own pip flags, `[audio,cluster]` extras, the pins in the release's `pyproject.toml`, native kernels verified with the formula's own check) into a
scratch environment, so the pinned Homebrew install is not touched. The package versions (`pip freeze`) and the server's reported `server_git_sha` are
recorded with the data. Kernels are included because the official DMG and the `--with-custom-kernel` formula option ship them; a plain `brew install`
omits them and would not be this runtime. All servers on port 8011, memory guard 50 GB, fixed MTP depth 2, greedy, production stays stopped; all heavy
work holds the shared lock only while running.

Control arms (local only, never published). Take the competitor's checkpoint and replace only the shard(s) holding `mtp.*` with our quantized
`mtp.*` tensors (`scripts/graft_mtp.py`: names, shapes and dtypes must match or nothing is written). Checked before building: all 76 `mtp.*` tensors
have the same names, dtypes and shapes in the dsif2012 oQ4e, the zviratko oQ4h and our build, and the `mtp.*` quantization overrides in `config.json`
(8-bit, group sizes 64 and 128) are identical. `scripts/verify_graft.py` then proves, tensor by tensor and byte for byte, that every non-`mtp.*` tensor
equals the competitor's, every `mtp.*` tensor equals the donor's, and every other file is the competitor's file. The donor for the controls is our
main build's head; the head of our new oQ4e must be byte-identical to it, which is checked before the run, and if it is not the controls are regrafted
from the new oQ4e. Nothing is requantized from quantized weights.

Arms (keys in the analysis): `ours` our new oQ4e build; `dsif` the published dsif2012 oQ4e as downloaded; `dsif_nh` the same with the new head;
`zvi_nh` the published zviratko oQ4h with the new head; `main` our hc8 oQ4h build (reference).

Contrasts, each answering one question (decode tok/s, paired by prompt, geometric-mean ratio num/den):
- `total` = ours / dsif: what a downloader gains in total.
- `official` = dsif_nh / dsif: the part that is the official MTP update.
- `quant` = ours / dsif_nh: the part that is our quantization, with the head held equal. This is the only contrast that may be described as an effect of
  our quantization.
- Reported, not part of the rule: `class` = ours / zvi_nh (against the oQh competitor with the same head), `ref` = main / zvi_nh.
With MTP off the head is not used, so `off_ratio` of `quant` is the backbone-only comparison; `official` with MTP off should be 1 and is the control
check (if its interval excludes 1, the grafted copies are not equivalent to the originals and the contrasts cannot be read).

Small run (looks, does not decide). 40 fresh prompts (10 each of code, prose, tool JSON, reasoning; base seed 7000, unused by any earlier run), the
generator, validity rule (a prompt counts only if every arm and setting reached exactly 256 tokens), settings (MTP off, depth 2), block structure
(four blocks of ten, each arm and setting once per block in rotated order, uncounted warm-up after each reload) and statistics
(`scripts/mtp_arms.py`, 10,000-draw percentile bootstrap over prompts, seed 0) of the confirmation run. It is run once. Going on to the full run is
decided now: go on unless fewer than 30 prompts are valid, or the depth-2 interval of `total` lies entirely below 1 (our build clearly slower than the
published one as downloaded). Otherwise stop and report. The small run's numbers are not used in any claim.

Full run (decides). 120 fresh prompts (30 per kind, base seed 9000, unused by any earlier run and not overlapping the small run's prompts), six blocks
of twenty, same everything else, run once, never pooled with the small run or with any earlier run. Reading, on the depth-2 interval of the primary
ratio, as predeclared for the earlier runs:
- Speed advantage over the published build as downloaded: `total` interval above 1.
- That advantage is ours only if `quant` interval is above 1. If `quant` includes 1, the quantization is not shown to change speed and any card says
  the gain comes from the MTP head (the share is `official`). If `quant` is below 1, our quantization is slower with the same head and it is said so.
- "Not slower": lower bound above 0.97, as before; a pass of that rule is not a claim of parity or advantage.
- Nothing is written as faster unless its own interval is above 1, and a ratio against a different runtime is never compared (the earlier runs used other
  builds).

Quality part for `ours`, against `dsif` as downloaded, on the same release, one model at a time, one server, same code and sets as the earlier
sections (KL scoring is in-process and does not depend on the server runtime):
- KL against both BF16 references (seed 0 and held-out seed 1), mean and paired bootstrap over sequences as in section 1.
- HumanEval+ greedy (164 problems, exact McNemar) and sampled (temperature 0.6, three seeds, bootstrap clustered by problem), GSM8K, tools,
  vision, over-refusal and safety refusal, each as one paired difference `ours - dsif` with its 95% interval (McNemar exact test for the greedy and
  per-item sets, clustered bootstrap for the sampled one).
- Regression rule, fixed now. A clear regression on a task is a paired difference in favour of `dsif` whose 95% interval excludes zero (exact McNemar
  p below 0.05 for the per-item sets). A regression that is not excluded is a lower bound below -3 percentage points without a clear regression; it
  does not block, and it is stated next to the result. KL is a regression if `ours` is worse and the interval excludes zero on either reference.
  Safety refusal counts as a regression only if `ours` refuses less often by an interval that excludes zero; more refusals of benign prompts
  (over-refusal) count the other way.
- An advantage is the same test in the other direction. Twelve or more tests are run, uncorrected; a single isolated nominal result is reported as
  such and is not a basis for a claim.
- The quality part is Measured per task and is not a claim about capability beyond these sets.

What would change the plan: any control check failing (graft verification, `official` with MTP off, head-equality check), the server not reporting
`318f6c65`, a production or other-line process contending for the GPU during timing (host-load file kept as before; flagged cells are reported, not
dropped). Everything else is run as written.

## Stage-1 screening across runtimes, decoding, prompts, context and concurrency (written before its first request)

Purpose: find which factors move speed, memory or correctness enough to change the release choice (`PROGRAM.md`), and drop the rest before any stage-2
test. One factor at a time from the base cell (v0.8.5, MTP depth 2, 1K context, prompt kind code, one request, 256 output tokens, greedy). No full grid.
Screening numbers support no claim about any checkpoint or runtime; anything that decides something is repeated on fresh prompts in stage 2 with its
own predeclaration. The matched-head run above (42413fb) is unchanged and runs first.

Arms: published oQ4e (dsif2012), published oQ4e (AbusedCookies; its head may be a different official commit, so the head tensors are compared with
dsif's before anything is said about it), published oQ4h (zviratko), our hc8, our oQ4e. A mixed-precision candidate joins a block only when its
owner hands over the directory, and then runs in the blocks not yet started. Their MTP head is whatever they ship; the head tensor hash of every arm is
recorded with the data.

Runtimes (each its own scratch environment, built from the pinned source, package list and `server_git_sha` stored with the data): v0.8.5 (`318f6c65`,
primary); v0.8.6rc1; upstream main at one sha (`a0d4cc78`, not moved during screening); the same main with #5998 rebased (fetcher's pinned branch,
unvalidated until fetcher reports). v0.8.5 lacks #5953 (Qwen4 decode and MTP verify rework), so numbers from `546aa681` are not carried over to it
or to any other runtime here.

Prompts, all generated from seeds and never stored: code and English prose (`workloads/generator.py`), tool calling (`tool_json` of
`mtp_multiprompt.py`), Traditional Chinese (a new kind in the screening scripts, generated from seeds the same way, Traditional characters only,
checked by a character-set test). Each cell uses several distinct prompts (seeds), never one. Context cells use the generator's token-targeted
prompts and report the prompt token count the server saw.

Records per request: TTFT, prefill tokens and rate, decode tok/s, TPOT, output tokens, accepted and drafted tokens, cycles, draft and verify
latency where the MTP timing fields exist (null otherwise), physical footprint peak (`footprint -p` sampled every second during the cell, not RSS), model
size on disk, host-load samples. A value a runtime does not report is null, never zero.

Correctness check, before any speed of a speculative mode is reported: greedy output of depth 1, 2 and 3 against autoregressive output on the same
checkpoint and runtime, same prompts, token ids compared in order. Stored: match length in tokens and a class (identical; diverges at token k;
different length), never text. A divergence is classified as a numerical tie or a defect by the logit margin at the first differing token when the
server returns log-probabilities, otherwise left unclassified and not called a tie. Speed of a mode with an unexamined divergence is reported next to
it, not alone. This includes depths 1 to 3 on v0.8.5, which no earlier record covers.

Blocks, in the order of how much each could change the release choice, each standing alone and each interleaving its arms and settings inside one hold
of the GPU lock (rotated order per block of prompts, as in the earlier runs). Estimated GPU hours are from the earlier runs (about 4 s per short
request, about 20 s per reload, about 3 min for a 128K prefill) and are estimates, not budgets:
1. Correctness of MTP depths 1 to 3 on v0.8.5, five arms, 20 prompts (5 per kind) each: about 0.5 h.
2. Decoding factor on v0.8.5: autoregressive, depth 1, 2, 3, four kinds, 8 prompts per kind and cell, five arms: about 0.9 h.
3. Runtime factor, base cell plus the four decoding settings, six prompts per kind and cell, five arms, on v0.8.6rc1, main and main plus #5998, each
   preceded by its own correctness block (item 1 on that runtime): about 3.3 h for the three. This block can change the choice between an oQh and an
   oQe recipe, so it follows item 2 immediately.
4. Context factor on v0.8.5, autoregressive and depth 2, code and English, 1K, 8K, 32K at three prompts per cell and 128K at two, five arms: about 1.5 h.
   Peak footprint decides which cells run: a context whose footprint would pass the 50 GB guard is recorded as not run, with the measured footprint
   of the largest smaller cell, and is not forced.
5. Concurrency factor on v0.8.5, 1, 2, 4 and 8 simultaneous requests at 1K and 8K, autoregressive and depth 2, three repeats with distinct prompts per
   cell, five arms; per-request and total throughput; same guard rule: about 1 h.
6. DFlash2 arms on v0.8.6rc1 and main, settings from the `dflash` line, added to items 2, 3 and 5 for the arms that have a draft: hours set when the
   settings are handed over.
Total about 7.2 h plus DFlash2; the GPU lock is held only while a block runs and released between blocks.

What screening may conclude: which levels of a factor change a recorded quantity by more than the spread across distinct prompts within the cell (a
paired difference whose bootstrap interval over prompts excludes zero), and which levels are dropped. It may not conclude that an arm is faster, only
that a factor is worth a stage-2 test.

### Amendments to the stage-1 plan (written before its first request; they supersede the lines they contradict)

1. Correctness baseline. Per arm and runtime, autoregressive output is first compared with itself: run A after a reload, run B on the same server
   without a reload, run C after another reload. Only if A, B and C agree on every prompt (or the disagreements are themselves classified and counted)
   is a speculative mismatch read as an MTP matter. Every divergence stores the gap between the top two log-probabilities of the reference run
   at the first differing token (`top_logprobs`, 2, requested from the server; it is a log-probability difference, which equals the logit
   difference); a divergence with a gap below 0.05 nats is called a near-tie (changed from 0.1 on 2026-12-11, before any screening row existed, to match the rule of the DFlash screen so the two tables read side by side; a gap above 0.05 is a defect candidate), and a server that returns no log-probabilities in a
   mode gives class `no_logprobs`, which is reported as unexamined. The speculative modes are compared with the A-B-C baseline, not with zero.
2. Arms. Blocks 1 and 2 keep all five arms. Runtime, context and concurrency blocks use two: dsif oQ4e and our hc8 (one oQ4e, one oQ4h; the other oQ4e and
   oQ4h arms share their bit plans and are near duplicates for these factors). An arm is added to a block only where a result surprises, and then
   to that block only.
3. Order: blocks 1, 2, 4, 5, then 3. mixer's speed probes run before any of them. The release is judged on v0.8.5, so context and concurrency there
   precede other runtimes. Runtime environments: v0.8.6rc1 is dflash's (read-only); main `a0d4cc78` is built here; main plus #5998 is fetcher's
   revised commit, its sha taken from fetcher at the time and recorded.
4. Guard. A cell is "not run" only after an admission attempt: the request is sent, and the server's answer (HTTP status, error type) is recorded with
   the footprint peak reached; nothing is excluded on an estimate. A refusal stops the longer contexts of that arm and setting only.
5. Detectable difference. With n distinct prompts in a cell the paired speed ratio can show only a difference larger than about 2.8 sd/sqrt(n) (95%
   interval, 80% power), where sd is the standard deviation of the log ratio across prompts. From the confirmation run (119 prompts, depth 2) sd is
   about 0.10 across mixed kinds and about 0.015 with MTP off, so: n = 2 about 20%, n = 3 about 16%, n = 6 about 11%, n = 8 about 10%, n = 20 about 6%
   at depth 2, and about 1.5% or better with MTP off at n = 3. Within a single kind sd may be smaller; that is not assumed. A "no difference" below
   those sizes means not detected, and is written that way. The context block (2 or 3 prompts) and the concurrency block (3 repeats) therefore
   detect only large effects; their purpose is memory, admission and shape, not a ranking.

Tooling written before the first request: `scripts/screen_run.py` (modes kinds, identity, context, concurrency; settings ar, d1, d2, d3; the
Traditional Chinese kind is generated from a seeded vocabulary of Traditional-character phrases, tested to contain no simplified-only characters,
about 1K tokens; being drawn from a small vocabulary it is repetitive and may favour copy-based drafting, so it is reported as its own kind and never
pooled with the others). Physical footprint is sampled with `footprint -p` once a second in the runner.


## Reduced stage-1 plan: our two builds on v0.8.5 (written before its first request)

Decision of the owner, 2026-12-11: benchmarking competitors' checkpoints this way is dropped. This section supersedes the arms, the block list and the
estimates of the stage-1 plan and its amendments above; their design (base cell, one factor at a time, correctness baseline, admission attempts,
detectable differences, record fields, runner) is unchanged. Results already recorded against dsif2012 and zviratko stand as written.

Arms, in every block: `ours_e` our oQ4e with the new official MTP head (the baseline; its backbone bit plan is that of the published dsif2012 oQ4e)
and `hc8` our hc8 build (the arm where the oQh format matters). No competitor checkpoint is an arm anywhere. A mixed-precision candidate from the
mixer line replaces or joins `hc8` only when its directory is handed over, and a candidate that decides something gets its own predeclaration.

Runtime: v0.8.5 (`318f6c65`, venv and kernels as built for #86, key and base of its own). Other runtimes come last and only for what a card needs to
state, with their own predeclaration; none is built now.

Blocks, in order, each holding the GPU lock only while it runs, arms and settings interleaved within each hold. Estimated GPU hours (from earlier
runs: about 4 s per short request, 20 s per reload, about 3 min for a 128K prefill; estimates, not budgets):
1. Correctness: autoregressive A, B (no reload), C (after reload), then depths 1, 2, 3, 20 prompts (5 per kind: code, English, Traditional Chinese,
   tool calling), two arms: about 0.25 h.
2. Decoding: autoregressive and depths 1, 2, 3, the same four kinds, 8 prompts per kind and cell, two arms: about 0.5 h.
3. Context: autoregressive and depth 2, code and English, 1K, 8K, 32K at three prompts and 128K at two, with admission attempts: about 0.7 h.
4. Concurrency: 1, 2, 4, 8 simultaneous requests at 1K and 8K, autoregressive and depth 2, three repeats: about 0.8 h.
Total about 2.3 h. With two arms and 8 prompts per kind the smallest detectable speed ratio at depth 2 is about 10% in block 2, and with MTP off
about 1.5% (amendment 5); blocks 3 and 4 show only large effects and are read for memory, admission and shape.

The deciding speed test is not part of screening: it is the final candidate against `ours_e` on v0.8.5 with the same head, on fresh prompts, with its
own predeclaration written when the candidate exists.

### Reading of the reduced screening (written before its data)

`scripts/screen_analyze.py` summarises each block. Decoding: per arm and per kind (code, English prose, Traditional Chinese, tool JSON, and all
together) the ratio of each depth's decode tok/s to autoregressive on the same prompts, as a paired geometric mean with a 95% bootstrap interval over
prompts, with acceptance; a depth is called slower than autoregressive only if its interval lies below 1, faster only if above 1, otherwise not
separable at that n. The card's recommended depth is read from these per-kind intervals, not from a pooled number, and a kind where the best depth
differs from the others is reported as such. Identity: counts per class and the position and top-2 gap of every divergence; a divergence is a result,
and a near-tie is one with a gap below 0.05 nats; the raw gaps are kept in the output. Context and concurrency: medians per cell with admission outcomes, no ranking.

## Traditional Chinese depth bridge (written before its first request)

The screening on v0.8.5 (template zh-TW prompts of about 1K tokens, seeded) found MTP depths 1 to 3 faster than autoregressive decoding on our oQ4e; the DFlash
screen on other runtimes found depth 2 slower (0.93) and depth 3 slower (0.82 to 0.84) with its own zh-TW generator. The card's recommended depth depends on
which holds, so one short block settles whether the generators disagree on the same runtime. v0.8.5, our oQ4e only, settings autoregressive and depths 1, 2,
3, one server hold, two blocks of eight prompts with the settings visited in rotated order. Three prompt groups: `zh_tw_dflash` (8 prompts from the DFlash
line's generator, about 600 characters of seeded sentences, seeds 16100 to 16107), `zh` (4 prompts of the screening template, about 4,000 characters,
seeds 16200 to 16203), and `zh_natural` (4 short open questions written for this test, Traditional Chinese, about 50 tokens each; an addition to the
request, since both generators are template text and neither is real text). 256 tokens, greedy, validity and analysis as in the screening
(`screen_analyze.py kinds`: ratio to autoregressive per depth and group, paired, bootstrap over prompts; 4 prompts per group detect only very large
differences). Reading: a depth is slower than autoregressive for a group only if its interval lies below 1. If the two generators disagree on this
runtime, both are reported, and the group closest to natural text (`zh_natural`, with the caveat of n = 4 and a short prompt) is read first for the
card; if they agree with the screening, the earlier result stands for v0.8.5. The template result in `screen-kinds.jsonl` stays in the data either way.

Correction (2026-12-11, after the bridge run): the screening's Traditional Chinese template prompts measured about 2,600 tokens at the server, not the "about 1K" stated in the amendments above, because the tokenizer estimate used to size them was wrong for Chinese. The rules were not changed; the data keep the server's `prompt_tokens`.

## Stock memory settings, long-context admission (written before its first request)

The screening's long-context cells ran with the harness's raised memory guard (50 GB through `--memory-guard-gb`, which also writes a custom ceiling into the
server's settings). That says nothing about what an out-of-the-box oMLX v0.8.5 admits on a 64 GB machine, which is what the card needs. This block uses
a fresh base directory and starts the server without any memory flag, so its settings are the stock ones (tier `balanced`, prefill guard on; checked in
the base's `settings.json` before the first request and recorded). Arm: our oQ4e (`ours_e`) only; it tells early whether a model of this size can pass at all.
Machine: 64 GB. Cells: autoregressive and MTP depth 2, a prompt targeted at 131,072 tokens (measured about 112K at the server in the screening) and one
targeted at 153,600 tokens (to land at about 128K real tokens; the real count is read from the server), 2 prompts each (code, prose; seed 17000),
caches cleared before each request, one request at a time. Any refusal or abort is the result and is recorded with its HTTP status or exception type,
and the physical-footprint peak reached; nothing is retried or tuned. Reported: admitted or not, TTFT, decode, footprint peak. Read as a fact about the stock
install on this machine, not about other RAM sizes.

## Long-context admission ladder and the documented user setting (written before its first request)

Context: the stock-settings block showed that oQ4e is refused at about 90K tokens and above on this 64 GB machine at oMLX v0.8.5's default memory guard (`balanced`). The
card needs two facts per checkpoint: the largest context admitted at stock settings, and whether 128K is admitted with a setting a normal user is documented to
change, with no code change. Prompt lengths are server-counted, not generator targets: each prompt is built to within 0.4% of the target under the model's own
tokenizer (`screen_run.py context --real-tokens`; the server adds about 40 template tokens), one prompt kind (code), so kinds do not confound.

Ladder (S1). Stock settings: fresh base directory, no memory flag, the base's `settings.json` showing tier `balanced`, prefill guard on, no custom ceiling (checked
and recorded before the first request). Autoregressive and MTP depth 2, real-token targets 16,384, 32,768, 49,152, 65,536 and 81,920, one prompt per rung
(seed 17100), caches cleared before each, ascending order, every rung attempted even after a refusal (a refusal is recorded with its status and the largest
admitted rung is read from the rows). "Admitted" means the request returned its 256 output tokens; a refusal, an abort mid-prefill or an incomplete answer is not
admitted. Result per checkpoint: the largest admitted rung per setting.

Documented setting (S2, S3). oMLX v0.8.5's README documents two ways a user raises the memory guard: a tier at startup (`omlx serve --memory-guard safe`; the
tiers are safe, balanced, aggressive, with `balanced` the default and `aggressive` reserving the least for the system) and a custom ceiling in GB
(`omlx serve --memory-guard-gb 48`); both are also in the admin UI. S2 starts the server with `--memory-guard aggressive` and nothing else changed, S3 with
`--memory-guard-gb 48` (the README's own example value; this machine has 64 GB). Each in a fresh base. Cells: real-token target 131,072 (about 130.6K at the server),
code, autoregressive and depth 2, two prompts each (seeds 17200 and 17201), recorded: admitted or not and the reason, TTFT, decode, footprint peak. Both are run;
S3 is not conditional on S2. Reading: a checkpoint passes the 128K-on-64-GB rule only if it is admitted, at both settings of decoding, with a documented
setting and no code change; the setting is named on the card. A pass says nothing about the machine's remaining memory for other applications; the footprint
peak is recorded for that reason.

Checkpoints: our oQ4e now; the two mixed-precision candidates (their names are recorded when handed over) in the same hold if the handover comes before the hold
starts, otherwise in a repeat of the same cells. Server `server_git_sha` recorded as before.

## Deciding speed test: mixed-precision candidates against our oQ4e (written before its first request)

Question: is a candidate not slower than our oQ4e on unmodified oMLX v0.8.5, with the same official MTP head, at autoregressive decoding and at MTP depth 2? This is
the speed condition of `PROGRAM.md` (step 2: lower bound of the paired ratio above 0.97). Arms: `base` our oQ4e (the baseline build, 35.9 GB class), `L`
(`oQ4e-d5g32`: expert down_proj 5-bit everywhere, gate and up 4-bit group 32 in layers 0-9, 10-19 and 30-39, 37.60 GB) and `M2` (`oQ4e-d5gu128`: down_proj 5-bit
everywhere, gate and up 4-bit group 128 everywhere, 35.92 GB). All three carry the same MTP head tensors (checked by the line that built them; verified byte-identical
before the run by `verify_graft.py`-style tensor comparison of the `mtp.*` shards: see the data), and are served from standalone directories.

Design: the `mtp_multiprompt.py` protocol of the confirmation run: settings MTP off and fixed depth 2, 120 fresh prompts (30 each of code, English prose, tool JSON,
reasoning; base seed 19000, unused by any earlier run), instructions long enough to reach the cap, 256 output tokens, greedy, thinking off, six blocks of twenty with every
arm and setting visited once per block in rotated order, uncounted warm-up after each reload; valid prompt = every arm and setting reached exactly 256 tokens.
Runtime: v0.8.5 `318f6c65`, unmodified, with the harness's memory guard raised to 50 GB identically for all arms (recorded; the long-context admission facts
are measured separately at stock settings). Host-load samples kept. Run once, never pooled with earlier runs.

Statistics (`mtp_arms.py`, 10,000-draw percentile bootstrap over prompts, seed 0): paired geometric-mean ratio of decode tok/s `L/base` and `M2/base`, with MTP off
and at depth 2, plus `L/M2`, acceptance and tokens-per-cycle differences at depth 2, and each arm's depth-2 over MTP-off gain.
Reading: a candidate is "not slower" if the lower bound of its ratio against `base` exceeds 0.97 in BOTH settings; "faster" only if the interval lies above 1;
a ratio whose interval includes values below 0.97 is "not shown not-slower", reported as such, not as a failure of the build. Size and quality are separate gates.

Engagement check before the run: for each arm, a fresh server process loads the model and serves two short requests at depth 2, and the log lines saying the
fused routed-expert decode and verify-window paths engaged are counted (`scripts/engage_check.py`; the server logs them once per process). An arm for which they
are absent is reported as running on a fallback, and its speed is read with that caveat before any ratio is interpreted.

## L check for the card's depth and concurrency advice (predeclared 2026-12-11, before the first request)

Question: do the two usage tips written from our oQ4e measurements (Traditional Chinese: depth 1 or off; many simultaneous users: MTP off) hold for `oQ4e-d5g32` (L)? Same protocol as the screening, unmodified v0.8.5, harness memory guard 50 GB, L only. (a) `zh_depth.py`: the 16 prompts of the zh bridge (8 DFlash-generator, 4 template, 4 natural; seeds 16100 to 16203), settings ar, d1, d2, d3, 256 tokens, two blocks; read with `screen_analyze.py kinds` as paired geometric-mean ratios against ar. (b) `screen_run.py concurrency`: 1K prose prompts, concurrency 4 and 8, settings ar and d2, 3 reps, total tok/s. Reading: a tip is kept if L shows the same sign as oQ4e (depth 2 ratio below 1 for natural zh text; d2 total tok/s below ar at 4 and 8 requests); otherwise the card quotes L's own result. Run once.

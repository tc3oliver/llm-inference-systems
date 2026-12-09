# Which of oQ4h-hc8 and oQ4e decodes faster on the staged production build, with MTP on and off?

**Status (2026-12-09): graded 2026-12-08 (outcome and six-round rerun below): oQ4e is faster with MTP off (4.3% at 1K, 3.9% at 8K), no resolved difference at 3% at MTP depth 1 1K (2.9%), faster at 8K (6.9%). Quality is checked in [`oqh-vs-oqe-quality.md`](oqh-vs-oqe-quality.md). Go-live is not decided here.**

Written 2026-12-08, before any run of this experiment.

## Question

The production candidate is oQ4h-hc8 (MTP depth 1). oQ4e is the other published 4-bit checkpoint of the same
model. Earlier pairs of the two (`data/raw/pair-oq4h/`, `data/raw/fusion-control/`) ran on other builds. This pair runs
both on one build, the staged production source at `9722db09` (upstream `546aa681` plus #5998), in one session,
with the arm order rotated, so the decode and prefill difference between the checkpoints can be read without a build
change in between. It is a speed pair only: quality (KL against BF16) is in `data/quality/` and is not re-measured.

## Arms and design

`tools.optkit.compare`, baseline oQ4h-hc8, candidate oQ4e. Three rounds; each round runs both arms, each on its own
fresh server start, the arm order rotated left by one each round (hc8, e; e, hc8; hc8, e). Per arm and round: code
prompts of 1,024 and 8,192 tokens, 256 output tokens, cold cache before every request, one uncounted warm-up of the
same prompt, thinking off, greedy. First MTP off, then `mtp_fixed_depth: 1` (one model reload), the order production
uses for depth 1. Table resident (`qwen4_ple_ssd_offload` false), SpecPrefill off, `trust_remote_code` true. The server
is the production release's own interpreter and compiled kernels run from a read-only copy of its source on the research
port, with research state; nothing under the release or its LaunchAgent is touched. MTP acceptance comes from the
server log.

## Metrics and reading rule

Primary: decode tok/s, per cell (MTP off or depth 1, 1K or 8K prompt). For each cell the ratio r is the median of the
three rounds for oQ4e over the median for oQ4h-hc8; the per-round ratios r_i pair the two arms of the same round.

- **oQ4e faster** in a cell if r is at least 1.03 and all three r_i are above 1.
- **oQ4h-hc8 faster** if r is at most 1/1.03 and all three r_i are below 1.
- **No difference at 3%** otherwise.
- **Noisy**: any cell where an arm's three rounds spread more than 3% around their median. A verdict there needs the
  worst round of the faster arm to beat the best round of the other by 3%; otherwise the cell is "not resolved".
- MTP depth 1 depends on draft acceptance, which varies about 20% between runs, so the pairing and the three-of-three
  rule matter most for those cells. Acceptance is reported per arm and round next to the speeds, and a depth-1 verdict
  is read with it: a speed gap that follows a gap in acceptance is reported as that.
- **Production relevance:** the two depth-1 cells are the ones that bear on the choice; the MTP-off cells are context.
  If the two depth-1 cells disagree the result is "mixed" and is reported as such.

Secondary, same rule: prefill speed (prompt tokens over prefill time) and TTFT per cell. Stored bytes are reported.
Peak RSS is not read: for MTP-off rows the sampler read 1.5 to 6 GB on this server (`data/README.md`), a known
artefact.

## Validity

Every row must carry server git sha `9722db09` and the settings above in its record; a row that does not is dropped and
named. A round that fails to complete leaves its cells null, never zero. The run is invalid if the server of either arm
starts with a different source (the sha check) or if a depth-1 cell has no MTP acceptance record for both arms.

## Not established by this run

Quality or long-context behaviour of either checkpoint; anything on a build other than this one; any prompt length
beyond 8K; concurrency; the cause of any difference found (a checkpoint's quantization layout and the fused kernels it
can use are both candidates, and this design does not separate them).

## Outcome (2026-12-08)

Data `data/raw/staged-build-pair/`, graded by `scripts/grade/staged_pair.py`. All 24 rows carry server git sha `9722db09` and
the predeclared settings; every depth-1 cell has an acceptance record for both arms. Stored bytes: oQ4h-hc8
35,182,307,797 and oQ4e 35,215,477,491 (earlier run, same checkpoints). Decode tok/s per round (rounds 0, 1, 2), medians
in bold:

| cell | oQ4h-hc8 | oQ4e | ratio r | paired ratios | verdict (predeclared rule) |
|---|---|---|---|---|---|
| MTP off, 1K | 110.8, 112.2, 112.2 (**112.2**) | 117.0, 116.9, 117.3 (**117.0**) | 1.043 | 1.056, 1.042, 1.045 | oQ4e faster |
| MTP off, 8K | 98.0, 101.6, 101.4 (**101.4**) | 105.3, 105.7, 105.3 (**105.3**) | 1.039 | 1.075, 1.040, 1.039 | oQ4e faster |
| MTP 1, 1K | 61.2, 138.4, 140.6 (**138.4**) | 144.7, 145.1, 144.8 (**144.8**) | 1.046 | 2.364, 1.048, 1.029 | not resolved (noisy) |
| MTP 1, 8K | 125.4, 126.2, 125.9 (**125.9**) | 119.2, 134.8, 134.7 (**134.7**) | 1.070 | 0.950, 1.069, 1.070 | no difference at 3% |

The MTP-off 8K cell is flagged noisy (oQ4h-hc8 spread 3.6%) and still passes the noisy-cell condition (worst oQ4e round
105.3 against best oQ4h-hc8 round 101.6 times 1.03 = 104.6). The two MTP-on cells are the ones that bear on production, and
by the rule neither is a verdict: round 0 of oQ4h-hc8 at 1K (61.2 tok/s) and round 0 of oQ4e at 8K (119.2 tok/s) are
outliers whose cause was not identified; they sit in different arms and different positions of the round, so "the first
MTP-on request after a reload" does not explain both.

**Draft acceptance (log; identical in all three rounds of an arm):** oQ4h-hc8 0.868 at 1K and 0.841 at 8K; oQ4e 0.844 at
1K and 0.898 at 8K. At 1K oQ4e is faster with a lower acceptance, so its depth-1 lead there is not an acceptance
effect; at 8K its acceptance is higher, which can account for part of its lead (Inferred, not isolated).

**TTFT and prefill (Measured):** equal within 1% in every cell (median TTFT 0.693 against 0.688 s at 1K, 4.97 against 4.95
s at 8K, MTP off; prefill about 1,632 tok/s at 1K and 1,703 against 1,710 at 8K). Neither checkpoint prefills faster.

**Reading.** With MTP off, oQ4e decodes 4.3% (1K) and 3.9% (8K) faster, in every paired round. With MTP depth 1 the
result is not resolved by the rule: the medians put oQ4e 4.6% (1K) and 7.0% (8K) ahead, and in the four paired rounds
other than the two outliers it leads by 2.9% to 7.0%, but that is a look at the data after the rule failed to resolve
them (post hoc), not a verdict. No cell shows oQ4h-hc8 faster. This is decode speed only; quality is not re-measured here.
A rerun of the two MTP-on cells with more rounds would settle them. Not established: the cause of the gap, the two
outliers, and anything beyond 8K or on another build.

## Amendment (2026-12-08, before the rerun): the two MTP depth 1 cells again, six rounds

Written before any request of the rerun was sent. It repeats only the two cells the rule left unresolved: MTP depth 1
at 1K and at 8K prompts. The build (oMLX 9722db09), checkpoints, settings, output length and greedy decoding are the
ones above; the MTP-off cells are not rerun and keep their verdicts.

- **Rounds:** six per cell, arm order rotated left by one each round, each arm started fresh for each round (one reload
  per arm per round).
- **Warm-up:** unchanged from the first run and stated here so it is on record: the harness sends one uncounted,
  unrecorded request with the cell's own prompt before each cell, after the reload for the first cell (two cells, so
  two per arm per round), and no counted request precedes the first of them. Those warm-ups were present in the first run and
  did not prevent the two outliers above, so the rerun does not assume they prevent them; the six rounds are the
  remedy, the warm-up is not.
- **Verdict rule for six rounds** (the 3% bar and the noisy-cell condition are unchanged): r is the median of the
  six rounds of oQ4e over the median of the six of oQ4h-hc8. "oQ4e faster" needs r >= 1.03 and at least five of the six
  paired ratios above 1; "oQ4h-hc8 faster" needs r <= 1/1.03 and at least five of six below 1; otherwise "no
  difference at 3%". The five-of-six allowance replaces "every round" so that one outlier round cannot decide a cell
  alone; any round outside it is listed in the outcome.

## Outcome of the six-round rerun (2026-12-08)

Data: [`data/raw/staged-build-pair-mtp1-six-rounds/`](data/raw/staged-build-pair-mtp1-six-rounds/), graded by
[`scripts/grade/staged_pair.py`](scripts/grade/staged_pair.py) under the amendment's rule. All rows are from oMLX
9722db09. Decode tok/s per round (rounds 0 to 5), medians in bold (Measured, matched in time):

| cell | oQ4h-hc8 | oQ4e | ratio r | paired ratios | verdict (amendment rule) |
|---|---|---|---|---|---|
| MTP 1, 1K | 140.7, 140.4, 141.0, 141.6, 141.0, 141.2 (**141.0**) | 145.3, 144.9, 145.3, 145.4, 144.8, 144.6 (**145.1**) | 1.029 | 1.033, 1.032, 1.030, 1.026, 1.027, 1.024 | no difference at 3% |
| MTP 1, 8K | 126.2, 126.6, 127.2, 125.8, 126.8, 126.4 (**126.5**) | 135.7, 135.3, 135.0, 134.0, 135.5, 135.1 (**135.2**) | 1.069 | 1.076, 1.069, 1.062, 1.065, 1.069, 1.069 | oQ4e faster |

- **1K:** oQ4e is ahead in all six paired rounds, by 2.4% to 3.3%, but the median ratio is 1.029, just under the 1.03
  bar, so by the rule this is no difference at 3%. The direction is consistent; the size is at the bar and is not
  resolved above it. No cell is noisy (arm spreads 0.5% to 1.3%).
- **8K:** oQ4e is ahead in all six rounds by 6.2% to 7.6%.
- **The first run's outliers did not recur** (61.2 and 119.2 tok/s there; every round here is within 1.3% of its arm's
  median). Their cause is still not established.
- **Draft acceptance** (server log, identical across rounds): oQ4h-hc8 0.868 at 1K and 0.841 at 8K; oQ4e 0.844 and 0.898,
  the same as the first run. At 1K oQ4e leads with the lower acceptance. At 8K its higher acceptance can account for
  part of the lead (Inferred, not isolated).
- **TTFT** (Measured): 0.708 against 0.703 s at 1K and 5.16 against 5.13 s at 8K; neither checkpoint prefills faster.
- Not established: the cause of the gap, anything beyond 8K or on another build. Decode speed only; quality is not re-measured here.

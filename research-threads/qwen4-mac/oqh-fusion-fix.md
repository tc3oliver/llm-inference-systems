# Does a fused routed-decode path close oQ4h-hc8's decode gap?

Written 2026-12-05, before any served run of the patched build.

## Question

`decode-fusion-control.md` found that most of the oQ4e-to-oQ4h-hc8 decode gap is oMLX's
routed-decode fusion, which grouped oQh layers skip. A change in the oMLX fork, branch
`perf/qwen4-oqh-routed-decode` (commit `fc488a1d` on oMLX 46a31ded), gives those layers a
fused one-token path. It rotates the input once, then runs a fused gate/up pair kernel
reading the oQh scales (the kernel oMLX PR #5797 added for Hy4), SwiGLU with the down
rotation, and the existing down-and-combine kernel. That is 4 expert launches instead of 5.
The shared expert stays unfused. Two checks live in the fork and are not reproducible
from this repository. Its unit tests assert the fused output bit-identical to the
composed one, which describes the implementation and is not a measurement. An in-process
run on the real checkpoint gave the same 64 greedy tokens with the change on and off
(Observed). A fork-side timing of one layer's MoE block also favoured the fused path; its
rows are not in `data/`, so it is not quoted here.

## Arms

Two server builds, same machine, same research base:

- **stock**: oMLX 46a31ded with the two local quantizer patches, as every earlier run.
- **patched**: the same plus `fc488a1d`.

oQ4h-hc8 and oQ4e run on both builds. Workload and settings are
`config/04-model-pair-grid.yaml` (1K/8K/32K, cold, MTP off, offload off, thinking off).
There are three rounds, and the build order alternates each round. The build is written
into `model_revision` (`-oqh-fused`), and `server_git_sha` names the commit.

## Reading the result

The gap is stock oQ4e decode minus stock oQ4h-hc8 decode, by median, at each length.

- Patched oQ4h-hc8 is at least 5% faster than stock at 1K and at 8K: the change is worth
  sending upstream. Its effect is reported as the share of the gap it closes.
- Under 5% at either length: report it, and do not open the upstream PR on speed grounds.
- oQ4e moves by more than 3% between builds: the change, or the build switch, disturbs a
  format it should not touch, and the run does not answer the question.

Output identity on the server is checked too: with temperature 0 and the same seed, the
two builds' completions should agree. The run records keep no completion text, so the
check reports only whether the output token counts and finish reasons match. Text
identity rests on the in-process check above.

## Changes

**2026-12-05, first attempt aborted.** The patched build's environment had been resolved
fresh and carried a newer FastAPI that the server could not start with. The run was
stopped after one stock round, and its six rows are discarded, not kept. The patched
build's environment now has exactly the stock build's package versions (`uv pip sync`
from the stock freeze, compared line for line), and the script also passes each build's
source checkout, so `server_git_sha` names the build that served. The run restarts from
round 0.

**2026-12-05, head commit re-measured.** The pull request's head, `ffee47d2` (one commit,
rebased onto oMLX main `020e17c5`, with the review fixes), was served against stock main
`020e17c5` on the same machine with the same script, three rounds each with the build
order alternating. Source: `data/raw/oqh-fusion-fix-head/` (`pr5998-*.jsonl` with MTP off, 9 rows per
file; `pr5998-mtp1-*.jsonl` with `config/05-mtp1-build-pair.yaml`, 12 rows per file).
`server_git_sha` is `020e17c5` on every stock row and `ffee47d2` on every patched row,
every row is 256 output tokens. Decode tok/s, median of three, MTP off
(`config/04-model-pair-grid.yaml`):

| arm | 1K | 8K | 32K |
|---|---|---|---|
| oQ4e, stock | 116.5 | 105.6 | 103.6 |
| oQ4e, head | 117.3 | 105.8 | 104.0 |
| oQ4h-hc8, stock | 101.2 | 92.7 | 91.3 |
| oQ4h-hc8, head | 112.2 | 101.3 | 99.3 |

MTP at depth 1 (`config/05-mtp1-build-pair.yaml`):

| arm | code 1K | code 8K | prose 1K | prose 8K |
|---|---|---|---|---|
| oQ4e, stock | 153.0 | 141.4 | 135.5 | 127.5 |
| oQ4e, head | 152.7 | 140.0 | 134.9 | 126.1 |
| oQ4h-hc8, stock | 134.7 | 128.8 | 118.2 | 109.6 |
| oQ4h-hc8, head | 146.2 | 138.7 | 129.4 | 119.3 |

- **Measured.** With MTP off the head decodes oQ4h-hc8 10.9% faster at 1K, 9.3% at 8K and
  8.8% at 32K. With MTP at depth 1 it is 8.5% faster on code at 1K, 7.7% on code at 8K, 9.5%
  on prose at 1K and 8.9% on prose at 8K. The speed claims measured on `fc488a1d` and
  `6aabc25e` hold on the head.
- **Derived.** From unrounded medians, the head closes 71.8%, 67.1% and 65.5% of the
  oQ4e-to-oQ4h-hc8 gap with MTP off (1K, 8K, 32K), and 62.7%, 78.2%, 64.4% and 54.3% with
  MTP at depth 1 (code 1K, code 8K, prose 1K, prose 8K).
- **Measured.** oQ4e moves by +0.2% to +0.7% with MTP off and by -0.2% to -1.1% with MTP on,
  inside the 3% neutrality check.
- **Observed.** One oQ4e stock row at 8K, MTP off, round 2, ran at 64.0 tok/s against 106.3
  and 105.6 in the other two rounds. The cause is not identified; the median of three
  sets it aside, and the row is kept in the data.
- **Derived.** MTP acceptance (accepted over drafted) is identical across the head's three
  rounds and equals the stock build's rounds 1 and 2 on both models in every cell. The only
  difference between the arms is stock round 0, the round-0 anomaly noted in
  `data/README.md`. Pooled over three rounds, stock to head: oQ4h-hc8 0.821 to 0.798 (code
  1K), 0.837 to 0.821 (code 8K), 0.678 to 0.671 (prose 1K), 0.660 to 0.660 (prose 8K);
  oQ4e 0.878 to 0.858, 0.857 to 0.832, 0.686 to 0.671, 0.709 to 0.693. Those pooled
  differences come from stock round 0 alone.
- **Not established.** The cause of the stock round-0 difference, and end-to-end output
  identity on the head; the run records keep no completion text.

**2026-12-06, rebased head re-measured.** oMLX main moved to `8603909e`, and #5953 (merged
2026-12-05) rewrote parts of `qwen35_moe_routed_decode.py`. The pull request was rebased onto it
as `e731d91e`. That commit is the conflict resolution plus a `scales` argument to the MLX format
reader, which the oQh path needs after #5953. The same script and method ran main `8603909e`
against `e731d91e`, three rounds, build order alternating, with main first in round 0. Both
builds' environments were synced from one package freeze. Source: `data/raw/oqh-fusion-fix-rebase/`
(`pr5998r-*.jsonl` with MTP off, 9 rows per file; `pr5998r-mtp1-*.jsonl`, 12 rows per file).
`server_git_sha` is `8603909e` on every main row and `e731d91e` on every patched row. Every row
is 256 output tokens. Decode tok/s, median of three, MTP off:

| arm | 1K | 8K | 32K |
|---|---|---|---|
| oQ4e, main | 117.1 | 105.7 | 104.1 |
| oQ4e, rebased head | 116.8 | 105.2 | 103.6 |
| oQ4h-hc8, main | 101.0 | 92.4 | 90.6 |
| oQ4h-hc8, rebased head | 111.6 | 100.8 | 98.7 |

MTP at depth 1:

| arm | code 1K | code 8K | prose 1K | prose 8K |
|---|---|---|---|---|
| oQ4e, main | 156.8 | 147.5 | 138.4 | 130.3 |
| oQ4e, rebased head | 156.9 | 147.3 | 138.7 | 130.5 |
| oQ4h-hc8, main | 136.4 | 134.7 | 118.5 | 112.0 |
| oQ4h-hc8, rebased head | 148.6 | 147.0 | 129.9 | 122.9 |

- **Measured.** With MTP off the rebased head decodes oQ4h-hc8 10.5% faster at 1K, 9.1% at 8K
  and 8.9% at 32K. With MTP at depth 1 it is 9.0% faster on code at 1K, 9.1% on code at 8K, and
  9.7% on prose at both lengths. The speed claims measured on `ffee47d2` hold after the rebase.
- **Measured.** oQ4e moves by -0.3% to -0.5% with MTP off and by -0.1% to +0.2% with MTP on,
  inside the 3% neutrality check.
- **Derived.** From unrounded medians, the rebased head closes 65.8%, 63.1% and 60.0% of the
  oQ4e-to-oQ4h-hc8 gap with MTP off (1K, 8K, 32K), and 60.0%, 95.8%, 57.3% and 59.6% with MTP
  at depth 1 (code 1K, code 8K, prose 1K, prose 8K). The code-8K figure is large because main's
  gap in that cell is small (12.8 tok/s). That narrow gap is main's, not the change's.
- **Derived.** MTP acceptance (accepted over drafted) is identical across the rebased head's three
  rounds and equals main's rounds 1 and 2 in every cell on both models. Main's round 0, which
  ran first, differs in 6 of the 8 cells, the same first-arm round-0 pattern recorded for the
  earlier runs in `data/README.md`. Its cause is not identified.
- **Observed.** 64-token greedy output identity on the server. Three cells (code 1K, prose 1K and code
  8K from the workload generator, greedy, seed 7, MTP off, 64 tokens, `record_output` on) were run
  with a config that is not tracked, because no tracked config may record completion text. Both builds returned identical
  completion text on oQ4h-hc8 and on oQ4e, 6 of 6 pairs (`identity-*.jsonl`). The text was
  compared outside the repository and is not kept here; each row carries `correctness.output_sha256`,
  and the six pairs of hashes match. The 9-10% oQ4h-hc8 speedup above shows
  that the fused path ran in the patched build. This is end-to-end identity for these prompts,
  not a proof of bit-identity for every input.

## Result

Recorded 2026-12-05. Source: `data/raw/oqh-fusion-fix/`, 9 rows per arm (three rounds of
1K/8K/32K, cold), every row 256 output tokens and no reasoning tokens. `server_git_sha` is
`46a31ded` on every stock row and `fc488a1d` on every patched row. Decode tok/s, median:

| arm | 1K | 8K | 32K |
|---|---|---|---|
| oQ4e, stock | 118.0 | 106.0 | 104.3 |
| oQ4e, patched | 117.3 | 105.8 | 104.1 |
| oQ4h-hc8, stock | 101.8 | 93.1 | 91.5 |
| oQ4h-hc8, patched | 112.3 | 101.5 | 99.8 |

- **Measured.** The patched build decodes oQ4h-hc8 10.3% faster at 1K, 9.0% at 8K and
  9.1% at 32K. Prefill (TTFT) does not move. That clears the 5% line at 1K and 8K, so by
  the reading rule the change is worth sending upstream.
- **Derived.** It closes 65% of the oQ4e-to-oQ4h-hc8 gap at every length (10.5 of 16.2,
  8.4 of 12.9 and 8.3 of 12.8 tok/s). oQ4h-hc8 now decodes 4.3% to 4.8% slower than oQ4e,
  against 12% to 14% before.
- **Measured.** oQ4e moves by at most 0.6% between builds, inside the 3% neutrality check.
- **Observed.** Output token counts match on every pair (all 256). The run records keep no
  completion text or finish reason, so served text identity is not checked here; it rests
  on the in-process 64-token greedy match and the bit-identity tests.
- **Not established.** Where the remaining 35% of the gap goes. The patched path still
  runs the shared expert unfused and the expert block in 4 launches against oQ4e's 2;
  that those account for it is **Inferred**.
- **Not established.** The effect with MTP on, where verify runs a wider window that this
  change does not touch (the window path needs a folded plan, which the oQh plan is not).

## Follow-up: with MTP on

Written 2026-12-05, after the result above and before this run. The recommended setting
for this checkpoint is `mtp_fixed_depth: 1`, and the change leaves MTP's verify step on the
composed path (fork tests), so its gain could shrink with MTP on. `config/05-mtp1-build-pair.yaml`
runs the fixed-depth-1 cells of the MTP grid on both builds, three rounds, build order
alternating. If patched oQ4h-hc8 is at least 3% faster than stock on code and prose at 1K,
the change also helps with MTP on; under that, report that its gain is an MTP-off gain.
oQ4e must stay within 3% between builds, as above.


### Follow-up result

Recorded 2026-12-05. Source: `data/raw/oqh-fusion-fix-mtp1/`, 12 rows per arm (three
rounds of code/prose at 1K/8K, warm), no reasoning tokens, `server_git_sha` as above.
Decode tok/s, median, `mtp_fixed_depth: 1`:

| arm | code 1K | code 8K | prose 1K | prose 8K |
|---|---|---|---|---|
| oQ4e, stock | 152.9 | 140.8 | 135.9 | 127.5 |
| oQ4e, patched | 152.2 | 140.4 | 134.5 | 126.9 |
| oQ4h-hc8, stock | 134.4 | 128.7 | 118.8 | 109.1 |
| oQ4h-hc8, patched | 134.5 | 128.5 | 118.3 | 109.2 |

- **Measured.** With MTP at depth 1, the patched build does not speed oQ4h-hc8 up: every
  cell is within 0.5% of stock, under the 3% line. On these cells, the change's gain is an
  MTP-off gain.
- **Measured.** oQ4e moves by at most 1.0%, inside the neutrality check.
- **Observed.** Acceptance is identical between builds in rounds 1 and 2. In round 0 the
  stock arms, which ran first that round, accepted more (oQ4h-hc8 0.87 vs 0.80 on code at
  1K) and in several cells decoded faster (139.6 vs 134.4). The prompts and the greedy
  setting are the same, so something about that first stretch differed: cache state, or
  the server-log window attributed to the row. The cause is not identified. The medians
  set round 0 aside in every stock cell, so the table does not rest on it.
- **Derived.** With MTP on, oQ4h-hc8 decodes 9% to 14% slower than oQ4e (134.4 vs 152.9 on
  code at 1K; 109.1 vs 127.5 on prose at 8K), the same order as the MTP-off gap before the
  change. Its acceptance is also lower on code (0.80 vs 0.86 at 1K).
- **Inferred.** With MTP at depth 1, the main model scores the drafted token together
  with the next one, a two-token window. In oMLX that window takes the verify path, not
  the one-token decode path the change fuses. Both the batched window path (it needs a
  folded plan, which the oQh plan is not) and the one-row verify path stay composed for oQh.
  That is read from the source and asserted by fork unit tests; no profile here shows
  which launches a served MTP step runs.

If that inference holds, the next step is a fused verify-window path for grouped oQh.


## Follow-up 2: a fused verify window

Written 2026-12-05, before this run. Fork commit `6aabc25e`, on top of `fc488a1d`, gives
grouped oQh a fused path for the multi-row verify window. It rotates every row, runs one
paired gate/up launch over all row-expert pairs, then `act_split_had` and a new
down-and-combine window kernel. The shared expert stays unfused, row by row. Fork unit
tests assert it bit-identical to per-row composed blocks. A block-level check on the
real checkpoint (layers 0, 1, 2, 20, 39; widths 2 to 4) matched (Observed, fork-side; no
rows here). End-to-end MTP output identity is not checked.

Same design as the follow-up above (`config/05-mtp1-build-pair.yaml`, both checkpoints,
three rounds, build order alternating), with the patched build at `6aabc25e`. The arm is
marked `-oqh-window`. If patched oQ4h-hc8 is at least 3% faster than stock on code and
prose at 1K, the window path is worth sending upstream with the one-token path; under that,
report it and keep it off the PR. oQ4e must stay within 3% between builds. This matters
more than before: a failure in the oQh window path sets a process-wide flag that would
also turn off oQ4e's window path.


### Follow-up 2 result

Recorded 2026-12-05. Source: `data/raw/oqh-fusion-fix-window/`, 12 rows per arm, no
reasoning tokens, `server_git_sha` `46a31ded` on stock rows and `6aabc25e` on patched rows.
Decode tok/s, median, `mtp_fixed_depth: 1`:

| arm | code 1K | code 8K | prose 1K | prose 8K |
|---|---|---|---|---|
| oQ4e, stock | 153.1 | 140.8 | 135.3 | 127.2 |
| oQ4e, patched | 152.6 | 141.1 | 135.1 | 126.5 |
| oQ4h-hc8, stock | 134.2 | 128.7 | 118.6 | 109.8 |
| oQ4h-hc8, patched | 145.6 | 138.8 | 128.0 | 119.1 |

- **Measured.** With MTP at depth 1, the patched build decodes oQ4h-hc8 8.5% faster on
  code at 1K, 7.9% on code at 8K, 8.0% on prose at 1K and 8.4% on prose at 8K (from
  unrounded medians). That
  clears the 3% line, so by the reading rule the window path goes upstream with the
  one-token path.
- **Measured.** oQ4e moves by at most 0.6% between builds. That the process-wide fallback
  flag did not trip is **Inferred** from that; no log line records the flag. Acceptance is identical between builds in every round; the round-0
  outlier of the previous follow-up did not recur.
- **Derived.** It closes 53% to 83% of the MTP-on gap to oQ4e (11.4 of 18.9 tok/s on code
  at 1K, 10.1 of 12.1 on code at 8K, 9.4 of 16.7 and 9.3 of 17.4 on prose). With MTP on,
  oQ4h-hc8 now decodes 1.5% to 6.4% slower than oQ4e, against 9% to 14% before.
- **Not established.** End-to-end MTP output identity. The run records keep no completion
  text. The fork's evidence is unit-test bit-identity and a block-level check on real
  weights, neither reproducible from this repository. Acceptance, which depends on the verified tokens, matched in every cell.


## Upstream state

As of 2026-12-05 both paths are one commit, `ffee47d2`, on branch
`perf/qwen4-oqh-routed-decode-upstream` of the `tc3oliver/omlx` fork, rebased onto current
oMLX main with review fixes. The served numbers above were taken on `fc488a1d` and
`6aabc25e`, the same change on 46a31ded; the head `ffee47d2` was re-measured, see the
2026-12-05 head-commit entry under Changes. Both
measured commits stay reachable on the fork as branches `perf/qwen4-oqh-routed-decode` and
`perf/qwen4-oqh-verify-window`. Opened upstream 2026-12-05 as [jundot/omlx#5998](https://github.com/jundot/omlx/pull/5998),
head `ffee47d2`, open at the time of writing. On 2026-12-06 a rebase onto oMLX main `8603909e`, commit
`e731d91e`, was prepared and re-measured (see Changes). It is not yet pushed to the pull request
at the time of writing.

The change lives in the oMLX fork, not here. It goes upstream as a pull request, and this
section records its number and state once one exists.

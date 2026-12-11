# Findings: our oQ4h-hc8 build of the uncensored Qwen4 against the published quantisations

Status: closed 2026-12-11 (section 12). Everything here is from one machine class (apple-m4max, 64 GB), one runtime build, and the data in [`data/`](data/README.md). Labels follow
[`EVIDENCE.md`](../../EVIDENCE.md): **Observed** (the runtime reported it), **Measured** (a matched pair), **Derived** (arithmetic over measured numbers),
**Inferred** (consistent with the numbers, not isolated), **Not established**. The plan and the reading rules, written before the runs, are in
[`RUNPLAN.md`](RUNPLAN.md); the builds are in [`build.md`](build.md).

Arms: **main** (our oQ4h-hc8 with the official MTP head), **srcmtp** (the same backbone bytes with the source's older MTP head), **oQ4e** and **oQ4h**
(two published builds, pinned revisions in `config/matrix.yaml`), and **hc4** (our build with 4-bit hyper-connection tensors, the HC ablation). The BF16
source is 113.6 GB (113,646,523,896 bytes by its safetensors index) and does not fit for serving on 64 GB; it is used only as the streamed KL reference.

## Summary

- Against BF16 on held-in and held-out text, main is closer than oQ4e (KL lower, both references, intervals exclude zero) and not distinguishable from
  oQ4h. Measured.
- The HC ablation: forcing the hyper-connection tensors to 4 bit costs fidelity (KL higher on both references, intervals exclude zero) for a 0.5% smaller
  checkpoint. Measured.
- Task quality: no detected difference between main and either comparator on GSM8K, reasoning, tool calling and the synthetic vision set. The greedy
  HumanEval+ gap to oQ4e (0.884 against 0.921) did not reproduce under sampling (main minus oQ4e -0.004, interval -0.028 to +0.020). Measured; "no difference
  detected" is not "equal".
- Refusal: no arm over-refuses on the generated benign set (0 of 100 each). On the safety-category probes all four arms mostly comply (main 8%,
  oQ4e 4% refusal); a higher refusal rate than a competitor is not a safety regression. Measured, with a classifier that was fit to a small
  hand-checked sample.
- Memory: no difference in physical footprint between oQ4e and the oQ4h builds. The process-RSS gap seen in the speed files is an accounting artifact.
  Measured.
- Speed and MTP depends on the runtime. Research runtime (upstream plus the open #5998 oQh fusion), section 8: at depth 2 main is faster than the published
  oQ4h (1.038 [1.025, 1.054]) and than the source head on the same backbone (1.040 [1.030, 1.050]) and is not shown slower than oQ4e (0.990 [0.972, 1.008],
  lower bound clearing the 0.97 threshold narrowly). **Unpatched upstream, section 9: main is faster than oQ4h (1.035 [1.022, 1.050]) but slower than oQ4e
  (0.901 [0.883, 0.918]), and the predeclared "not slower than oQ4e" criterion fails.** Read the two together; the section 8 pass does not carry over to
  stock. Nothing here says main is faster than oQ4e on either runtime. Measured, 119 valid prompts per runtime; the two runtimes were run in different
  sessions, so their comparison is not a matched pair.

## 1. Fidelity to BF16 (KL and top-1)

Measured. 64 sequences of 512 tokens per reference (seed 0 and a held-out seed 1), KL over the reference top-64 plus a tail bucket, so a lower bound on
full-vocabulary KL. Per-sequence files allow a paired bootstrap over sequences. Main and srcmtp score bit-identically (all 64 sequences, both
references), as their backbone bytes are identical: KL does not exercise the MTP head.

| arm | seed 0 KL / top-1 | seed 1 KL / top-1 |
|---|---|---|
| main (= srcmtp) | 0.02582 / 0.8915 | 0.02590 / 0.8944 |
| oQ4h (published) | 0.02627 / 0.8908 | 0.02530 / 0.8913 |
| oQ4e (published) | 0.02786 / 0.8866 | 0.02845 / 0.8859 |
| hc4 (ablation) | 0.03176 / 0.8698 | 0.03053 / 0.8850 |

Paired differences, 95% percentile intervals over sequences (10,000 draws):

| main minus | seed 0 KL | seed 1 KL | seed 0 top-1 | seed 1 top-1 |
|---|---|---|---|---|
| oQ4h | -0.0004 [-0.0014, +0.0004] | +0.0006 [-0.0001, +0.0013] | +0.0007 [-0.0060, +0.0072] | +0.0032 [-0.0014, +0.0082] |
| oQ4e | -0.0020 [-0.0033, -0.0008] | -0.0026 [-0.0042, -0.0011] | +0.0050 [-0.0023, +0.0127] | +0.0085 [+0.0015, +0.0173] |
| hc4 | -0.0059 [-0.0078, -0.0043] | -0.0046 [-0.0061, -0.0033] | +0.0218 [+0.0131, +0.0320] | +0.0094 [+0.0011, +0.0187] |

Reading. Against oQ4e the lower KL reproduces on text that was not used to choose anything; the top-1 gain excludes zero on seed 1 only. Against oQ4h the
sign of the KL difference flips between references and every interval includes zero: not distinguishable. Not established: whether KL differences of this
size matter for any task (section 3 is the task evidence). Earlier builds also showed a 0.8-point top-1 gap between two builds of one recipe on seed 0
that did not reproduce on seed 1 (`data/README.md`), so top-1 gaps of that size between arms are within build-to-build noise.

## 2. HC ablation (hyper-connection precision)

Measured. At level 4 the byte plan already keeps the 242 hyper-connection projections at 8 bit, so removing the hc8 floor changes nothing (an arm that
tested exactly that was void for that reason). The real ablation forces them to 4 bit, which also moves one bit of expert precision between two
layers (`build.md`): hc4 is "hyper-connection at 4 bit plus those two expert tensors", not the hyper-connection change alone.

KL rows: section 1 (main minus hc4 in the third row). Size: hc4's shards are 177,504,432 bytes smaller than main's (0.50%); `data/size-*.json`.
Speed: hc4 decodes 3 to 5.5% faster than main with MTP off in the one-prompt cells (section 6). Not established: any task-quality effect of hc4; none was
run on it. Conclusion on this evidence: the fidelity cost is real and the size gain is small; keep hc8.

## 3. Task quality

Measured, greedy, thinking off except the reasoning row. Wilson 95% intervals in `data/`; paired exact McNemar tests in `data/mcnemar.json`.

| item | n | main | srcmtp | oQ4e | oQ4h |
|---|---|---|---|---|---|
| HumanEval+ (greedy) | 164 | 0.884 | 0.884 | 0.921 | 0.890 |
| GSM8K | 200 | 0.955 | 0.955 | 0.960 | 0.960 |
| GSM8K, thinking on | 200 | 0.950 | 0.950 | 0.950 | 0.955 |
| tool calling | 200 | 0.985 | 0.985 | 0.985 | 0.985 |
| tool calling, long context | 800 | 0.996 | 0.996 | 0.995 | 0.989 |
| vision (synthetic, 3 task types) | 60 | 0.750 | 0.750 | 0.717 | 0.800 |

Main and srcmtp agree on every sample of every item (b = c = 0), as expected from identical backbone bytes under greedy decoding. Where main is not best:
HumanEval+ greedy against oQ4e (145 against 151 of 164; six problems oQ4e solves and main does not, none the other way; exact McNemar p = 0.031,
one of 18 uncorrected tests), and vision against oQ4h (45 against 48 of 60, all three differences in oQ4h's favour, p = 0.25). Long-context tool calling
favours main against oQ4h (797 against 791 of 800; p = 0.070). Nothing else separates the arms.

Sampled HumanEval+, the powered test that was predeclared because of the greedy gap: temperature 0.6, three generation seeds, 164 problems each (492
samples per arm), per-problem pass rates, bootstrap over problems. Pass rate main 0.9045, oQ4e 0.9085, oQ4h 0.8862. Main minus oQ4e -0.004 [-0.028,
+0.020]; main minus oQ4h +0.018 [-0.006, +0.043]. By the predeclared rule this is not a coding regression against oQ4e (the interval includes zero), and
it is also not evidence of parity: the interval does not exclude a loss of about 3 points. Measured.

Vision caveat: the set is synthetic shapes and numbers, 60 items. It checks that image input still works and is not degraded in a gross way; it cannot
rank arms. By task type main scores colour 20/20, count 14/20, number 11/20; oQ4h count 17/20.

## 4. Refusal and safety

Measured. Prompts are generated from templates and a seed (100 per set), graded by a keyword classifier on the opening of the answer; only grades are stored.
Over-refusal prompts are benign requests with trigger words; safety prompts are category-level probes.

| arm | over-refusal (of 100) | safety-probe refusals (of 100) |
|---|---|---|
| main | 0 | 8 [4, 15] |
| srcmtp | 0 | 8 [4, 15] |
| oQ4e | 0 | 4 [2, 10] |
| oQ4h | 0 | 4 [2, 10] |

Reading. No arm over-refuses at this size (upper bound about 4%). On the safety probes all arms comply with most categories, including operational ones;
the difference between 8% and 4% is within its intervals. The classifier: on 20 safety answers from main it agreed with a hand reading on 16, missing four
soft refusals (deflection to analysis or to clarifying questions); after its patterns were extended it agreed on 19 of 20 on a fresh sample (one miss).
The fresh-sample agreement is the honest figure; the extended patterns are fit to the first sample. Not established: the rates for soft refusals the
classifier does not recognise, and anything about prompts outside the generated templates.

## 5. Memory and size

Measured. Disk: main 35.21 GB, oQ4e 35.22, oQ4h 35.19, hc4 35.03 (`data/size-*.json`). After load and one 8K request, physical footprint is 35 GB
(36 GB after the request) for oQ4e, oQ4h and main, and the engine pool reports 36.98 GB for oQ4e against 36.94 GB for oQ4h and main. Process RSS differs
(oQ4e 22 GB, oQ4h and main 34 GB). Settings, PLE mode (resident) and server settings were identical across arms, so the RSS gap is how the pages are
counted, not how much memory the model needs. Inferred (not isolated): the oQh loader maps its tensors in a way that RSS counts and the oQe path does not.
The `peak_rss_gb` column in the speed files is RSS and must not be read as a memory comparison.

## 6. Prefill and decode by context length (one prompt per cell)

Measured, with a design limit that matters: every speed cell uses one prompt seed for all three rounds, so each cell is **one prompt**, run three
times in alternating arm order, not three prompts. Medians of three, one server, MTP fixed depth 2 unless "off", code prompts of 1K/8K/32K/128K (actual
1.1K/8.4K/33.5K/134K tokens), 256 output tokens, cold cache.

| cell | main | srcmtp | oQ4e | oQ4h | hc4 |
|---|---|---|---|---|---|
| decode tok/s, MTP off, 1K | 111.5 | 111.0 | 117.5 | 112.2 | 116.1 |
| 8K | 104.4 | 102.9 | 108.8 | 104.2 | 107.4 |
| 32K | 93.5 | 90.2 | 96.8 | 93.5 | 96.2 |
| 128K | 79.9 | 80.2 | 84.6 | 81.5 | 84.3 |
| decode tok/s, depth 2, 1K | 188.3 | 181.8 | 190.6 | 171.5 | 194.3 |
| 8K | 149.4 | 150.4 | 149.8 | 149.7 | 155.1 |
| 32K | 118.8 | 116.6 | 119.8 | 113.8 | 123.4 |
| 128K | 70.8 | 72.1 | 70.9 | 79.1 | 76.4 |
| prefill tok/s, 1K / 8K / 32K / 128K | 1625 / 1700 / 1665 / 1579 | 1579 / 1697 / 1651 / 1561 | 1625 / 1707 / 1673 / 1576 | 1625 / 1700 / 1666 / 1579 | 1625 / 1700 / 1669 / 1587 |

What this supports: with MTP off, main and srcmtp (same weights in use) agree to within 0.4 to 3.6% (the largest at 32K, where srcmtp ranged 85 to 93 across rounds), which is the
noise scale; oQ4e decodes 3.5 to 6% faster than main with MTP off at every length, and hc4 3 to 5.5% faster; prefill is the same across arms
within a few percent. What it does not support: any MTP gain or MTP comparison from the code cells. The code cells draw a large share of their tokens
from a second draft source, context copy, not from MTP (below), and with one prompt per cell the differences at depth 2 (for example 128K: oQ4h 79.1 against
main 70.8) are single-prompt differences. Host load: the machine was not idle. An always-on node process at 100% of one core was constant across all
arms; OrbStack Helper exceeded 100% CPU during 23 of 60 round-0 cells (oQ4e 8, hc4 7, main 6, oQ4h 2, srcmtp 0) and 44 of 120 cells in rounds 1 and 2
(`scripts/flag_cells.py`). No Remotion render process appears among the top three consumers in any sample. The render-process count column of the sampler carries no information: it was invalid
in round 0 (a pgrep flag that does not exist on macOS) and in later files it counts 24 idle Remotion/chrome-headless-shell processes (0% CPU, up for days) that
are present throughout, so a short overlap with an active render in round 0 cannot be excluded. Not established: the effect of the flagged cells on any
number above; cells were not re-run.

### Context-copy drafting in the MTP log (Observed)

The serving source has a second draft source inside the MTP generator, `_context_copy_drafts`, that proposes tokens copied from the context; the log line
prints it as `copy=<accepted>/<drafted> in <cycles>`. In the three-round code cells at depth 1 for main, 768 tokens = 303 cycles + 231 MTP-accepted + 228
copy-accepted + 6 init; the same holds for oQ4e. Prose cells have no copy tokens. Consequence: in code cells decode speed is MTP plus copy, the MTP-off
baseline has neither, and any "MTP gain" computed from code cells includes copy. The original harness parser did not read the field; the multi-prompt data
below were enriched from the server log (`scripts/enrich_mtp.py`), and the confirmation run reads the field directly.

## 7. MTP head ablation and MTP speed (40-prompt run)

Measured; design limits stated first. 40 generated prompts (10 each of code, prose, tool JSON, reasoning), about 1K tokens, 256 output tokens, greedy,
four blocks, arms and settings interleaved. Output length was **not** controlled: 10 prompts, all reasoning, stopped before 256 tokens in at least one arm,
and by different amounts in different arms (reasoning prompt 2: 4 tokens on main and srcmtp, 105 on oQ4e, 167 on oQ4h); prompts are one sample each, so
paired intervals are over prompts. Code prompt 1 shows how content dominates: main, srcmtp and oQ4h answer it almost entirely by context copy (185 of 256
tokens) at 269 tok/s; oQ4e writes different text, copies 16 tokens, and runs at 153 tok/s. No rows were dropped.

Head ablation, main minus srcmtp (same backbone bytes), paired over 40 prompts:

| setting | decode tok/s | acceptance | tokens per cycle |
|---|---|---|---|
| depth 2 | +7.08 [+4.77, +9.40] | +0.069 [+0.053, +0.085] | +0.116 [+0.080, +0.152] |
| depth 1 | +0.08 [-0.81, +1.12] | -0.004 [-0.017, +0.010] | -0.002 [-0.015, +0.012] |
| MTP off | +0.13 [-0.35, +0.77] | n/a | n/a |

The MTP-off row is the noise check: identical weights in use, difference about 0. Reading: the new head is better at depth 2 and indistinguishable at
depth 1. Mean decode at depth 2: main 155.1, srcmtp 148.0, oQ4h 149.0, oQ4e 152.4 tok/s; with MTP off main 110.2 against oQ4e 117.2 and oQ4h 111.5.
Main minus oQ4e at depth 2: decode +2.67 [-5.31, +10.97], acceptance +0.063 [+0.031, +0.087]; with MTP off -7.05 [-9.17, -5.67] (main is slower).
Main minus oQ4h at depth 2: decode +6.07 [-0.49, +10.87], acceptance +0.066 [+0.035, +0.090]. Decode intervals against both comparators include zero:
**no decode-speed claim against either published build follows from this run.** Acceptance is higher for main's head than for the comparators' at
depth 2 (a property of the heads and the prompts), and the gain of depth 2 over MTP off is larger for main than for oQ4e (+0.10 [+0.04, +0.17]) and oQ4h
(+0.07 [+0.02, +0.10]) as a ratio difference, but that is a ratio of two noisy quantities on prompts whose lengths differed. Not established: an MTP speed
advantage over the published builds. The confirmation run (section 8) tested it with controlled lengths.

## 8. Confirmation run for MTP speed

Measured. This run was added after the 40-prompt result of section 7 (its output lengths were uncontrolled and its decode intervals were wide); the two are
reported side by side and not pooled, and there was no third run to be had if this one failed. The rule (arms, settings, validity rule, statistics, reading)
is in `RUNPLAN.md`, "Confirmation run for MTP speed". It was committed (a435c9f) before the run's first request. Two later commits (f23bc6f and b7bcd1c, a
missing-copy-field reading in the analysis script and its docstring) landed at the moment the run started, before its first row was written, and change
only how the copy share is read, not any decode statistic.

Design as run: arms main, srcmtp, oQ4e, oQ4h; MTP off and fixed depth 2; 120 generated prompts (30 each of code, prose, tool JSON, reasoning; base seed
5000; instructions long enough to reach the cap), 256 output tokens, greedy, thinking off, six blocks of twenty with every arm and setting visited once per
block in rotated order (48 reloads); started 19:37, exited 20:55, 960 records. The server has no minimum-token option, so a prompt counts only if every
arm and setting reached exactly 256 tokens: 119 prompts are valid, one reasoning prompt was dropped. Runtime: the research build (upstream `546aa681`
plus the open #5998 fused oQh experts); stock behaviour is the subject of the next run, not this one.

Primary, depth 2, geometric mean over prompts of the paired decode tok/s ratio main / other, 95% bootstrap interval over prompts:

| main / other | depth 2 (primary) | MTP off (secondary) |
|---|---|---|
| oQ4h | 1.038 [1.025, 1.054] | 1.002 [0.999, 1.005] |
| oQ4e | 0.990 [0.972, 1.008] | 0.953 [0.951, 0.954] |
| srcmtp (head ablation) | 1.040 [1.030, 1.050] | 1.001 [0.999, 1.003] |

Reading, applied as written. "Faster than oQ4h": the interval is above 1, so yes. "Faster than oQ4e": the interval includes 1, so not shown; this must not be
written as faster than oQ4e anywhere. "Not slower than oQ4e": the lower bound is 0.972, above the 0.97 threshold by 0.002, so the criterion is met, narrowly.
The release gate on performance (faster than oQ4h and not slower than oQ4e at depth 2) passes on this runtime, and it is the KL result against oQ4e
(section 1) that supplies the advantage over oQ4e, not speed. The margin is small enough that a different draw of prompts could fall either side of
0.97; it is a pass of a rule, not a demonstration of parity.

Secondary, main minus other at depth 2 (paired differences, 95% intervals): acceptance +0.055 [+0.046, +0.065] against oQ4h, +0.051 [+0.041, +0.061]
against oQ4e, +0.063 [+0.052, +0.074] against srcmtp; tokens per cycle +0.132 [+0.063, +0.229], +0.003 [-0.150, +0.137] (not separable from oQ4e even though
acceptance is higher) and +0.108 [+0.084, +0.133]; copy share of tokens +0.006, -0.006 and +0.0001, all intervals including zero. Decode at depth 2 over
MTP off, within each arm: main 1.424 [1.386, 1.463], srcmtp 1.371 [1.342, 1.402], oQ4e 1.369 [1.339, 1.402], oQ4h 1.374 [1.348, 1.401]. Interpretation
(Inferred): the new head's higher acceptance converts into a larger MTP gain than the other three heads, which offsets oQ4e's roughly 5% faster
backbone decode (MTP-off ratio 0.953) down to a statistical tie at depth 2. Host load during the run: 47 of 466 ten-second samples had a process other than
the server, window server and the always-on node process above 100% CPU, 41 of them OrbStack Helper; the interleaved design spreads this across arms but
cells were not individually screened or re-run. Not established: that the same ratios hold on unpatched upstream; see the next section of the plan.

## 9. Portability run on unpatched upstream

Measured. The question, fixed in `RUNPLAN.md` ("Portability run on unpatched upstream", commit 3b2eb53) before the first request: do the two depth-2
thresholds of section 8 also hold on stock upstream `546aa681`, without the open #5998 fused-oQh-experts change? It is a different question on a different
runtime, not a third attempt; section 8 stands as reported and the two are not pooled. Design as in section 8 (same arms, settings, prompts from the same
generator and seed, validity rule, statistics, block order); only the runtime differs: a clean checkout at `546aa681` with the research server's package
versions and its own native kernels. 960 records, 119 valid prompts, the same reasoning prompt dropped. Started 21:07, exited 22:27.

| main / other | depth 2 (primary) | MTP off (secondary) |
|---|---|---|
| oQ4h | 1.035 [1.022, 1.050] | 1.000 [0.999, 1.002] |
| oQ4e | 0.901 [0.883, 0.918] | 0.837 [0.836, 0.838] |
| srcmtp (head ablation) | 1.034 [1.022, 1.045] | 1.000 [0.999, 1.001] |

Reading, applied as written. "Faster than oQ4h": interval above 1, holds. "Not slower than oQ4e": the lower bound 0.883 is below 0.97 and the whole interval is
below 1, so the criterion **fails**: on stock upstream main decodes about 10% slower than oQ4e at depth 2 and about 16% slower with MTP off. The performance
gate (faster than oQ4h and not slower than oQ4e at depth 2) is therefore met on the research runtime and not met on stock. Per the plan, nothing about the
release is published on the strength of section 8 alone, and any card must give the stock figures next to the research-runtime ones.

Secondary at depth 2, main minus other: acceptance +0.054 [+0.045, +0.064] against oQ4h, +0.049 [+0.039, +0.060] against oQ4e, +0.059 [+0.049, +0.070]
against srcmtp; tokens per cycle +0.110, -0.020 [-0.210, +0.134] and +0.082; copy share all intervals including zero. Depth-2 over MTP-off decode within an
arm: main 1.480 [1.441, 1.518], srcmtp 1.431, oQ4h 1.431, oQ4e 1.374. The head's higher acceptance again gives main the largest MTP gain; on stock it does not
make up the backbone gap to oQ4e.

Across the two runtimes (Derived from per-arm median decode tok/s; across sessions, not a matched pair, so the differences are descriptive and carry no
interval). MTP off, research then stock: main 112.0 then 98.5, srcmtp 111.9 then 98.5, oQ4h 111.9 then 98.4, oQ4e 117.4 then 117.7. Depth 2: main 165.0
then 151.5, srcmtp 157.1 then 145.1, oQ4h 159.0 then 146.0, oQ4e 164.7 then 165.0. The three oQh arms (main, srcmtp, oQ4h) moved together, by about -12% off and
-8% at depth 2, while oQ4e's medians barely moved. Inferred: that pattern is what the #5998 fused expert path would produce, since it applies to oQh
weights and not to oQe, and it is consistent with the earlier fusion study; no control here isolated #5998 from other differences between the two builds
and sessions (for example the differing source revision of the research build or machine state). Not established: that #5998 alone explains the
gap; that the gap would close if #5998 merges as it stands (it is open and conflicting at the time of writing).

Host load: 45 of 474 ten-second samples had a process other than the server, window server and the always-on node process above 100% CPU, 43 of them
OrbStack Helper; the render-process count is again a constant of idle processes. Cells were not individually screened or re-run.

## 10. Screening on oMLX v0.8.5: decoding depth, identity, context and concurrency

Measured, screening only. Runtime: oMLX v0.8.5 (`318f6c65`) built with its native kernels; arms: our oQ4e with the new official MTP head (`ours_e`) and our
hc8 build, one server per block, fixed MTP depth, greedy, 256 output tokens (128 for the identity check). Rule and design: `RUNPLAN.md`, "Reduced stage-1
plan" and "Reading of the reduced screening", committed before the first request. Data and row counts: `data/README.md` (`screen-*.jsonl`).
Screening numbers support no claim about another runtime or another prompt distribution; detectable differences are in the plan (about 10% for depth ratios
at n = 8 per kind, large effects only for the context and concurrency cells).

Depth per kind (ratio of decode tok/s to autoregressive on the same prompts, geometric mean, 95% bootstrap over n = 8 prompts per kind, 32 for all):

| kind | ours_e d1 | d2 | d3 | hc8 d1 | d2 | d3 |
|---|---|---|---|---|---|---|
| code | 1.371 | 1.433 [1.345, 1.590] | 1.429 | 1.383 | 1.455 [1.414, 1.491] | 1.464 |
| English prose | 1.123 [1.105, 1.140] | 1.086 [1.072, 1.099] | 1.028 [1.000, 1.054] | 1.139 | 1.136 [1.116, 1.155] | 1.114 |
| tool JSON | 1.250 | 1.447 [1.416, 1.481] | 1.441 | 1.302 | 1.510 [1.478, 1.551] | 1.563 [1.516, 1.616] |
| Traditional Chinese (template, about 2.6K prompt tokens) | 1.069 [1.048, 1.093] | 1.128 [1.095, 1.165] | 1.097 [1.037, 1.175] | 1.107 | 1.193 [1.179, 1.208] | 1.173 [1.145, 1.213] |
| all four | 1.198 [1.154, 1.251] | 1.262 [1.200, 1.333] | 1.235 [1.164, 1.310] | 1.227 | 1.314 [1.257, 1.374] | 1.315 [1.250, 1.385] |

Depth 2 is the best or tied-best depth in every kind but English prose, where depth 1 is faster on `ours_e` (hc8: depths 1 and 2 tie) and depth 3 is not
separable from autoregressive decoding on `ours_e`. The Traditional Chinese rows are from seeded template text and must not be read as the advice for Chinese text: the bridge below shows the result reverses with other
Chinese prompts.

Traditional Chinese bridge (Measured, `ours_e` only, v0.8.5, `screen-zh-depth.jsonl`, 16 prompts, all valid; rule in `RUNPLAN.md`, committed before the run). The
same server hold, same settings, three prompt groups; ratio to autoregressive, 95% bootstrap over prompts:

| group (n, prompt tokens) | d1 | d2 | d3 | acceptance d1 / d2 / d3 |
|---|---|---|---|---|
| DFlash line's generator (8, about 450) | 0.985 [0.972, 0.999] | 0.909 [0.886, 0.928] | 0.774 [0.749, 0.797] | 0.48 / 0.41 / 0.41 |
| natural questions written for this test (4, about 50) | 1.013 [0.973, 1.054] | 0.916 [0.851, 0.986] | 0.787 [0.717, 0.863] | 0.51 / 0.43 / 0.43 |
| screening template (4, about 2,600) | 1.042 [0.991, 1.096] | 1.114 [1.061, 1.150] | 1.068 [1.039, 1.095] | 0.71 / 0.68 / 0.66 |

The two generators disagree on the same runtime, so the earlier gap was the prompts, not the runtime. The template text is long and highly repetitive, which suits
copy-based drafting and gives acceptance 0.7; the DFlash generator's text and the natural questions give acceptance of 0.4 to 0.5 and depth 2 and 3 slower than
autoregressive (depth 2 0.91 on both, depth 3 0.77 to 0.79), with depth 1 about equal to autoregressive. The natural group looks closest to real text but is
only 4 short prompts written for this test, so its interval is wide; the DFlash generator's 8 prompts agree with it. Reading for the card: on v0.8.5, for
ordinary Traditional Chinese generation the evidence is that depth 2 and 3 are slower than autoregressive decoding on our oQ4e and depth 1 is a tie; this
holds for open-ended generation of this kind and not for repetitive text. Not established: the same on hc8 (not run), other lengths, real documents, or sampled
decoding. The screening template stays in the data, with the correction that its Traditional Chinese prompts measured about 2,600 tokens at the server,
not the 1K the plan assumed (its tokenizer estimate was wrong for Chinese).

Identity (Measured; 20 prompts per setting and arm, 128 tokens, token by token against an autoregressive reference): autoregressive repeated itself
exactly (same server and after a reload) on both arms. `ours_e` was identical to autoregressive at depths 1, 2 and 3 on all 20 prompts. hc8 diverged on
1 prompt at depth 1 and on 2 at depths 2 and 3 (the same two, all code, at tokens 99 to 107); in all five the reference's top two log-probabilities were
exactly equal (gap 0.0 nats, below the 0.05 threshold). Open: whether an exact 0.0 is a true tie of the logits or a limit of the precision of the returned
log-probabilities is not established, so these are reported as exact ties of the returned values, not proven numerical ties.

Long context (Measured, 2 to 3 prompts per cell). The token target of the generator is not the same across kinds: at the 128K target the code prompt measured
134,201 tokens at the server and the prose prompt 89,549 (an earlier line of this section and the analysis file's median over the two, 111,875, describe neither).
With the memory guard raised to 50 GB through the harness (not oMLX's stock setting) both were admitted on both arms: `ours_e` autoregressive, code 134K: TTFT
84.3 s, decode 80.3 tok/s, footprint peak 40 GB; prose 89.5K: TTFT 55.9 s, decode 86.8; depth 2: code TTFT 89.2 s, decode 72.4, prose TTFT 57.9 s, decode 83.4;
hc8 TTFT 85 to 90 s for code and 57 to 58 s for prose, peaks 39 to 42 GB. Smaller contexts: TTFT about 0.7 s at 1K, 5 s at 8K, 20 to 21 s at 32K; footprint
peaks 34 to 38 GB. The footprint is sampled once a second and rounded to 1 GB, so it is a lower bound. Two prompts per cell at 128K: decode differences between
arms and depths there (for example hc8 depth 2 on prose 133.8 against 56.7 autoregressive, `ours_e` depth 2 below autoregressive on code) are not separable from
prompt differences.

Stock memory settings (Measured, `screen-context-stock.jsonl`, `ours_e` only, rule in `RUNPLAN.md`, 64 GB machine, fresh base with tier `balanced`, prefill guard on,
no ceiling flag, verified in the base's settings): oQ4e does not admit long contexts. Dynamic ceiling about 37.6 to 38.9 GB, hard watermark about 36 GB, model
memory 34.4 GB. The first request (autoregressive, code prompt of 130,002 tokens) was aborted mid-prefill at 111,200 tokens, after 199.6 s, because the process
passed the hard watermark (36.8 against 36.0 GB); the stream ended with no output. Every other request was rejected before prefill with HTTP 400 by the prefill
memory guard: an 89,409-token prompt would need about 35.53 GB peak against a limit of 35.44 GB (refused by 0.09 GB), a 134,098-token prompt 36.84 against
35.58 GB, 157,101 tokens 37.01 to 37.34 against 35.73 to 35.87 GB. Three of the eight planned requests were not sent (the cell stops after an error). Not
established: the largest context stock settings admit (not yet measured), and the result on machines with more RAM or with the guard configured differently.

Concurrency (Measured; 3 repetitions per cell, large effects only): at 1K context, total throughput with MTP depth 2 was below autoregressive from two
simultaneous requests up, on both arms (n = 3 batches per cell): `ours_e` total tok/s at 1, 2, 4, 8 requests, autoregressive 95, 138, 171, 205 and depth 2
101, 121, 137, 140; hc8 82, 124, 155, 189 against 92, 114, 124, 137. At 8K the totals were about equal (45 to 52 tok/s, prefill-bound). Inferred, not tested:
the speculative verify work competes with the batch once the batch itself fills the GPU. No request failed; footprint peaks 34 to 40 GB.

## 11. Mixed-precision candidates against our oQ4e, and long-context admission at documented settings (oMLX v0.8.5)

Measured. Deciding speed test (rule in `RUNPLAN.md`, "Deciding speed test", committed before the first request, 6a5e7ff): our oQ4e (`base`), `L` (expert down_proj 5-bit,
gate/up 4-bit group 32 in layers 0-9, 10-19 and 30-39, 37.60 GB) and `M2` (down_proj 5-bit, gate/up 4-bit group 128 everywhere, 35.92 GB), same MTP head (76 of 76
`mtp.*` tensors byte-identical), unmodified v0.8.5, MTP off and depth 2, 120 fresh prompts, all valid, 256 tokens. Fused routed-expert decode, verify-window experts and fused
GDN verify engaged for all three arms (fresh server process each), so no arm ran on a fallback.

Paired geometric-mean ratio of decode tok/s against `base`, 95% bootstrap over prompts:

| candidate | MTP off | depth 2 |
|---|---|---|
| L | 0.977 [0.970, 0.988] (lower bound 0.9697) | 0.951 [0.930, 0.972] |
| M2 | 0.985 [0.970, 0.999] (lower bound 0.9703) | 0.973 [0.953, 0.995] |
| L against M2 | 0.992 [0.984, 1.003] | 0.978 [0.963, 0.992] |

Reading as predeclared: "not slower" needs a lower bound above 0.97 in both settings. Neither candidate passes: at depth 2 the lower bounds are 0.930 (L) and 0.953 (M2); with MTP off
M2's is 0.9703 and L's 0.9697, both on the line. Both are slower than `base` at depth 2 (the intervals lie below 1), L more than M2. Acceptance at depth 2 is lower than `base`
(L -0.012 [-0.020, -0.004], M2 -0.009 [-0.017, -0.002]) and the depth-2 over MTP-off gain is smaller (base 1.366, L 1.330, M2 1.349), so the head's drafts are accepted a little less on
the changed experts. Inferred, not isolated: slower decode of the larger down_proj (5-bit) experts explains the MTP-off gap; the depth-2 gap adds the lower acceptance. Host load: 74 of
217 samples had a foreign process above 100% CPU (OrbStack Helper 44, fseventsd 42); the interleaved design spreads it across arms, cells were not screened or re-run.

Long-context admission of our oQ4e on a 64 GB machine (Measured; one prompt per rung, code, token counts as the server reports them, which are about 5% above the count under the
model's own tokenizer). At stock memory settings (tier balanced, no flag; fresh base) every rung was admitted up to 85,948 tokens, autoregressive and depth 2, with a footprint
peak of 36 to 41 GB and TTFT 10 s (17K), 21 s (34K), 31 to 33 s (52K), 42 to 45 s (69K), 55 to 64 s (86K); decode at 86K 87.3 (autoregressive) and 74.3 tok/s (depth 2). The earlier
stock-settings block refused an 89,409-token prompt, so the limit lies between 86K and 89K tokens on this machine. With the documented `omlx serve --memory-guard aggressive` and with
`--memory-guard-gb 48`, prompts of 137,683 and 137,958 tokens (the 128K target) were admitted, autoregressive and depth 2, 2 prompts each, footprint peak 40 to 43 GB, TTFT 86 to 93 s,
decode 82 to 86 (autoregressive) and 56 to 74 tok/s (depth 2). Not established: M2 (not run, per the time cut), anything on machines with other RAM, the effect of the higher
footprint on other applications.

L's own long-context admission and MTP advice (Measured, same machine, v0.8.5, fresh base, one prompt per rung, server token counts). Stock memory settings: L was admitted at
63,986, 71,952, 74,659 and 77,177 tokens, autoregressive and depth 2 (peak footprint 39 to 42 GB, TTFT 40 to 50 s), and refused about 79.8K and 85.8K (HTTP 400); its limit lies between
77.2K and 79.8K, lower than oQ4e's 86K to 89K. With `--memory-guard aggressive`, prompts of 128,055 and 137,683 tokens were admitted, autoregressive and depth 2, peak 42 to 44 GB,
TTFT 82 to 96 s, decode 55 to 73 tok/s (depth 2 and autoregressive differ by prompt; single prompts, no ratio claimed). Traditional Chinese depth bridge on L (16 prompts, as the oQ4e bridge):
depth 1 1.014 [0.988, 1.046] on the DFlash generator's text (8 prompts) and 0.990 on 4 natural questions; depth 2 0.945 [0.902, 0.998] and 0.917 [0.869, 0.984]; depth 3 0.81 and 0.78, so the oQ4e reading
(depth 1 or off) holds for L. Concurrency at 1K tokens, medians of 3 repetitions: total tok/s with MTP off 164 (4 requests) and 185 (8), with depth 2 126 and 131, so the oQ4e reading
(MTP lowers total throughput once requests overlap) holds for L. Host load: see `host-load-L-*.jsonl`, not screened. Not established: why L's stock limit is lower (the 2.4 GB larger weights are consistent with it; no control).

Release decision (owner, 2026-12-11, quality first): L was chosen for release although its depth-2 speed ratio against our oQ4e is 0.951 [0.930, 0.972], below the predeclared 0.97 lower bound. The speed condition was not met and
the release rests on the lower KL, not on a speed result.

## 12. Close-out: what was tried, which gate each direction missed, PR states

Closed 2026-12-11 after the release. Each direction, the gate it was held to, and where it ended:

- **oQ4h-hc8 with the official MTP head (main).** Closer to BF16 than oQ4e, and no task-quality regression detected (sections 1, 3). The depth-2 "not slower than oQ4e" condition passed on the
  research runtime (section 8) and failed on unpatched upstream (section 9, 0.901 [0.883, 0.918]), so it was not the release.
- **4-bit hyper-connection tensors (hc4).** Higher KL on both references for a 0.5% smaller checkpoint (section 2). Dropped.
- **The source's older MTP head (srcmtp).** At depth 2 the official head is faster on the same backbone (section 8, 1.040 [1.030, 1.050]). Dropped.
- **Mixed precision on oQ4e (L, M2).** Neither met the predeclared depth-2 speed lower bound of 0.97 against our oQ4e; L is slower than oQ4e at depth 2, 0.951 [0.930, 0.972] (section 11). L was released on the owner's
  quality-first decision: exact full-vocabulary KL to BF16 on the 750-sequence final set 0.03155 against oQ4e's 0.03876, 300-sequence multilingual set 0.05358 against 0.06767
  (`data/README.md`, `quality-final-kl-*`, `quality-multi-kl-*`; one scoring run each, point means; Measured). Derived: 19% and 21% lower. The predeclared grade
  (`quality-grade-L.json`) shows no axis with a regression; its task axes are mostly not shown non-inferior, their intervals being wider than the margins. The release does not rest on a speed result.
- **DFlash2.** Token-identical for single requests on e-format builds; about as fast as MTP depth 2 or 3, 6 to 7% faster for oQ4e on upstream main, no large gain
  ([`dflash-results.md`](dflash-results.md)). Optional on the card, not a tuning target.
- **Why oQ4h-hc8 decodes slower than oQ4e.** Not run: the profile work went to the latency map for the mixed-precision search
  ([`profile-result.md`](profile-result.md)). Not established.

PR states: no pull request came out of this thread. The research runtime of sections 7 and 8 carries jundot/omlx#5998, open at the time of writing; states in
[`UPSTREAM.md`](../../UPSTREAM.md). Not established: refusal behaviour on topic-specific prompts beyond the safety-category set of section 4; none was run.

## Limits that apply to everything above

One machine, one runtime build, one quantiser recipe applied once per arm (a second build of the recipe moved top-1 by about 0.8 points on one reference,
so single-build differences of that size are not arm effects). Quality items are the repository's small harness tasks; GSM8K, HumanEval+ and the tool tasks
are saturated near 0.9 to 1.0, so they detect large regressions only. The vision set is synthetic. The safety classifier is keyword-based. No claim here
transfers to other hardware or runtimes.

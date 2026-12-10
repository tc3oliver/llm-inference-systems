# Findings: our oQ4h-hc8 build of the uncensored Qwen4 against the published quantisations

Status: draft. Everything here is from one machine class (apple-m4max, 64 GB), one runtime build, and the data in [`data/`](data/README.md). Labels follow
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

## Limits that apply to everything above

One machine, one runtime build, one quantiser recipe applied once per arm (a second build of the recipe moved top-1 by about 0.8 points on one reference,
so single-build differences of that size are not arm effects). Quality items are the repository's small harness tasks; GSM8K, HumanEval+ and the tool tasks
are saturated near 0.9 to 1.0, so they detect large regressions only. The vision set is synthetic. The safety classifier is keyword-based. No claim here
transfers to other hardware or runtimes.

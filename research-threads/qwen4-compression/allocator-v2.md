# Allocator v2: can a hardware- and kernel-aware cost model predict the decode speed of the builds we already measured?

**Status (2026-12-07): Closed at the proof-of-concept level. The speed-cost-model backtest fired its kill criterion on the oQe term and scope was restricted to the oQh family; candidate C1 was killed at gate A on tools; Stage 1 and Stage 2 graded (`gdn4` reproduced at about 5 points under round-to-nearest, `gdn5` and `head4` width-only). The rule that remains: a KL and size objective is adequate inside the width-only family, a tools-score term is needed outside it. Nothing from this file is running or queued.**

Written 2026-12-07, before any model was fitted or any prediction made. I had read the per-session decode medians (the
numbers in the tables of `data/speed/` and `data/raw/gdn-*`) to choose the design; no parameter was fitted and no prediction compared
to a measurement before this text was committed. CPU only.

## Why the first allocator was not enough

`tools/optkit/bit_alloc.py` (v1) picks one measured option per component to reach a byte saving at the least summed KL delta. It cannot express
three things the later threads measured: a speed that does not follow bytes (the fused-path rules: a GDN layer whose four input projections
differ in format loses the fused plan; oQe experts decode through a fused routed kernel, oQh experts do not), options that change no stored bytes, and a
decode-time objective at all. v2 is a multi-objective search over size, quality, decode speed and peak memory with kernel eligibility as a hard
rule. Its speed term is the part that can fail, so it is tested first.

## The proof of concept: the speed cost model, backtested

**Model (predeclared).** Time of one decode step of build `b` at context `x`, in byte units:

    T(b, x) = c_x + R(b) + p * U(b) + q * F(b)

- `R(b)` = bytes read per token: the stored bytes of the GDN, attention, router, shared-expert, hyper-connection and `lm_head` tensors in
  full, plus the routed-expert bytes times top_k / experts-per-layer (8/256, or 8/208 for the pruned checkpoint). The PLE table, the token embedding,
  the vision tower and the MTP head are not read at decode with MTP off and count zero (the first two are row gathers). From checkpoint
  headers (`tools/optkit/adapter.py`), so Observed bytes, Derived read share.
- `U(b)` = number of GDN layers whose four input projections do not share bits, group size and mode (read from the checkpoint's per-tensor quantization config; the
  fused-plan condition the `gdn-bits.md` probe observed).
- `F(b)` = 1 if the routed experts are Hadamard-rotated (oQh), else 0 (the checkpoint config carries the oQh marker).
- `c_x`: a fixed per-step cost for context class x (1K, 8K, 32K), the part that does not depend on the build (KV reads, activations, launch). `p` and `q` are in
  byte units per unfused layer and per oQh build.

Five free parameters (c_1k, c_8k, c_32k, p, q). The target is the **ratio of two builds' decode tok/s inside one session**, never an absolute tok/s, because
the same build differs between sessions (the oQ3.5h-hc8 over oQ4h-hc8 ratio is 1.12, 1.07 and 1.11 in three sessions at 1K; the spread of that one ratio is
about 5%, which is the floor under any prediction here). An absolute prediction is the predicted ratio times that session's measured reference tok/s.

**Measurements used (all existing, MTP off, medians of three rounds per cell).** Seven sessions, each a set of builds measured in one matched run:
topk-reduction (oQ4e, oQ4h-hc8, oQ3.5h-hc8), the ple-precision pair (oQ4h-hc8, its PLE2, oQ3.5h-hc8), gate 1 (oQ3.5h-hc8, its PLE2), the REAP gate (pruned P19+PLE2
against the PLE2 control), GDN-uniform on oQ3.5h-hc8 (base, u5, u3), GDN-uniform on PLE2 (base, u5, u3), and GDN-bits on oQ4h-hc8 (the GDN 4-bit, 5-bit and `lm_head` 4-bit arms, and oQ3.5h-hc8). The
six builds the task names are oQ4e, oQ4h-hc8, oQ3.5h-hc8, ple2, ple2-u5 and P19; the other arms are extra held-out checks and are reported separately.

**Backtest (predeclared).** Leave one session out: fit the five parameters by linear least squares on the other sessions' ratio equations
(`r * T(ref) = T(arm)` is linear in the parameters), predict every ratio of the held-out session. Contexts are scored separately. Also reported for scale: the
bytes-only model (p = q = 0, c fitted), to show whether the kernel terms earn their place.

**Kill criterion (predeclared).** The cost model is **dead** and I stop and report why if either holds:
1. in any session, two builds whose measured tok/s differ by more than 3% are predicted in the wrong order;
2. fewer than 90% of the held-out ratio predictions are within 7% of the measured ratio, or any is off by more than 12%.

**If it passes.** Emit the Pareto front over the buildable options (size, predicted KL from the measured one-component arms, predicted decode ratio) and at most two
new candidate recipes not yet built, each with predicted size, KL and speed labelled Derived (KL additivity is Inferred, as in v1, and now partly checked by
the layer-skip result). A candidate is a prediction, not a result.

## Not established by this design

MTP-on speed (accept rate is not in the model; no result here transfers to MTP depth 1); prefill and TTFT; peak memory (the memory term is only the stored size);
quality of any proposed recipe; whether the fit transfers to another machine, runtime revision or model. Seven sessions, one machine, one build of the server per
session group.

## Outcome of the backtest, 2026-12-07: the kill criterion fires, on one term

Data: `data/raw/allocator-v2/` (`features.json` from checkpoint headers and configs, `ratios.jsonl` with 33 in-session ratios from seven sessions, `backtest.json`
with every held-out prediction). Tool: `tools/optkit/cost_model.py`, tests in `tests/test_optkit_cost_model.py`.

**Correction made before anything was graded.** The first run of the code had the ratio equation the wrong way round (`r*T(ref) = T(arm)`, which is the
ratio of times; the text above wrote it that way too, but r is a ratio of tok/s, so it is `r*T(arm) = T(ref)`). It predicted every faster build as slower, which
is obvious from the output; I fixed the equation and added a test that fails on the old direction. The model itself, its features, its parameters and the kill
criterion are unchanged. The wrong-direction predictions are not used anywhere.

**Result against the predeclared criterion (Derived from the backtest, leave-one-session-out).**

| | full model | bytes only (p = q = 0) |
|---|---:|---:|
| held-out ratio predictions | 33 | 33 |
| within 7% of the measured ratio | 31 (94%) | 28 (85%) |
| largest error | +42.6% | -12.9% |
| rank inversions among pairs >3% apart (30 pairs) | 0 | 2 |

Criterion 1 (order) holds for the full model. The first half of criterion 2 holds (94% is at least 90%). The second half, "any off by more than 12%", **fails: two predictions, both
the same build, are off by +39% and +43%**: oQ4e in the top-k session, at 1K and 8K. By the rule written before the run, the cost model is dead as predeclared, and I
stop here and make no Pareto front and no new recipe.

**Why, and what that does and does not mean (Derived; the cause is Inferred from how the fit is posed).** oQ4e is the only build in the data whose routed experts are not Hadamard-rotated
(oQe, which decodes through the fused routed kernel; oQh does not), and the top-k session is the only one that contains it. Holding that session out leaves every training build
oQh, so the oQh term `q` has no data to identify it: the fit returns 2.33 in that fold against 0.74 to 0.78 in every fold that contains oQ4e. The model with `q` fitted
on the session that has oQ4e explains oQ4e's speed by construction, so that is not a test. What the backtest shows is that the kernel-family term cannot be validated
out of sample with the data we have, not that the byte, fused-plan and context terms are wrong.

For the 31 predictions that do not involve oQ4e (Observed measurements, Derived predictions) the full model has median error 1.0%, a maximum of 5.1%, and no rank inversion; the bytes-only
model has median 3.1% and a maximum of 11.4% (it misses the oQ3.5h-hc8 speed-up over oQ4h-hc8 in the ple-pair session by 6% to 11%, and under-credits the fused-plan gain of u5 and u3 by
3% to 4%). So the fused-plan term `U` earns its place (it is identified by several sessions), and the six named builds other than oQ4e are predicted: oQ4h-hc8 (the reference), oQ3.5h-hc8 within 0.2% to 5.1%,
ple2 within 0.9%, ple2-u5 within 1.2%, P19 within 4.5%. This reading is descriptive and is **not** the verdict; the verdict is the criterion as predeclared.

**Noise floor.** The same oQ3.5h-hc8 over oQ4h-hc8 ratio was 1.123, 1.071 and 1.113 at 1K in three sessions (Observed). A 7% tolerance leaves little above that spread, and the
ple-pair session's +2% to +5% residuals sit inside it.

**What would change the verdict (a new measurement, not a rewording).** A second non-oQh build measured in a matched session with an oQh build (for example the oQe and oQh pair at one bit level),
which makes `q` testable out of sample. That is a GPU job, outside this CPU-only task, and needs the owner's decision. Not established: MTP-on speed, prefill, peak memory, and the hyper-connection kernel rule (no build here
carries unfused hyper-connections, so `U` for them is not modelled).

## Deviation after the kill, 2026-12-07: scope restricted to the oQh family (not a pass)

The backtest above **failed** the predeclared criterion. This section is a change of scope decided after seeing that result, recorded so it cannot be read as
a pass. The kill criterion and its verdict stand and are not reworded. A new matched oQ4e / oQ4h-hc8 / oQ3.5h-hc8 decode session was run afterwards (`scripts/allocator-session.sh`; graded under the same rule in the
'second oQ4e session' section below). Until it was in, the oQe term was **unvalidated**; at the time of writing this paragraph no oQe build appeared below.

**What was built (CPU, Derived and Inferred).** `tools/optkit/pareto_front.py` enumerates every build that takes at most one option per component of one of two measured bases (oQ4h-hc8, oQ3.5h-hc8),
and keeps the non-dominated set over size (minimise), mean KL (minimise) and predicted MTP-off decode ratio at 1K (maximise). Options and their measured KL files are in
`data/raw/allocator-v2/oqh-options.json`; the full output is `front-oqh.json` (42 candidates, 26 on the front, 16 of those not built).

- Size: exact bytes, the options change disjoint tensors (**Derived**); a measured build uses its own bytes.
- KL: the base's KL plus the sum of option deltas (**Inferred**: additivity). Where a build exists its measured KL is used. Three checks of additivity against built pairs exist: ple2+u5 on oQ3.5h-hc8 (additive 0.0649, measured 0.0662),
  ple2+u3 (0.0728, measured 0.0736), REAP 19 + ple2 on oQ4h-hc8 (0.0642, measured 0.0590, so additivity over-predicted by 0.005); the layer-skip result also summed within about 6%. The first two are within 0.0013; the third is not.
  The PLE option's KL cost differs by base (ple2: +0.0140 on oQ4h-hc8, +0.0082 on oQ3.5h-hc8), so options are combined within one base and never across.
- Decode: the cost model of the backtest, refitted on every session **without oQ4e** (31 ratios), predicting the ratio over oQ4h-hc8 from bytes read and the number of unfused GDN layers (**Derived**). The model is
  validated only for builds already measured (max 5.1% error leave-one-session-out, 31 of 31 predictions); for an unbuilt combination the prediction extrapolates bytes read linearly and assumes the fused-plan rule.
  It is an MTP-**off** objective. REAP-pruned builds read the same 8 experts per token, so pruning moves size and KL but not predicted decode (consistent with the measured P19 result).

**MTP-on and peak memory, from existing matched sessions only (Observed ratios; null where no matched pair exists).** The MTP-off ranking does not carry over to MTP depth 1, which is how production serves:

| build | MTP-off 1K | MTP-on 1K | MTP-on 8K | notes |
|---|---:|---:|---:|---|
| oQ3.5h-hc8 over oQ4h-hc8 | 1.07 to 1.12 (3 sessions) | 1.00 (0.997 to 1.014) | 0.95 to 1.04 | the lower-bit build gains nothing at MTP-on |
| oQ4h-hc8 + gdn4 | 1.060 | 1.049 | 1.059 | gdn-bits session |
| oQ4h-hc8 + gdn5 | 1.059 | 1.002 | 0.987 | |
| oQ4h-hc8 + head4 | 1.019 | 1.007 | 0.992 | |
| oQ4h-hc8 + ple2 | 1.000 | 1.011 | 0.995 | PLE changes bytes stored, not decode |
| oQ3.5h-hc8 + u5 / u3 (over oQ3.5h-hc8) | 1.024 / 1.028 | 1.096 / 1.093 | 1.074 / 1.076 | the fused plan restored: the MTP-on gain |
| oQ3.5h-hc8 + ple2 + u5 / u3 (over its ple2) | 1.028 / 1.018 | 1.135 / 1.137 | 0.989 / 1.016 | 8K cells disagree with 1K: noisy |
| oQ4h-hc8 + ple3, oQ4h-hc8 + reap19, P19+ple2 | null | null | null | no matched speed pair (ple3, reap19 alone); P19+ple2 cannot serve MTP |

Peak memory: process RSS exists in every session's rows but is comparable only inside a session. Only the ple-pair session has a usable one (oQ4h-hc8 32.3 GB, its PLE2 27.7 GB, oQ3.5h-hc8 30.0 GB, 1K cold, Observed); other
sessions report 0.9 to 8 GB for similar builds (a different measurement condition that was not investigated), so those are null here. The front carries no memory term; stored size is its proxy.

**The two unbuilt candidates (predictions, not results).** Both sit on the front, both use only options that were each measured on oQ4h-hc8, and both pick GDN 4-bit because it is the one option with a measured MTP-on gain at that base.

| candidate | size | mean KL | MTP-off decode over oQ4h-hc8 | MTP-on |
|---|---:|---:|---:|---|
| C1: oQ4h-hc8 + PLE3 + GDN 4-bit | 32.12 GB | 0.0489 (additive, Inferred) | 1.091 (Derived) | null; the GDN 4-bit arm alone measured 1.049 and PLE shows no MTP-on effect, so about 1.05 is Inferred |
| C2: oQ4h-hc8 + PLE2 + GDN 4-bit | 29.56 GB | 0.0586 (additive, Inferred) | 1.091 (Derived) | null, same reading |

Against what exists: C1 is 0.22 GB above the built oQ3.5h-hc8-u5 (31.90 GB, KL 0.0567, MTP-on 1.096) with 14% lower predicted KL and about half its MTP-on gain; C2 fills the gap between the built oQ4h-hc8-ple2 (30.06 GB, KL 0.0422)
and the built oQ3.5h-hc8-ple2-u5 (26.78 GB, KL 0.0662) at an extra 0.016 KL for 0.5 GB and 9% MTP-off decode. C2 is the weaker proposal; I include it because it tests the same two-component additivity on the PLE2 side.

**Cost to verify (estimates from the earlier arms, the build time was not recorded).** Build: re-quantize the GDN input projections of the existing PLE3 and PLE2 checkpoints with `scripts/requant_tensors.py`, round-to-nearest
as the earlier 4-bit arm, CPU only, two checkpoints of about 32 and 30 GB (disk: both fit the 200 GB free-space rule, check before writing). GPU: KL scoring about 1 minute per model plus load; one matched MTP-off and MTP-on speed session of the two
candidates and the oQ4h-hc8 reference, 1K and 8K, three rounds, about 40 minutes by the earlier GDN sessions' own estimate. Not built at the time of writing; the C1 build and its gate A came later (section below), and were killed.

**Not established.** Any speed of an unbuilt build; KL additivity beyond the three pairs above (and the third of them failed); MTP-on speed of any candidate; whether the cost model holds for a layer-uniform GDN plan on the oQ4h-hc8 base (no such arm exists);
anything about oQe builds.

## Candidate C1: build and gate A, predeclared 2026-12-07 before the build

C1 only was approved (oQ4h-hc8 + PLE3 + GDN 4-bit) as a production candidate and skipped C2. Known risks stated up front: `gdn-bits.md` graded the GDN 4-bit arm
negative on its own KL line (0.0446 against the base's 0.0282, 1.58x, against a limit of 1.10x), and the earlier ple2-u5 arm lost tools-task score (0.86 against 0.92).
C1's predicted KL (0.0489) is a prediction (additive, Inferred), not a result.

**Build (CPU).** Base: the existing oQ4h-hc8 + PLE3 checkpoint. `scripts/requant_tensors.py` re-quantizes the GDN projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and
`out_proj` of the 30 GDN layers, the same set as the `gdn4` arm) from the BF16 source to 4-bit group 64, round-to-nearest, as the `gdn4` arm was built. The script asserts every target equals a fresh
quantize and every other tensor equals the base. Expected stored size from the adapter: the base minus the `gdn4` byte delta (about 32.12 GB). Output goes on the data volume next to the base (so untouched
shards hard-link); free space of at least 200 GB is checked before and after.

**Gate A (one GPU job, one server session, cheap).**
1. KL: `tools.quant_kl score` of C1 against the cached BF16 reference on the same 32,704 positions as every other row.
2. Tools task: `evals.run --tasks tools --n 200 --seed 0 --no-thinking` on oQ4h-hc8 first and then on C1, in the same job, thinking off, MTP off, per-model settings applied before the first request (trust_remote_code on). The two
   runs are minutes apart in one session, not interleaved (a limitation: a model reload sits between them).

**Kill criterion (fixed before the build).** C1 is dead and no speed session is run if either holds:
- C1's measured mean KL exceeds the additive prediction by more than 0.01, that is, is above 0.0589;
- the upper bound of C1's 95% Wilson interval on the tools task is below oQ4h-hc8's score on the same task in the same session.

If both pass, gate A is passed, which is **only** permission to run the matched MTP-off and MTP-on speed session (about 40 minutes). It says nothing about speed, vision or long-context quality, and C1 would still
have to clear the release gates the PLE2 candidate was held to. The result of gate A is reported as soon as it is read.

## Outcome of the second oQ4e session, 2026-12-07: the same kill rule, re-graded

The approved matched session ran (`data/raw/allocator-v2/session2/`, three builds, three rounds, arm order rotated, MTP off, 1K and 8K, one server start per arm per round). Ratios over oQ4h-hc8
(Observed): oQ4e 1.147 at 1K and 1.139 at 8K, oQ3.5h-hc8 1.126 and 1.138. The first oQ4e session gave 1.148 and 1.143, so the oQe over oQh gap reproduced to within 0.5%.

Backtest with the 33 earlier ratios plus these 4 (`backtest-with-session2.json`, leave-one-session-out, the kill rule unchanged, Derived):

| | full model | bytes only |
|---|---:|---:|
| held-out ratio predictions | 37 | 37 |
| within 7% of the measured ratio | 37 (100%) | 27 (73%) |
| largest error | 5.1% | 14.7% |
| rank inversions among pairs >3% apart (34 pairs) | 0 | 4 |

**The cost model now passes the predeclared criterion.** The four oQ4e predictions, previously off by +39% and +43%, are now off by -0.6%, +0.2%, -0.3% and +0.7%, because each oQ4e session is held out in turn while the other still
identifies the oQe/oQh term (q is 0.74 to 0.76 in every fold). The bytes-only model still fails (it cannot represent the oQe kernel, 12% to 13% low on oQ4e).

**What this validates and what it does not.** It validates that the term is stable: one oQe build, measured twice, predicts itself across sessions. It is **not** an independent test of the oQe family: both sessions contain the same
single oQe build (oQ4e), taken hours apart under the same conditions, and the term's value was learned from that one build. A second oQe build (for example oQ3.5e, whose hyper-connection floor was handled differently) would be the
independent check. The oQe term therefore moves from "unvalidated" to "reproduced for one build"; the front keeps oQ4e out until a second oQe build tells whether the term is a property of the family or of oQ4e.
The 7% tolerance and 5% session-to-session spread noted earlier still apply: the largest error here (5.1%) is an oQ3.5h-hc8 prediction in the ple-pair session.

## Gate A for C1, 2026-12-07: killed on the tools task

`data/raw/allocator-v2/c1-gate-a/` (one job, one research-server session, thinking off, MTP off; Observed).

| | oQ4h-hc8 | C1 (PLE3 + GDN 4-bit) |
|---|---:|---:|
| mean KL | 0.0282 (recorded) | 0.0473 |
| additive prediction (Inferred) | | 0.0489 |
| tools, n = 200, score (95% Wilson) | 0.950 (0.910 to 0.973) | 0.890 (0.839 to 0.926) |

The KL line passes with room (measured 0.0473 against a kill line of 0.0589; the additive prediction was 0.0016 high). The tools line **fails**: C1's upper bound, 0.926, is below the base's score, 0.950, so by the rule written before the build
the candidate is dead and the speed session is not run. The tools loss of six points is resolved by the interval, not noise, in the sense the predeclared rule defines. It matches the risk recorded up front (the earlier ple2-u5 arm lost tools score, 0.86 against 0.92, and
the GDN 4-bit arm failed its own KL line). The two runs are minutes apart with a model reload between them, not interleaved; a sequential order effect is not excluded but is not a plausible size for six points on n = 200 (not tested).

Not established: whether the tools loss comes from GDN 4-bit, from PLE3 or from their combination (PLE3 alone has no tools score here; the single-option arms were not run on this task); whether MTP-on or long-context quality differs.
The KL additivity prediction held for this pair, which is some support for the front's KL axis (one more built pair, within 0.002) and none for its quality axis: **mean KL did not predict the tools-task loss.**

## Task quality as a constraint: does mean KL predict the tools score? (2026-12-07, CPU, Inferred)

Question from the C1 result: KL predicted C1 well (0.0473 against 0.0489) while its tools score fell six points. Data: every build with a `tools` score on the same task (`evals.run --tasks tools --n 200 --seed 0 --no-thinking`),
10 distinct builds, each n = 200 (`data/raw/allocator-v2/task-quality.json`, spec beside it; `tools/optkit/task_quality.py`). Repeated runs of one build (oQ4h-hc8 three times, oQ3.5h-hc8 four) gave identical scores, so they are one point each, not independent samples (greedy, same seed).

| build | change from its base | n | tools (95% Wilson) | mean KL | tools expected from the KL line | residual |
|---|---|---:|---|---:|---:|---:|
| oQ4e | none (affine experts) | 200 | 0.955 (0.917 to 0.976) | 0.0308 | 0.952 | +0.003 |
| oQ4h-hc8 | none | 200 | 0.950 (0.910 to 0.973) | 0.0282 | 0.954 | -0.004 |
| oQ4h-hc8 + PLE2 | PLE table 2-bit | 200 | 0.950 (0.910 to 0.973) | 0.0422 | 0.944 | +0.006 |
| oQ3.5e | none | 200 | 0.925 (0.880 to 0.954) | 0.0764 | 0.919 | +0.006 |
| oQ3.5h-hc8 | none | 200 | 0.920 (0.874 to 0.950) | 0.0630 | 0.928 | -0.008 |
| oQ3.5h-hc8 + PLE2 | PLE table 2-bit | 200 | 0.920 (0.874 to 0.950) | 0.0712 | 0.922 | -0.002 |
| REAP 19 | 48 of 256 experts pruned per layer | 200 | 0.870 (0.816 to 0.910) | 0.0502 | 0.938 | **-0.068** |
| REAP 19 + PLE2 | pruned plus PLE2 | 200 | 0.880 (0.828 to 0.918) | 0.0590 | 0.931 | **-0.051** |
| oQ3.5h-hc8 + PLE2 + u5 | GDN input projections of 22 layers 3 to 5 bits, round-to-nearest | 200 | 0.860 (0.805 to 0.901) | 0.0662 | 0.926 | **-0.066** |
| C1: oQ4h-hc8 + PLE3 + GDN 4-bit | five GDN projections to 4-bit, round-to-nearest | 200 | 0.890 (0.839 to 0.926) | 0.0473 | 0.940 | **-0.050** |

The "KL line" is an ordinary least squares fit of tools on mean KL over the six rows that changed only bit widths or the PLE table (the first six; slope -0.74 per unit KL, intercept 0.975). Those six sit within 0.8 points of it, well inside their
intervals. The four rows that changed structure (pruned experts, GDN projections re-quantized) are each 5 to 7 points below the line, and each interval excludes the line's value.

**What the data support (Inferred).** For width-only changes, mean KL predicts the tools score closely. It does not for the four structure changes, each of which loses 5 to 7 points beyond what its KL implies.
The grouping into "width-only" and "structure" was made after seeing the scores, so the separation is a description of these ten builds, not a tested rule.

**Does a per-component feature explain the drops better than KL?** Not with this data. Checked by reading the rows (Inferred):
- GDN bits do not: u5 *raised* the GDN input bits (3 to 5) and lost 6.6 points; C1 *lowered* them (8 to 4) and lost 5 points. A monotone bit-width feature cannot give both.
- PLE bits do not: PLE2 changed tools by 0.0 at both bases (0.95 to 0.95, 0.92 to 0.92). PLE3 alone has no tools score.
- `lm_head` bits: no build isolates it (the 4-bit `lm_head` arm has no tools score).
- Total KL does not (above).
What u5 and C1 share is not a width: both re-quantized GDN input projections with round-to-nearest from the BF16 source, where the base used oQ's imatrix-refined rounding, and both left the layers with one new
input format. REAP is a different change and loses a similar amount. So the data allow, and cannot separate, (a) round-to-nearest requantization of GDN projections, (b) the GDN input format change itself, and (c) in_proj versus out_proj (u5 touched only
in_proj, C1 touched in_proj and out_proj). Three explanations for two points on one side and a different mechanism for the other two: **too thin to fit a model**, and I did not fit one.

**Other tasks (Observed, why they do not help).** GSM8K (n = 200) is 0.965 to 0.985 for every build above that has it, including u5 (0.970) and REAP (0.965): no resolvable difference. `tools_long` (n = 100): 0.95 to 1.00 across builds, within about 5 points, unresolved.
Vision (n = 60, interval about +-11 points): 50 of 60 for oQ3.5h-hc8 + PLE2, 44 of 60 for oQ4h-hc8 + PLE2, 42 for REAP 19 + PLE2, 48 for u5. That ordering does not follow KL either, but it is unresolved. Only `tools` separates the structure changes at n = 200.

**Consequence for the allocator.** A mean-KL objective is adequate within the width-only family and misleading outside it. Until the mechanism is known the front should (1) treat any GDN-projection requantization or expert pruning as carrying a tools penalty of about 5 to 7 points
(an observed range, not a model) and (2) refuse to call such a candidate production-ready without a measured tools score. The existing front-oqh candidates that touch GDN or pruning are marked by that rule, not re-scored.

**Cheapest next measurement (proposed, not run).** All builds below exist or take seconds to build with `scripts/requant_tensors.py` (the C1 build took 18 s).
- Stage 1, no builds, one job of about 20 to 25 minutes (the C1 gate A job, KL plus two tools evals with loads, took 9.4 minutes): `tools` n = 200 on the already-built oQ4h-hc8 arms `gdn8rtn` (all GDN projections re-quantized at 8 bits by round-to-nearest, KL 0.0293), `gdn5`, `gdn4` and `head4`,
  with oQ4h-hc8 as the in-session base (0.950). If `gdn8rtn` loses points, round-to-nearest requantization itself is the cause and bit width is not; if it does not but `gdn4` does, width matters; `head4` tests the `lm_head`.
- Stage 2, only if Stage 1 implicates the GDN projections: two arms built from oQ4h-hc8, one with only the four `in_proj` tensors at 4 bits and one with only `out_proj` at 4 bits, `tools` at n = 400 each (seeds 0 and 1) because the expected effect per tensor group is smaller than the 5-point effect of the full set.
  About 10 minutes of GPU per arm. This is the measurement that separates in_proj from out_proj.

## Stage 1 predeclaration, 2026-12-07 (written before any run)

Approved on 2026-12-07 for one GPU job of 25 minutes or less, queued only after the GPU was released (the GPU is lent elsewhere until then). Question: is the tools loss of the structure builds a property of round-to-nearest (RTN) requantization, of the lower GDN width, or neither?

**Arms and setup.** One research-server session, `evals.run --tasks tools --n 200 --seed 0`, thinking off, MTP off, settings applied and read back before the first request, the same recipe as gate A (`scripts/allocator-stage1.sh`). Order: oQ4h-hc8 (base) first, then `gdn8rtn`, `gdn5`, `gdn4`, `head4`, all already built from the base by `scripts/requant_tensors.py`. No build, no KL (their KL is in `gdn-bits.md`: 0.02929, 0.03446, 0.04459, 0.04343; base 0.02820). Greedy decoding on the same 200 cases, so the arms are paired per case. The base is run once, first; a repeat would be identical (greedy), so it would not be a drift check.

**Quantities.** Per arm: score, Wilson 95% interval, and for the pairing the counts b (cases the base passes and the arm fails) and c (the reverse) with an exact two-sided sign test on b against c. "Resolved" means that test has p < 0.05. Line prediction: the six-build width-only fit from the task-quality section (`0.9751 - 0.7393 * KL`), giving `gdn8rtn` 0.953, `gdn5` 0.950, `gdn4` 0.942, `head4` 0.943. Loss means base score minus arm score, in points.

**Reading rules** (applied in this order; none changed after the numbers are read):

1. `gdn8rtn`, **RTN is implicated**: loss of 3 points or more and resolved. The width is 8 bits, so width cannot be the cause; the cause is the RTN build from BF16 instead of oQ's imatrix-refined rounding. Consequence: u5's and C1's tools loss may be the build method, and GDN at fewer bits is reopened with a calibrated quantizer (Stage 2 is then a calibrated 4-bit arm, not the in/out split).
2. `gdn8rtn`, **RTN at 8 bits is not implicated**: loss of 1.5 points or less. Says nothing about RTN at lower widths. Anything between 1.5 and 3 points, or 3 or more and unresolved, is **unresolved** and is not used for either reading.
3. `gdn5` and `gdn4`: an arm **shows the structure signature** if its score is 4 points or more under its line prediction and its Wilson upper bound is below the line prediction (the criterion of the task-quality table, `ci_excludes_line`).
   - Rule 2 holds and `gdn4` shows it: width matters at 4 bits under RTN. This does not separate "RTN at low width" from "low width"; only a calibrated 4-bit arm could, and that is the next step.
   - Rule 2 holds and neither `gdn5` nor `gdn4` shows it: GDN requantization alone is not the cause on oQ4h-hc8. The remaining differences for C1 and u5 are then the PLE bits (C1 used PLE3, u5 used PLE2 on oQ3.5h) and the interaction with a different base; the `untested` PLE3 arm becomes the next measurement. This does not clear u5 itself, which also changed 22 layers' formats.
   - Rule 1 holds: `gdn5` and `gdn4` are read as RTN plus width; the extra loss over `gdn8rtn` is the width term, and I do not apportion it from three points.
4. `head4`: it shows the signature by the same criterion, or it does not. If not, the result is "no evidence of a penalty at n = 200", not "no penalty": a loss under about 5 points is not resolvable here.

**What this cannot show.** Five arms, one seed, one task. n = 200 resolves differences of about 5 points unpaired; the pairing helps by an amount not known in advance. The arms have one build each and RTN here means this script's group-64 RTN, not RTN in general. A positive reading is **Measured** for these builds and **Inferred** as a mechanism. No Stage 1 outcome establishes why a calibrated quantizer would or would not recover the loss. Stage 2 is not run until the outcome is graded and the owner decides.

## Stage 1 result, 2026-12-07

One job, one session, `tools` n = 200 seed 0, MTP off, settings read back (`data/raw/allocator-v2/stage1/`; each eval file is 200 sample rows plus one summary row). Base first. Graded under the rules above, none changed. Pairing is on the same 200 cases: b = base passes and arm fails, c = the reverse; exact two-sided sign test on b against c.

| arm | KL | score | Wilson 95% | loss (points) | b / c | sign p | line prediction | score minus line | upper bound under line |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| oQ4h-hc8 (base) | 0.02820 | 0.950 | 0.910 to 0.973 | | | | 0.954 | | |
| `gdn8rtn` | 0.02929 | 0.940 | 0.898 to 0.965 | 1.0 | 9 / 7 | 0.80 | 0.953 | -1.3 | no |
| `gdn5` | 0.03446 | 0.955 | 0.917 to 0.976 | -0.5 | 8 / 9 | 1.00 | 0.950 | +0.5 | no |
| `gdn4` | 0.04459 | 0.900 | 0.851 to 0.934 | 5.0 | 20 / 10 | 0.099 | 0.942 | -4.2 | **yes** |
| `head4` | 0.04343 | 0.915 | 0.868 to 0.946 | 3.5 | 8 / 1 | 0.039 | 0.943 | -2.8 | no |

**Graded (Measured, one run per arm).**
- Rule 2: `gdn8rtn` loses 1.0 point (under the 1.5 line, p = 0.80). **Round-to-nearest requantization at 8 bits is not implicated**, and this says nothing about lower widths.
- Rule 3: `gdn5` has no loss (0.955, within noise of the base). `gdn4` meets the structure signature as predeclared (4.2 points under its line, upper bound 0.934 below 0.942). By the rule, **width matters at 4 bits under RTN**. The paired test against the base is not resolved (20 against 10, p = 0.099), so this is a signature by the predeclared criterion and not a resolved loss. It does not separate RTN at low width from low width; a calibrated 4-bit arm would.
- Rule 4: `head4` does not meet the signature (2.8 points under line). **No evidence of a `lm_head` penalty at n = 200.** Its paired test against the base is nominally p = 0.039 (8 against 1), one of four comparisons with no correction (0.0125 at Bonferroni), so it is not used. It is a reason to replicate, not a finding.
- Observed: the cases that flip are mostly the same few. Ids 94 and 155 fail in two arms each, 77 in three (`gdn5`, `gdn4`, `head4`), 41 and 75 in two. A small set of borderline cases moves with any perturbation, which is part of why n = 200 cannot resolve 3 to 5 points.

**Does u5 fit? (Derived from the stored files, Inferred as a reading.)** u5 (oQ3.5h-hc8-ple2 base, GDN input projections of 22 layers raised from 3 to 5 bits by RTN) scored 172 of 200 against its control's 184: b = 24, c = 12, p = 0.065. Its own pairing is also unresolved, in the same range as `gdn4`'s. It does not fit the Stage 1 picture as a width effect: `gdn5` on oQ4h-hc8 is clean, so RTN at 5 bits is not harmful there, and u5 moved width up, not down. What differs is the base (3.5-bit, PLE2), the layers and tensors touched (in_proj only, 22 layers, mixed formats made uniform) and chance. Stage 1 does not separate those. **Not established:** that u5's loss is real, and that it comes from the build method.

**Consequence for the allocator.**
- The 5 to 7 point `structure` penalty in the task-quality section holds for REAP, u5 and C1 as measured, but Stage 1 shows GDN requantization is not itself the cause on oQ4h-hc8: 8 bits and 5 bits cost nothing, 4 bits costs about 5 points, borderline. C1's loss (0.890) is consistent with `gdn4`'s (0.900) and so with a 4-bit GDN width term, with PLE3 adding little.
- Proposed relabel (not applied; it is the owner's call): `gdn5` and `gdn8rtn` options on the oQh base have a measured tools score at the line and no longer need `structure`; `gdn4` stays `structure`; u5 stays `structure` on its own evidence; `head4` stays `untested`.
- **Held GDN uniform PR.** Stage 1 does not support "the loss is the build method": RTN at 8 and 5 bits is clean on oQ4h-hc8. It also does not explain u5's loss, which stays a 6-point drop with p = 0.065 on one run. So the hold reason is neither confirmed nor refuted; the PR record should say the loss is not resolved, not that RTN caused it.

**Stage 2, proposed, not run.** The in_proj versus out_proj split is no longer the informative test: `gdn5` is clean and the `gdn4` signature is not resolved. The informative one is replication on new cases: `tools` n = 200 with seed 1, base, `gdn4` and `head4` in one session, about 15 minutes. If `gdn4` loses 3 or more points again with a pooled (n = 400) sign test under 0.05, the 4-bit width term is real, and the next arm would be a calibrated 4-bit GDN build. If not, the 4-bit signature was noise and GDN at 4 bits stays open. Predeclare before queueing.

## Relabel after Stage 1, 2026-12-07

Stage 1 was graded first; this relabel follows from its result and was not predeclared. On the oQh base `gdn5` is relabelled `width-only` in `oqh-options.json` (a `tools_note` records why): its tools score is 0.955 at n = 200 on oQ4h-hc8, at its KL line (**Measured**, one run, n = 200, so a loss under about 5 points is not excluded). `gdn8rtn` (0.940) is the same kind of arm but is a scoring control, not an allocator option, so it has no entry. `gdn4`, `reap19` and `u5` stay `structure`; `ple3` and `head4` stay `untested`. The front was regenerated; see the closing notes for the changed counts.

## Stage 2 predeclaration, 2026-12-07 (written before any run)

Approved on 2026-12-07 for one GPU job of about 15 minutes. Question: is the `gdn4` signature and the nominal `head4` result of Stage 1 reproduced on cases not used before?

**Setup.** `scripts/allocator-stage1.sh` with `SEED=1`, so `tools` n = 200 on 200 cases that do not overlap seed 0's (checked: 0 of 200 identical case specifications). One session, order base, `gdn4`, `head4`, same settings recipe as Stage 1. Output `data/raw/allocator-v2/stage2/`. Pooled analysis: seed 0 and seed 1 cases together (n = 400 per arm), b and c summed, exact two-sided sign test per arm against the base. Two arms are tested, so each pooled test must reach p < 0.025.

**Reading rules** (none changed after the numbers are read):

1. `gdn4` **reproduced**: seed 1 loss of 3 points or more and pooled p < 0.025. The 4-bit GDN width term is then a measured loss under round-to-nearest. Next arm: a calibrated 4-bit GDN build, to separate RTN from width.
2. `gdn4` **not reproduced**: seed 1 loss of 1.5 points or less. The Stage 1 signature is read as noise; GDN at 4 bits stays open and `gdn4` returns to `untested`.
3. Anything else for `gdn4` is **unresolved**, and the label stays `structure`.
4. `head4`: same thresholds. Reproduced means a measured `lm_head` 4-bit penalty; not reproduced means no penalty seen at n = 400; the middle is unresolved. `head4` stays `untested` until reproduced or not.

**What this cannot show.** One more seed of one task. Pooled n = 400 resolves about 3 points under a paired design only if the discordant pairs behave like Stage 1's. It says nothing about the mechanism, and nothing about a calibrated quantizer.

## Stage 2 result, 2026-12-07

One session, `tools` n = 200 on seed 1 (200 cases not used in Stage 1), base first then `gdn4` and `head4`, same recipe (`data/raw/allocator-v2/stage2/`, each eval file 200 sample rows plus one summary). Graded under the rules above, none changed. Pooled = seed 0 and seed 1 cases (n = 400 per arm), b and c summed, exact two-sided sign test, line p < 0.025.

| arm | seed 1 score | seed 1 loss | seed 1 b / c | pooled score | pooled loss | pooled b / c | pooled sign p |
|---|---:|---:|---:|---:|---:|---:|---:|
| oQ4h-hc8 (base) | 0.940 | | | 0.945 | | | |
| `gdn4` | 0.890 | 5.0 | 20 / 10 | 0.895 | 5.0 | 40 / 20 | **0.0135** |
| `head4` | 0.925 | 1.5 | 6 / 3 | 0.920 | 2.5 | 14 / 4 | 0.031 |

**Graded (Measured).**
- Rule 1: **`gdn4` reproduced.** Seed 1 loss is 5.0 points (over the 3-point line) and the pooled test is p = 0.0135 (under 0.025). The seed-1 b / c (20 / 10) is identical to seed 0's, which is a coincidence of counts on different cases, not a repeated run. The 4-bit GDN width term under round-to-nearest is a measured loss of about 5 points. It still does not separate RTN at low width from low width; only a calibrated 4-bit GDN build can, and none is built.
- Rule 4: **`head4` not reproduced.** Seed 1 loss is 1.5 points (at the 1.5 line) and the pooled test is p = 0.031, above 0.025. The pooled loss is 2.5 points, which is the size the KL line already predicts for it (about 1 point) plus noise, and not a resolved extra penalty. Read as "no penalty seen at n = 400", not "no penalty"; a loss near 2 to 3 points is not excluded.

**Labels (relabelled after Stage 2, not predeclared as a label rule).** `gdn4` stays `structure` and now carries a Measured, reproduced reading. `head4` moves from `untested` to `width-only` with a note carrying the pooled numbers.

**What this ends.** The allocator work item stands as: a KL and size objective is adequate within the width-only family; a tools-score term is needed outside it; the one structure component this study isolated is GDN at 4 bits (about 5 points under RTN). Open and not run: a calibrated 4-bit GDN build, which is the only test that can say whether the loss is the width or the rounding; the PLE3 arm alone; and the REAP and u5 mechanisms.

## Closing notes, 2026-12-07

- **Second oQe build: not run, untested.** It was decided on 2026-12-07 not to measure oQ3.5e: production and every candidate are oQh, so the oQe term cannot change what is built. The oQe term stays "reproduced for one build" (oQ4e twice), and oQe builds stay out of the front.
- **C1 checkpoint removed.** The C1 build directory in the data volume's staging area was deleted after gate A killed it. Six of its eight shards were hard links to the PLE3 base, so removing them only unlinked; the base's shards were checked afterwards (all eight present, link count back to 1). The CPU build is reproducible from the recorded command in a few seconds.
- **The front now carries the task-quality finding.** `front-oqh.json` has a `tools_risk` field per candidate: `structure` if it uses any GDN-projection requantization or expert pruning (a measured 5 to 7 point tools loss beyond what KL implies), `untested` if it uses PLE3 or the 4-bit `lm_head` (no tools score), else `width-only`.
  Of the 26 front points, 21 are `structure`, 1 is `untested` and 4 are `width-only`. The four are the base oQ4h-hc8 (35.18 GB, KL 0.0282), oQ4h-hc8 + PLE2 (30.06 GB, 0.0422), the base oQ3.5h-hc8 (31.82 GB, 0.0630) and oQ3.5h-hc8 + PLE2 (26.70 GB, 0.0712), all built and all with a measured tools score
  (0.950, 0.950, 0.920, 0.920). The apparent decode advantage of every other front point comes from a structure change.
  Correction to the count in the earlier section: it said 16 front points were unbuilt; two of those were the two bases themselves, which are built. The correct figure is 14.
- **What the front says now (Derived, Inferred).** The only width-only points on the full front are the four built ones above; every other front point carries a structure change or an untested option. This is a statement about membership of the front computed over all 42 candidates,
  not a front recomputed inside the width-only set. The decode gains available inside the oQh family come from GDN requantization, which the tools data penalises. Whether that penalty is a property of round-to-nearest requantization or of lower GDN width is what the proposed Stage 1 measurement would tell.
- **Front after the relabel (2026-12-07).** Of the 26 front points, 6 are `width-only`, 5 `untested`, 15 `structure`. The two new `width-only` points are oQ4h-hc8 + `gdn5` (34.80 GB, KL 0.0345, modelled MTP-off decode 1.066 of the base; built and tools-scored, 0.955) and oQ4h-hc8 + `gdn5` + PLE2 (29.68 GB, additive KL 0.0485, decode 1.066; **unbuilt**, and its tools score is a composition of two width-only components, not a measurement). The decode figures are the cost model's (Derived), not a speed run of the arm; `gdn-bits.md` holds the measured speed of `gdn5`. The two bases are also marked built.


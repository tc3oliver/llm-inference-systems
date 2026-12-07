# Allocator v2: can a hardware- and kernel-aware cost model predict the decode speed of the builds we already measured?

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
which makes `q` testable out of sample. That is a GPU job, outside this CPU-only task, and needs the lead's decision. Not established: MTP-on speed, prefill, peak memory, and the hyper-connection kernel rule (no build here
carries unfused hyper-connections, so `U` for them is not modelled).

## Deviation after the kill, 2026-12-07: scope restricted to the oQh family (not a pass)

The backtest above **failed** the predeclared criterion. This section is a change of scope the lead decided after seeing that result, recorded so it cannot be read as
a pass. The kill criterion and its verdict stand and are not reworded. A new matched oQ4e / oQ4h-hc8 / oQ3.5h-hc8 decode session is queued
(`scripts/allocator-session.sh`), to make the oQe term testable leave-one-session-out; it will be graded under the same rule. Until it is in, the oQe term is
**unvalidated** and no oQe build appears below.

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
candidates and the oQ4h-hc8 reference, 1K and 8K, three rounds, about 40 minutes by the earlier GDN sessions' own estimate. Not built, not queued, awaiting a decision.

**Not established.** Any speed of an unbuilt build; KL additivity beyond the three pairs above (and the third of them failed); MTP-on speed of any candidate; whether the cost model holds for a layer-uniform GDN plan on the oQ4h-hc8 base (no such arm exists);
anything about oQe builds.

## Candidate C1: build and gate A, predeclared 2026-12-07 before the build

The lead approved C1 only (oQ4h-hc8 + PLE3 + GDN 4-bit) as a production candidate and skipped C2. Known risks stated up front: `gdn-bits.md` graded the GDN 4-bit arm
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

The matched session the lead approved ran (`data/raw/allocator-v2/session2/`, three builds, three rounds, arm order rotated, MTP off, 1K and 8K, one server start per arm per round). Ratios over oQ4h-hc8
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

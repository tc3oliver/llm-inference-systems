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

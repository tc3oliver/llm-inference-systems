# Why did the first DWQ run make oQ4e worse, and does any small setting lower its KL?

**Status (2026-12-07): Closed at this budget 2026-12-07. The cause of the first run's rise was narrowed (stages a to d), blockwise training on synthetic-heavy text cut KL 9.3% in synthetic categories only (stage e), and training on real text gave about 3% on wikitext and 2.2% on the mean (stage f). No run produced a candidate; reopening needs a larger real-text training set and a held-out set with measured per-category noise.**

Written 2026-12-07, **before** any of the analyses below was run. Follows [`dwq.md`](dwq.md): one run (lr 1e-5, batch 1,
layers 2 to 39) was stopped at step 130 with rising loss, and its step-100 student scored 0.0644 held-out mean KL against
the control's 0.0308. The cause was not established. This file tests two candidate causes cheaply and, only if they
point somewhere, runs a small sweep. It does not repeat the long run.

## Stage (a): two cheap checks

**a1. Step size against bf16 spacing (CPU, from the saved step-100 state and the control checkpoint).** Training keeps
float32 masters and casts to bfloat16 in the forward, so a master change smaller than half a bf16 ulp changes nothing the
forward sees, and a change that crosses a rounding boundary moves the value by a whole ulp. Per module (114 modules,
scales and biases separately): the median bf16 ulp of the control's values, the median relative change
`|master - control| / |control|` after 100 steps, and the share of elements whose bf16 value differs from the control's.
Reading: if the typical ulp is above the step size `lr` (1e-5, an Adam step is about `lr` per element), most updates are
invisible to the forward until they accumulate, and the forward sees rounding noise of one ulp per element. That would
make lr 1e-5 and below an unsuitable regime for bf16 scales without a bf16-aware update. Not a pass/fail gate; it decides
whether stage (b) includes a bf16-aware variant (stochastic rounding or a larger lr with the same total movement).

**a2. Parity of the training forward and the served forward (GPU, forward only, about 3 minutes).** The fused Metal
kernels cannot run on CPU, so the served path cannot be compared on CPU. On 4 held-out sequences, compute top-64 KL
against the BF16 reference twice on the unmodified control, once with the fused kernels off (the path training goes
through) and once on (the path `quant_kl score` uses), and the KL between the two paths' own distributions. Predeclared
reading: if the mean KL between the two paths is at least half the control's own mean KL on those sequences
(about 0.015), the mismatch is a prime cause and training through the plain path cannot be trusted; stop and report. If
it is under a tenth (about 0.003), the mismatch is excluded as a cause. In between, it is a contributor, not established
as the cause. a2 needs the GPU and waits for a go-ahead.

## Stage (b): mini-sweep (GPU, at most 60 minutes in all, only after a2 does not stop it)

Layers 30 to 39 only, 40 steps, gradient accumulation 4, learning rates 1e-7, 1e-6 and 3e-6, plus a bf16-aware variant if
a1 points that way. Each setting is scored on a 16-sequence subset of the held-out cache against the control in one
session, one GPU job at a time through the lock and the production pause wrapper. The training cache is the pruned
seed-1 cache of `dwq.md`; the held-out cache is never trained on.

**Kill:** if no setting lowers the subset's mean KL by at least 3% against the control, stop and record the negative.
The subset is 16 sequences, so a 3% change is inside what a different subset might move; a passing setting is a candidate
for a full run, not a result. Only if a setting wins, a full run is proposed here and not run.

## Not established in advance

Whether any setting works at all; whether the layers 30 to 39 subset predicts the 2 to 39 behaviour; whether 40 steps
is enough to move anything.

## Result of a1 (2026-12-07)

Rows: [`data/raw/dwq/bf16-spacing-step100.jsonl`](data/raw/dwq/bf16-spacing-step100.jsonl) (228 rows, Observed from the
saved step-100 state). Medians over the 114 modules, after 100 steps at lr 1e-5:

| tensor | median abs value | median bf16 ulp | median abs move | median relative move | moved under half an ulp | bf16 value changed |
|---|---:|---:|---:|---:|---:|---:|
| scales | 0.00824 | 6.1e-5 | 5.7e-5 | 0.69% | 23% | 77% |
| biases | 0.0608 | 2.4e-4 | 5.7e-5 | 0.09% | 92% | 8.6% |

- **Observed.** The step size (1e-5 per Adam step) is below one bf16 ulp for both tensors (6.1e-5 for scales, 2.4e-4
  for biases), so by the predeclared reading a bf16-aware variant belongs in stage (b). A scale moved by about one ulp in
  100 steps, so the forward sees each scale change as a jump of one rounding unit once the master crosses a boundary.
  Most bias moves (92%) are under half an ulp, so the forward barely saw the biases change.
- **Observed.** The median scale moved 0.69% of its value after 100 steps. This is the size of the change the student
  went through while its loss rose; it does not say the change was harmful in itself.
- **Not established:** that bf16 spacing caused the loss to rise. A step of one ulp per update is rounding noise of a
  fixed size, and the master follows the gradient on average, but no control here separated rounding from the learning
  rate or from the forward mismatch (a2).

## Result of a2 (2026-12-07)

Rows: [`data/raw/dwq/parity-oq4e.jsonl`](data/raw/dwq/parity-oq4e.jsonl) (4 held-out sequences, one per category, the
unmodified control, one GPU job, Measured). Means over the 4 sequences:

| quantity | mean |
|---|---:|
| top-64 KL to BF16, fused path (served) | 0.0319 |
| top-64 KL to BF16, plain path (trained through) | 0.0320 |
| KL(fused \|\| plain), full vocabulary | 0.0190 |
| top-1 agreement, fused vs plain | 0.9173 (prose sequence 0.789) |

Per sequence KL(fused \|\| plain): code 0.0093, tool_json 0.0063, prose 0.0213, wikitext 0.0391.

- **Measured.** The two forward paths of the same weights differ by a KL of 0.019, about 60% of the control's own KL
  to BF16 on these sequences (0.0319). By the predeclared reading (at least half the control's KL, about 0.015), **the
  mismatch is a prime cause, and training through the plain path cannot be trusted as a stand-in for the served
  forward.** Stage (b) is not built, per the stop rule written before the run.
- **Measured, and it limits the reading.** Each path is about equally far from BF16 (0.0319 against 0.0320). The plain
  path is not the worse approximation; it is a different one. A student tuned to match BF16 through the plain path is
  tuned against noise that is not the served noise, so a gain on the plain path need not transfer to the fused path.
- **Not established.** That the mismatch explains why the held-out KL doubled. A path difference of this size can make
  a gain not transfer; it does not by itself say why the fused KL rose by 2.1 times. The KL columns are top-64 plus tail
  (a lower bound on full KL) while the fused-to-plain KL is full vocabulary, so the 60% is a rough ratio, not an exact one.
  Four sequences, one session, no interval.
- **Where the difference comes from is not isolated.** The switch turned off the fused HC and fused attention
  projection and prep kernels together. Which one carries the difference, and whether other kernels the switch does not
  touch also differ, was not measured.

Consequence for DWQ and for any recovery trained through this path: the training forward has to be the served forward
(for example by giving the fused kernels a vjp, or by finding which fused path differs and matching it), before a
learning-rate sweep means anything. This is a build task for the runtime fork, not for this repository.

## Stage (c), predeclared 2026-12-07 before any of it was run

Stage (a2) found that the plain forward training goes through differs from the served forward by KL 0.019. Stage (c)
isolates the kernel and tests an in-repo fix, instead of waiting for a vjp in the runtime fork.

**c1. Isolate the kernel (GPU, forward only).** The same 4 held-out sequences and the unmodified control, through the
lock, four configurations in one session: all fused (served), fused hyper-connection (HC) off only, fused attention off
only, both off (the plain path). Reported per configuration: top-64 KL to BF16 and the full-vocabulary KL(fused || that
configuration). The kernel that carries the difference is the one whose switch alone gives at least two thirds of the
0.019 (0.0127). If neither alone does, the difference is spread over both and that is the reading. A configuration with
KL(fused || it) of 0.005 or more against the served path is flagged as a possible numerical finding (for example
reduced-precision accumulation in the fused kernel), to be written up separately and not graded here.

**c2. Straight-through wrapper (GPU).** At the module level of the kernel(s) c1 names, the forward is
`plain(x) + stop_gradient(fused(x) - plain(x))`: the value is the served value, and the gradient flows through the plain
path, so the fused kernel needs no vjp. Checks, on the same 4 sequences: the wrapped forward's logits against the fused
path, KL below 1e-4 (mean over the 4 sequences; the sum and difference are computed in the activation dtype, so a small
rounding difference is expected and 1e-4 is the allowance); and the extra step time and peak memory on the layers 30 to 39
setup of c3, against the plain path on the same setup. **Kill c3 if the KL is 1e-4 or more**: the wrapper does not give the
served forward. Gradient correctness is not checked beyond a finite, non-zero gradient: the plain path's gradient is used
as the gradient of the fused path, which is an approximation.

**c3. Mini-sweep through the wrapper (GPU, at most 60 minutes in all, one job at a time).** Layers 30 to 39 only (30
modules), 40 optimizer steps of 4 accumulated sequences of 512 tokens (160 training sequences, the first 160 of the shuffled
seed-1 pruned training cache), Adam from zero state, linear warmup over 4 steps then constant. Settings: lr 1e-7, 1e-6,
3e-6, and one bf16-aware variant: lr 1e-6 with stochastic rounding (an unbiased random rounding of the float32 master to
bfloat16 in the forward, instead of round-to-nearest), chosen because a1 showed a step below an ulp is invisible to
round-to-nearest. Scoring: a 16-sequence subset of the held-out cache (4 per category, indices 0 to 3, 16 to 19, 32 to 35,
48 to 51), top-64 plus tail KL on the served (fused) path, the control and every setting in one session, in process.
**Kill:** no setting lowers the subset's mean KL by at least 3% against the control: stop and record. If the projected
time exceeds the 60-minute budget after the first setting, the later settings keep the same step count and are dropped
from the end, and the dropped ones are named. A setting that passes is a candidate for a full run, which is proposed and
not run. Sixteen sequences from one cache is a small subset; a pass is not a result.

Not established in advance: that the straight-through gradient points the right way when the plain and fused forwards
differ by 0.019; that layers 30 to 39 behave like 2 to 39; that 40 steps move anything.

## Result of stage (c) (2026-12-07)

Rows: [`data/raw/dwq/parity-isolate-oq4e.jsonl`](data/raw/dwq/parity-isolate-oq4e.jsonl),
[`data/raw/dwq/sweep-layers30-39.jsonl`](data/raw/dwq/sweep-layers30-39.jsonl). All Measured, one session per file.

**c1, the kernel.** The fused hyper-connection (HC) kernel carries the whole difference. With only fused attention off,
KL(fused || that path) is exactly 0.0 and top-1 agreement 1.0 on all 4 sequences (with no KV cache the attention switch
changes nothing). With only fused HC off it is 0.01898 mean, identical to both off. Against BF16, both paths are equally
far (top-64 KL 0.0319 fused, 0.0320 HC off): the two HC implementations differ by KL 0.019 on the same weights, and this
does not show which one is the more accurate. A "numerically off" finding is not established; a reference HC computed in
float32 would say which implementation deviates. That was not run.

**c2, the straight-through wrapper.** Wrapping the HC module as `plain(x) + stop_gradient(fused(x) - plain(x))`
(combined in float32, cast back) reproduces the served forward **exactly**: KL(fused || wrapped) is 0.0 on all 4
sequences (limit 1e-4, passed). On the layers 30-39 setup one micro-step (512 tokens, forward and backward) took
1.7, 2.2 and 1.5 s on the plain path and 1.5, 1.4 and 1.5 s wrapped, with a peak of 26.2 GiB plain and 26.3 GiB
wrapped (the three timings include warm-up, so these are not rates, and the wrapped path was run second). The wrapper cost no
measurable extra step time or memory here. The gradient is finite and non-zero on both (norms 0.71 plain, 0.78 wrapped).
Not checked: that the plain-path gradient is a good gradient of the fused forward, beyond the loss falling below.

**c3, the mini-sweep** (16-sequence held-out subset, served path, the control scored first in the same session; control
mean KL 0.02957):

| setting | lr | rounding | subset mean KL | change vs control | bf16 values changed | job seconds |
|---|---:|---|---:|---:|---:|---:|
| lr1e-7 | 1e-7 | nearest | 0.02957 | -0.03% | 3e-8 | 470 |
| lr1e-6 | 1e-6 | nearest | 0.02755 | -6.84% | 0.8% | 431 |
| lr3e-6 | 3e-6 | nearest | 0.02689 | -9.08% | 11.2% | 666 |
| sr1e-6 | 1e-6 | stochastic | 0.02688 | -9.12% | 6.5% | 593 |

- **Predeclared kill rule: not triggered.** Three settings lower the subset mean KL by at least 3%. The straight-through
  wrapper is what changed against run r1: there, a stage-(a) forward that differed from the served one went with a rise
  to 2.09 times the control's KL; here, training through the served value lowers KL. That is consistent with the forward
  mismatch being the cause of r1's failure; it is not a controlled test of it, because the layers (30 to 39 against 2 to 39),
  the learning rates, the batch (4 against 1) and the step count differ too. **Inferred, not established.**
- **Not a result yet.** The subset is 16 sequences, mean only (no per-category split was kept), the settings were compared
  on the same sequences they are scored on, and there is no interval. The stochastic-rounding variant matches lr 3e-6 with
  round-to-nearest at a third of the lr, as a1 suggested it might, but with one sequence order and one noise draw the
  difference between the two is not resolved.
- **Paired training evidence.** All four settings saw the same 160 sequences in the same order. The mean loss of the last 5
  steps was 0.02989 at lr 1e-7 (which changes almost nothing) and 0.02736, 0.02742 and 0.02710 at the other three, 8% to 9%
  lower on the same sequences. Each loss is the first sight of its sequence.
- **Time:** about 37 minutes of GPU for the sweep job (control 55 s, settings 431 to 666 s), plus loading and the checks.
  The job did not use the production pause wrapper because production is stopped (hold file in place).
- **Not established:** whether the gain holds on the full held-out set, whether it carries from layers 30-39 to layers 2-39,
  and whether the training mode flag matters: the wrapper parity ran with the model in its loaded (evaluation) mode,
  and the training and scoring forwards ran after the model was set to training mode. A logit comparison between the two
  modes was not made, though the control scored in training mode (0.02957 on the subset) is close to the full-set eval
  mean (0.0308), which is not a test.

**Proposed, not run: a full run.** Layers 2-39 (114 modules) through the wrapper, 861 sequences, lr about 3e-6 with
stochastic rounding or round-to-nearest, held-out KL on the full 64-sequence cache and the Gate 2-4 checks of
[`dwq.md`](dwq.md). The sweep's peak memory on 30 modules was 31 GiB; the r1 run on 114 modules peaked at 38.9 GiB, and the
wrapper added no measurable memory here. Before it, a re-run of the sweep's best setting on a second 16-sequence subset,
and a per-category read, would say whether the 9% is real.

## Stage (d), predeclared 2026-12-07 before anything in it ran: replicate, then a budgeted full run

Why: the stage (c) sweep lowered a 16-sequence subset's KL by 7 to 9%, which is a first sign and not a result. oQ4e decodes
about 14.7% faster than oQ4h-hc8 (allocator v2, 1.147 and 1.139 in two sessions) at a held-out KL of 0.0308 against
0.0282, so a full-set KL gain of about 9% would bring oQ4e level with oQ4h-hc8's KL at the faster decode. Nothing here is
a release claim; a release follows the separate release-gate process.

**d(a). Replicate (about 15 minutes of GPU).** Layers 30 to 39, the same recipe as stage c3 (40 Adam steps of 4 accumulated
512-token sequences from the first 160 of the shuffled seed-1 pruned cache, 4 warm-up steps, through the straight-through
HC wrapper). Two settings: lr 3e-6 with round-to-nearest, and lr 1e-6 with stochastic rounding (a new random draw, so the
stochastic arm is a replicate and not a re-score). Each is scored on subset A (stage c3's: indices 0-3, 16-19, 32-35,
48-51) **and** on a second, disjoint subset B (indices 4-7, 20-23, 36-39, 52-55), the control scored on both first, one
session, with the per-category mean KL for each. In the same GPU job, the parity script runs a third arm: the plain HC path
computed in float32 (inputs and floating HC parameters cast to float32, output cast back, so the residual write before it
stays in the activation dtype), reported as top-64 KL to BF16 for fused, plain-bf16 and plain-fp32 and as KL(fp32 || fused)
and KL(fp32 || plain-bf16) on the same 4 sequences as before. Reading of the fp32 arm: it is a possible serving gain only
if it lowers the KL to BF16 by at least 10% against fused; four sequences cannot confirm it, and that is said with the result.
**Kill:** neither setting is at least 3% below the control's mean KL on subset B. Then (b) is not run.

**d(b). Budgeted full run, only if d(a) holds.** Layers 2 to 39 (114 modules) through the wrapper, lr and rounding of the
setting with the lower subset-B KL in d(a) (ties go to lr 3e-6), 2 accumulated 512-token sequences per optimizer step,
the shuffled seed-1 pruned cache in order, warm-up 4 steps then constant. Every "step" below is an optimizer step (2
sequences). **Step-time check first:** the mean time per 512-token sequence over the first 5 optimizer steps; above 20 s,
stop and report (r1 reached 60 s per sequence under heavy swap, and swap is about 29 GB now). The float32 master weights are saved at steps 100 and
200. At steps 100 and 200 the model is scored in process on the full 64-sequence held-out cache on the served path
(top-64 plus tail KL, per category), after a control score in the same session. **Kill:** step 100 is not at least 3% below
the control's full-set mean KL; or step 200 is worse than step 100. GPU budget 2.5 hours in all; the run stops at step 200
whatever happens, so this is a 400-sequence run, not the 861-sequence plan of `dwq.md`. If it survives, what it shows is a
KL at 400 sequences; the Gates 2 to 4 of `dwq.md` (task evals, a served speed pair, size) apply before any release talk.

Not established in advance: that a 16-sequence subset predicts the 64-sequence set; that layers 30 to 39 predict 2 to 39;
that the plain-path gradient stays useful at 114 modules; that the second subset is not easier or harder than the first.

## Result of d(a) and the float32 HC arm (2026-12-07)

Rows: [`data/raw/dwq/replicate-layers30-39.jsonl`](data/raw/dwq/replicate-layers30-39.jsonl),
[`data/raw/dwq/parity-fp32-oq4e.jsonl`](data/raw/dwq/parity-fp32-oq4e.jsonl). Measured, one session each.

**d(a) holds: both settings are at least 3% below the control on the new subset B.** Mean top-64 plus tail KL, the control
scored first in the same session (control: A 0.02957, B 0.03049):

| setting | A mean KL | A change | B mean KL | B change |
|---|---:|---:|---:|---:|
| lr 3e-6, nearest | 0.02668 | -9.80% | 0.02807 | -7.95% |
| lr 1e-6, stochastic rounding | 0.02684 | -9.24% | 0.02783 | -8.72% |

Per category, change against the control (A / B):

| setting | code | prose | tool_json | wikitext |
|---|---:|---:|---:|---:|
| lr 3e-6 | -5.6% / -9.0% | -15.7% / -18.2% | -31.6% / -24.7% | -4.3% / -1.1% |
| sr 1e-6 | -5.5% / -8.1% | -15.2% / -18.3% | -34.5% / -28.6% | -3.0% / -1.5% |

- **The gain is carried by the synthetic categories.** Code, prose and tool_json are generated from the same seeded
  templates as the training cache (a different seed, so different sequences but the same distribution), and they fall 5% to
  35%. Wikitext, the only real text, falls 1% to 4%, and it has the largest KL, so it weighs most in the mean. A full-set
  gain of about 9% is therefore not implied: the 16-sequence subsets are 4 per category, the full cache 16, and the mean
  weights categories equally. **Not established:** how much of the gain carries to text that does not come from these
  generators.
- The stochastic-rounding setting at a third of the learning rate matches the nearest-rounding one (B: 0.02783 against
  0.02807). The two differ by less than anything the 16-sequence subsets can resolve.
- Replicate, not independent: the same 160 training sequences, the same order and the same layers; the second subset
  is a different set of held-out sequences, and the stochastic arm draws different noise.

**Float32 HC arm (4 sequences).** Mean top-64 KL to BF16: fused 0.03189, plain bf16 0.03199, plain float32 0.03038. The
float32 arm is 4.7% below the fused path, under the predeclared 10%, so it is not a serving gain by that rule (four
sequences could not confirm one in any case). KL(fp32 || fused) is 0.0165 and KL(fp32 || plain bf16) 0.0164, about the
size of the 0.0190 between the two bf16 paths: float32 is not close to either. **Observed:** the HC operation amplifies
rounding differences, and neither bf16 path is the odd one out. Not established: which bf16 path is closer to the
float32 one per sequence beyond these means, or why the amplification is that large.

## Result of d(b), 2026-12-07: stopped by the step-time rule, not trained

Rows: [`data/raw/dwq/full-layers2-39.jsonl`](data/raw/dwq/full-layers2-39.jsonl). Layers 2 to 39 (114 modules) through the
wrapper, lr 1e-6 with stochastic rounding (the lower subset-B KL of d(a)), 2 sequences per optimizer step.

- **Observed: the run aborted itself after optimizer step 4, by the predeclared rule.** Mean time per 512-token sequence over
  the first 5 steps was 33.6 s against the 20 s limit. By step: 11.2 s, 41.9 s, 34.1 s, 43.1 s, 37.8 s. The first step ran
  at about the 10 to 14 s `dwq-feasibility.md` measured for 114 modules; the following four ran three to four times
  slower. No evaluation at step 100 or 200 happened, so **d(b) is neither passed nor failed on KL**: there is no KL for
  layers 2 to 39 through the wrapper.
- **Observed: peak memory 43.07 GiB** (MLX counter), about 4 GiB over r1's 38.94 GiB on the same 114 modules, against the 51 GiB
  limit. The wrapper's extra forward adds memory at this scale, though it added none at 30 modules (26.3 against
  26.2 GiB). Not isolated: whether the 4 GiB is the wrapper or the 2-sequence accumulation.
- **Observed: the machine was swapping.** Swap was about 36.4 of 37.9 GB used at the abort, and other jobs were resident
  (the production-release job and a long-running service among them, by the lock log and the process list). The
  slowdown from step 1 on is the same pattern as in run r1 (13 s then 30 to 90 s). The cause is not established; the same
  untested page-cache-eviction possibility as in `dwq.md` applies.
- **Full-set control, same session (Measured):** mean top-64 plus tail KL 0.030405 (code 0.00730, prose 0.02348, tool_json
  0.01461, wikitext 0.07623), the same control the earlier sessions found within 0.001 (0.03075 through `quant_kl score`).
- **Derived:** at 34 s per sequence, the 400 sequences of the budgeted run would take about 3.8 hours, over the 2.5-hour
  budget; at the 11 s of step 0 they would take about 1.2 hours. The budget decides on whether the swap goes away, not on
  the method.
- **What it would take to rerun:** a window in which the machine is not swapping (the same GPU job, no code change), or a
  smaller swap footprint from other jobs. Nothing about the method failed here.

## Amendment to d(b), 2026-12-07: a candidate gate, added before any d(b) KL exists

Written after the d(b) job had started once and stopped itself at optimizer step 4 on the step-time rule (see "Result of d(b)"
above), so no d(b) KL at step 100 or 200 had been seen when this was written. The run's kill rules are unchanged. This adds a
separate **candidate gate**, which does not stop a run.

oQ4e+DWQ counts as a **production candidate** only if, at the graded checkpoint (the last full 64-sequence evaluation the run
reaches: step 200 if it gets there), **both** hold:

1. the full-set mean KL is at or below oQ4h-hc8's 0.0282 (the published figure, from the earlier held-out score; the in-session
   control is about 0.0304 to 0.0308, so this needs a drop of about 7%); and
2. the wikitext-category KL is at least 3% below the control's, scored in the same session. Wikitext is the one category that
   does not share generators with the training cache, so it is the check that the gain is not in-distribution only.

If the run passes its kill rules and (1) but not (2), the result is recorded as **"lowers in-distribution KL only"**, not as a
candidate. Passing the candidate gate is not a release: Gates 2 to 4 of [`dwq.md`](dwq.md) (task evals, a served speed pair,
size) and the separate release-gate process still apply. For reference, the d(a) replicate's wikitext changes were -1.1% to
-4.3% at 40 steps on 30 modules, so condition 2 is not met by those settings on subset B.

Note, not routed: the float32 HC arm (4 sequences) was 4.7% closer to BF16 than the fused path, under the 10% line set for
routing it as a serving change.

## Stage (e), predeclared 2026-12-07 before it ran: block-wise DWQ, because 114 modules at once do not fit

Why: the machine has 64 GiB, and swap is about 29 of 30 GB used with nothing large of ours resident (the operating system,
the container runtime and the file-event daemon hold about 9 GB). The 114-module run peaks at 43 GiB through the wrapper, so it
pages (d(b), 33.6 s per sequence) and a quiet window would not fix that. The layers 30-39 runs peaked at 26 to 31 GiB and ran at
about 1.5 s per sequence. Block-wise training keeps the trainable state small; it is also how DWQ is usually run.

**Design.** Four blocks of the layers 2 to 39 expert scales and biases, trained one after another in the order 32-39, 22-31,
12-21, 2-11. Each block uses the stage-c wrapper (the served HC forward, gradient through the plain path) and one setting:
lr 1e-6, stochastic rounding, 2 accumulated 512-token sequences per optimizer step, 4 warm-up steps, Adam from zero state for
each block. The values of earlier blocks are trained, rounded once (stochastic rounding, as an export would) and **frozen**
while a later block trains, so the loss of a later block sees the earlier blocks as served. Each block takes its own
consecutive 100 sequences from the shuffled seed-1 pruned cache (400 in all, disjoint across blocks). The gradient of a block
still passes through every layer above it, so the block 2-11 has the deepest backward pass.

**e1. POC, block 2-11 alone, 5 optimizer steps (10 sequences), about 5 minutes after loading.** Kill the whole stage if the
peak MLX memory is over 36 GiB, or the mean time per sequence over optimizer steps 1 to 4 is over 8 s. Step 0 is excluded from
the time because it carries the lazy weight loads (it was 11 s in d(b) against 34 to 43 s afterwards); the 5-step mean is
reported too. Both numbers are Measured on a machine that may be swapping, and they are read as such.

**e2. All four blocks, only if e1 passes.** About 100 sequences (50 optimizer steps) per block, each block with the same two
checks at its step 5 (peak 36 GiB, 8 s per sequence). Then one full 64-sequence held-out score on the served path with
per-category means, against the control scored first in the same session. GPU budget 2.5 hours in all.

**Gates, unchanged from d(b) and the amendment.**
- Kill: the full-set mean KL is not at least 3% below the control's.
- Candidate (needs both): the full-set mean KL is at or below oQ4h-hc8's 0.0282, **and** the wikitext-category KL is at least
  3% below the control's. A pass of the kill rule without the wikitext condition is recorded as "lowers in-distribution KL
  only". Gates 2 to 4 of `dwq.md` and the release-gate process still apply to any candidate.

Not established in advance: that blocks trained one after another compose (a block was tuned against the served forward with
the earlier blocks already changed, which is the intent, but nothing here shows the errors do not accumulate); that 100
sequences per block suffice; that 36 GiB and 8 s are achievable at the block 2-11.

## Result of stage e (2026-12-07): the full-set KL falls 9.3%, in the synthetic categories only

Rows: [`data/raw/dwq/blocks-poc-2-11.jsonl`](data/raw/dwq/blocks-poc-2-11.jsonl),
[`data/raw/dwq/blocks-full.jsonl`](data/raw/dwq/blocks-full.jsonl). Measured, one run, one session for the scores.

**e1, the POC.** Block 2-11 alone, 5 steps: peak 28.63 GiB (limit 36), 5.23 s per sequence over steps 1 to 4 (limit 8; 4.86 over
steps 0 to 4), wrapper parity KL 0.0. Passed.

**e2, all four blocks (400 sequences, 50 optimizer steps each).** Every block passed its step-5 check:

| block | s per sequence, steps 1-4 | peak GiB | block time |
|---|---:|---:|---:|
| 32-39 | 1.94 | 27.50 | 218 s |
| 22-31 | 4.05 | 29.00 | 313 s |
| 12-21 | 3.72 | 29.38 | 355 s |
| 2-11 | 3.19 | 29.94 | 362 s |

The four blocks took about 21 minutes of training; the whole job, with the two full scores, about 23 minutes. Memory stayed under 30
GiB, against 43 GiB for the 114-module run, and no block paged. **Observed.** The 2.5-hour budget was not close.

**Full 64-sequence held-out KL, served path, control scored first in the same session:**

| | mean | code | prose | tool_json | wikitext |
|---|---:|---:|---:|---:|---:|
| oQ4e control | 0.030405 | 0.007304 | 0.023482 | 0.014609 | 0.076227 |
| oQ4e + block-wise DWQ | 0.027584 | 0.006868 | 0.017207 | 0.009270 | 0.076993 |
| change | -9.28% | -6.0% | -26.7% | -36.5% | **+1.0%** |

- **Kill rule: passed.** The mean is 9.28% below the control, over the 3% line.
- **Candidate gate, condition 1: met.** 0.02758 is at or below oQ4h-hc8's 0.0282.
- **Candidate gate, condition 2: not met.** Wikitext, the one category that does not share generators with the training cache,
  is 1.0% *worse* than the control (0.07699 against 0.07623), not 3% better. **By the predeclared reading this is "lowers
  in-distribution KL only", not a production candidate.**
- **Observed.** The mean falls because the synthetic categories fall (prose and tool_json by a quarter to a third), and
  wikitext, which has the largest KL, does not move. At 16 sequences per category, a 1% wikitext change is inside what this
  score can resolve; the statement is that there is no wikitext gain, not that wikitext got worse.
- **Not established:** whether training on real text would carry the gain to wikitext (the training cache's real part is the
  wikitext-2 train split, 225 sequences, a quarter of it); whether more sequences per block would; whether the 0.0282 comparison
  is fair across the two corpora, since oQ4h-hc8's figure and this one are the same held-out cache but from different sessions.
  The oQ4h-hc8 KL gain is on all four categories, this one on three.
- A passing candidate would still need the task evals, a served speed pair and a size check of `dwq.md`; none was run, and the
  checkpoint was not exported (the rounded blocks are saved as masters in a run directory outside the repository).

## Stage (f), predeclared 2026-12-07 before it ran: does DWQ move real text when it is trained on real text?

Stage e lowered the full-set KL by 9.3% but not wikitext (+1.0%). Its training cache was three quarters synthetic. The
question left is whether the real-text category moves at all when the training text is real.

**Setup.** The same block-wise run as stage e (blocks 32-39, 22-31, 12-21, 2-11; lr 1e-6, stochastic rounding, 2 sequences per
optimizer step, 50 steps per block, earlier blocks rounded once and frozen, the straight-through wrapper), with one change:
the 400 training sequences are all wikitext-2 **train** split (fetched at run time, never written to disk, a seed different from
the stage-e cache's), with BF16 top-64 targets built by `quant_kl reference --categories wikitext`. The 32-token overlap check
against the held-out cache is kept, and sequences that share a window are dropped before training (the cache is built
with 420 sequences so 400 remain). Evaluation: the full 64-sequence held-out cache on the served path, per category, the
control scored first in the same session. About 25 minutes of GPU.

**Kill.** The wikitext-category KL is less than 3% below the control's. Then DWQ on this model, at this budget (400 sequences,
lr 1e-6, 4 blocks), does not generalize beyond its training distribution; that is recorded and the line is closed.
This is a statement about this budget, one learning rate and one seed, not about DWQ in general.

**Pass.** The wikitext KL is at least 3% below the control's **and** the full-set mean KL is at or below oQ4h-hc8's 0.0282.
Only then are task evals and a served speed pair discussed (Gates 2 to 4 of `dwq.md`).

The other three categories are reported but not gated: training only on wikitext is not expected to lower them, and a rise
there would be recorded, not read as a failure of the gate.

Not established in advance: that 16 wikitext sequences in the held-out cache resolve a 3% change (the per-category noise is not
known; the stage-e wikitext figure moved 1.0% and the stage-d subset figures 1% to 4%).

## Result of stage f (2026-12-07): trained on real text, wikitext sits on the 3% line and the mean does not move enough

Rows: [`data/raw/dwq/blocks-wiki-only.jsonl`](data/raw/dwq/blocks-wiki-only.jsonl). Measured, one run, one session. Training
cache: 420 wikitext-2 train sequences (seed 2), none dropped by the overlap check, 400 used. Every block passed its step-5 check
(1-4 step seconds 2.9, 5.8, 4.1 and 3.6; peak 27.5 to 29.9 GiB). The job took about 30 minutes.

| | mean | code | prose | tool_json | wikitext |
|---|---:|---:|---:|---:|---:|
| oQ4e control | 0.030405 | 0.007304 | 0.023482 | 0.014609 | 0.076227 |
| trained on wikitext only | 0.029729 | 0.007016 | 0.022391 | 0.015582 | 0.073927 |
| change | -2.22% | -3.9% | -4.6% | **+6.7%** | -3.02% |

Against the predeclared readings:

- **Kill (wikitext less than 3% below control): not triggered, by a hair.** Wikitext is 3.02% below (0.07393 against 0.07623).
  The margin over the line is 0.02 percentage points, inside what 16 held-out wikitext sequences can resolve. This is on the
  line, not a clear pass of it.
- **Pass (wikitext at least 3% below AND full-set mean at or below 0.0282): not met.** The mean is 0.02973, 2.2% below the
  control and 5% above oQ4h-hc8's 0.0282. **It is not a production candidate** and the evals and speed pair of `dwq.md`
  are not run.
- **Observed.** Training on real text moved real text by about the amount the earlier synthetic-heavy run moved it in the
  other direction (stage e: +1.0%). It also helped code and prose (4% to 5%) and made tool_json worse by 6.7%. The
  training text had no tool JSON. Nothing here shows why tool_json rose; a possible reading, that the update drifts on text
  unlike the training text, was not tested.
- **Comparing the two runs (Inferred).** Stage e (synthetic-heavy: -9.3% mean, wikitext +1.0%) and stage f (wikitext only:
  -2.2% mean, wikitext -3.0%) both fit a reading in which the tuning helps the text it was trained on and little else at 400
  sequences, lr 1e-6 and 4 blocks. The two runs differ in training text, seed and sequence order, and each has one run, so this
  is a reading of two points and not a controlled comparison.
- **What this does not say.** It does not show that DWQ cannot generalize: the budget was 400 sequences, one learning rate,
  one seed. A larger real-text training set was not tried. Within this budget, the real-text gain is about 3% at the
  noise floor, and the held-out set cannot distinguish 3% from 2% or 4% on wikitext.

Both stage-e and stage-f outcomes together: no run of this line produced a candidate. The line is closed at this budget; any
reopening would need a larger real-text training set and a held-out set whose per-category noise is measured.


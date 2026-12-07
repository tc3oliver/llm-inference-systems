# Why did the first DWQ run make oQ4e worse, and does any small setting lower its KL?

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
as the cause. a2 needs the GPU and waits for the lead's go-ahead.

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


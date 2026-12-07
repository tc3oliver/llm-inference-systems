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

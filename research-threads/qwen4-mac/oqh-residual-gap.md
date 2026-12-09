# What is left of the oQ4h-hc8 decode gap after the fused routed path?

**Status (2026-12-09): closed without an explanation of the gap. The shared-expert fold gained 0.6% and 0.0%, E2 was invalid by its own check, and the top-k fold (candidate 1) gained 1.1% to 1.5% on oQ4h-hc8 ([`oqh-topk-fold.md`](oqh-topk-fold.md)), all under the bar. The 'next step' wordings below are as written when each section was recorded. On the staged build oQ4e decodes faster than oQ4h-hc8 (4.3% and 3.9% at 1K and 8K with MTP off, 6.9% at 8K with MTP depth 1; 2.9% at 1K with depth 1, no difference at 3%, six-round rerun) and is the checkpoint carried forward ([`oqh-vs-oqe-staged-build.md`](oqh-vs-oqe-staged-build.md)); no fold is queued.**

Design, no runs yet. Written 2026-12-05 from the code of the oMLX fork (upstream main
`020e17c5` plus the pull request commit `ffee47d2`, [#5998](https://github.com/jundot/omlx/pull/5998))
and from tables already in `data/`. Nothing here was run for this note.

## The gap, restated

With MTP off, the patched build leaves oQ4h-hc8 slower than oQ4e at every length
(`oqh-fusion-fix.md`, medians, tok/s converted to ms per step):

| length | oQ4e, stock | oQ4h-hc8, patched | gap |
|---|---|---|---|
| 1K | 8.475 ms | 8.905 ms | 0.430 ms |
| 8K | 9.434 ms | 9.852 ms | 0.418 ms |
| 32K | 9.588 ms | 10.020 ms | 0.432 ms |

- **Derived.** The gap is 0.42 to 0.43 ms per step at all three lengths: 10.5 to 10.8 us per
  MoE layer if it sits in the 40 MoE blocks, 4.4% to 5.1% of the step. It does not grow with
  context, so attention and the KV path are not where it is.
- **Derived.** The earlier control (`decode-fusion-control.md`) compared the *composed* paths:
  oQ4e with fusion off against oQ4h-hc8, 103.5 vs 100.6 tok/s at 1K, 94.9 vs 92.7 at 8K,
  92.3 vs 91.4 at 32K. That is 0.21 to 0.28 ms at 1K, about 0.24 ms at 8K and 0.11 ms at 32K.
  The 2.9 tok/s the control left unexplained at 1K is this composed-versus-composed gap. The
  fused-versus-fused gap (0.43 ms) is larger, so at least part of it is structural
  differences between the two fused paths and not the oQh format. That the two parts add is
  **Inferred**: the patched oQh path runs different kernels from the composed one.

## 1. What still differs per decode step

All of this is read from the fork source and the checkpoint configs, not observed in a
profile. The expert-block launch counts are **Inferred** until a trace confirms them.

### Launch structure of one MoE block

oQ4e, fused path (`qwen35_moe_routed_decode.py`, the stock plan):

1. router gemv, 2. gate+up with SwiGLU, the shared expert, the shared-expert gate and the
softmax/top-k folded in, 3. down with the shared expert and the combine folded in.
Three launches.

oQ4h-hc8 after #5998 (`_build_oqh_plan`, `fold=False`, no top-k kernel):

1. shared expert: gate_proj, up_proj, SwiGLU, down_proj (4 launches) and the shared-expert
   gate (1), composed, because the paired launch reads the rotated input and the shared
   expert the plain one;
2. router gemv;
3. softmax/top-k as its own launch (`softmax_topk_row`), since the oQh plan has no folded
   top-k kernel;
4. input rotation (`fast.rotate`);
5. paired gate/up kernel;
6. `act_split_had` (SwiGLU plus the down rotation);
7. down with the combine.

Eleven launches against three: eight more per block, 320 per step (Inferred).

### Does #5998 fold the shared expert?

No, on either path (read from `git diff 020e17c5 ffee47d2`).
- **One-token decode.** `_build_oqh_plan` returns `fold=False`, so `patched_call` runs
  `self["shared_expert"](x)` and `self["shared_expert_gate"](x)` as composed launches before
  the routed ones, and the combine launch takes their outputs.
- **Verify window.** `_oqh_window` runs the shared expert and its gate per row with the
  row-exact linears (`row_exact_linears`, `row_exact_linear`), then one down-and-combine
  launch over all rows. The oQh window path is also gated by `plan.oqh.shared_ok`, which is
  true only when the shared expert has a foldable affine format.
- The shared expert in oQh checkpoints is plain affine (8-bit, group 128); the Hadamard
  rotation covers routed experts only, so the same fold the oQ4e plan uses (`_shared_formats`)
  applies to it unchanged. This is why it is the first candidate and E1's arm B mimics it.
- **Launch counts.** On stock, oQh falls back to the composed block, about 14 launches per
  layer against 3 (Inferred, estimated from code by the survey, not traced); after #5998 about 11.
  The fix removed about 3 of them and the commit-per-launch effect of binding the whole
  stacked expert array, and left the 8 above.

### Item by item

**Shared expert path.** Same weights in both checkpoints (8-bit, group 128, gate 8-bit
group 64: `config.json` of each), so the bytes read are equal. The difference is how it is
run: folded into the two routed launches (oQ4e) against five serial small launches (oQh).
This is 5 of the 8 extra launches.

**Hadamard input rotation.** A standalone `fast.rotate` launch. The fusion that hides it
elsewhere (`runtime.py`, `_DualNorm`) rebases an `nn.RMSNorm` that feeds the oQh readers;
Qwen4's MLP input comes out of the hyper-connection module, not an RMSNorm, so nothing
leaves a rotated copy for it. That no producer does so is **Inferred** from the code.
The second rotation (before down) is not a separate launch: `act_split_had` does SwiGLU and
the rotation together. One launch extra, not two.

**Down-projection bits.** In `Qwen4-35B-A3B-oQ4h-hc8-mtp`, down is 5-bit in 29 of 40 layers
and 4-bit in 11; gate and up are 4-bit everywhere; all routed tensors are group 128
(`omlx_oqh` block of its `config.json`). oQ4e is 4-bit group 64 throughout.
- **Derived.** Bytes read per token per layer, 8 experts of 2048 x 512, codes plus bf16
  scale and bias per group: oQ4e 14.16 MB; oQ4h with 5-bit down 14.42 MB (+1.8%); oQ4h with
  4-bit down 13.37 MB (-5.6%). Weighted over the 29 and 11 layers, oQh reads 565.2 MB
  against oQ4e's 566.2 MB: the same within 0.2%. The 5-bit down adds 1.05 MB per layer
  (30.4 MB per step), and group 128 takes back as much on gate and up.
- **Derived.** Even charging the 30.4 MB to the step at 410 to 546 GB/s (the Mac Studio
  range, not measured here) gives 56 to 74 us per step, 13% to 17% of the gap. That is an
  upper bound on the 5-bit effect in bytes; the netted bytes are zero.
- **Inferred.** Decode is not byte-bound. Routed experts at about 14 MB per layer take about
  35 us at 400 GB/s, a sixth of the 212 us each layer takes (8.475 ms / 40). Time per step
  then follows launch count and dependency more than bytes.
- **Not established.** Whether the 5-bit `qmv_fast` instantiation runs at the same bytes per
  second as the 4-bit one. 5-bit codes do not pack on byte boundaries the way 4-bit ones do.

**Per-group scale loads.** Group 128 halves the scale and bias loads and bytes relative to
oQ4e's group 64 (0.531 against 0.563 bytes per weight at 4 bits; **Derived** arithmetic).
This favours oQh. Nothing in the data suggests it costs time.

**What the expert microbench does and does not show.** `data/profile/expert-microbench.jsonl`
times a composed `switch_mlp` call with `mx.eval` inside the timer, layers 1, 2 and 20
(layer 0 is a warm-up outlier in both models):

| model | layers 1/2/20 median us | down bits |
|---|---|---|
| oQ4e | 176.4, 175.3, 174.2 | 4 |
| oQ4h-hc8 | 186.6, 189.3, 188.0 | 4, 5, 5 |
| oQ3.5h-hc8 (ungrouped oQh) | 183.4, 167.5, 167.1 | 4, 4, 4 |

- **Derived.** oQ4h-hc8 is 12.7 us above oQ4e on average (188.0 vs 175.3), which times 40
  layers is 0.5 ms, about the fused-versus-fused gap.
- **Derived.** In oQ4h-hc8, 5-bit down layers (189.3, 188.0) are 1.4 to 2.7 us above the one
  4-bit down layer (186.6). The p10 to p90 spread of each row is 25 to 35 us, so this is a
  single comparison inside the noise.
- **Derived.** The profiler's eval round-trip floor is 172 us (oQ4e run) and 195 us (oQ4h
  run) (`data/profile/*.json`, `overhead`). The microbench medians sit at that floor. The
  microbench therefore measures a synchronized call, not a kernel, and it cannot resolve a
  10 us kernel difference. The two floors also differ by 23 us between runs, more than the
  12.7 us being explained.
- **Derived.** oQ3.5h-hc8, which also rotates but uses the ungrouped paired kernel, is 7 to 8
  us *below* oQ4e on layers 2 and 20 (167.3 vs 174.7 us). So the rotation by itself is not slower than affine in isolation.
- **Not established.** That the microbench's 12.7 us is a real expert-kernel cost. It also
  ran the composed path, which the fused path no longer uses for decode.

### Ranked estimate of the 0.43 ms

| term | per step | label |
|---|---|---|
| Launch count and serial dependency, 8 extra launches per block | up to the whole 0.43 ms; 1.3 us per launch if it were all of it | Inferred |
| of which the composed shared expert (5 launches) | the largest share by count | Inferred |
| of which separate top-k, rotation, `act_split_had` (1 each) | 3 of the 8 | Inferred |
| Bytes (5-bit down net of group 128) | 0 netted; at most 0.06 to 0.07 ms if only the 5-bit were counted | Derived bytes, Inferred time |
| Scale loads | favours oQh, no cost found | Derived |
| Pair kernel or `qmv` efficiency at 5-bit | unknown | Not established |

Two things limit this. No per-launch cost has been measured on this machine, so 1.3 us is
only the quotient. And the stock-to-patched gain (23 us per layer for removing about 3 to 5
launches and three command-buffer commits) cannot give a per-launch cost, because the fork's
own comment says each launch that binds the whole stacked expert array ends a command
buffer (about 10 to 20 us); the fused kernels bind a one-expert view and avoid that.

**Biggest remaining term (candidate):** the unfolded shared expert and top-k, that is the
launch and dependency chain around the routed kernels. It is the term with the most launches
and the only structural difference the oQh format does not require: the shared expert is
oQ-format-independent, so the same fold the oQ4e plan has could apply to oQh.

## 2. Experiments

Both aim at the biggest term. The first needs no change to oMLX.

### E1. Fold ablation on oQ4e (the cheap one)

**Question.** Is the oQh residual what oQ4e loses when it is given oQh's unfolded structure?

**Method.** One server build, oQ4e only, with a hook like `scripts/no-routed-decode/sitecustomize.py`
(outside the repositories, on `PYTHONPATH` at launch, as `fusion-control.sh` does). It edits
nothing in oMLX; it patches the plan builder at import. The unfolded oQ4e plan is the stock
affine plan with the shared expert left composed, which `_build_plan` already produces when
`_shared_formats` returns None.

| arm | what runs |
|---|---|
| A, fused | stock oQ4e: 3 launches per block |
| B, shared unfolded | `_shared_formats` forced to None: shared expert composed (+5 launches) |
| C, B plus top-k unfolded | also `_topk_folds` forced False: separate `softmax_topk_row` (+1 launch) |

oQh patched (`ffee47d2`) runs as an unchanged control in the same sessions. Workload and
settings as `config/04-model-pair-grid.yaml` (1K/8K/32K, cold, MTP off, offload off,
thinking off), three rounds, arm order rotated each round, arm written into `model_revision`.

**Reading rule.** The target is 0.43 ms per step (the gap above), and the metric is C minus A
in ms per step by median, at 1K and 8K.
- C-A at least 0.29 ms (two thirds): the unfolded shared expert and top-k chain explain the
  residual. Next step is a folded shared expert in the oQh plan, in the fork.
- C-A at most 0.14 ms (a third): the chain is not the cause. Go to E2.
- In between: report both terms as partial, with B-A alone separating shared from top-k.
- The oQh control moves by more than 3% between sessions: the sessions are not comparable
  and the run does not answer the question.
- Caveat to write with the result: C removes two structural differences, not the oQh kernel
  differences, so even a pass leaves C slower or faster than oQh patched by whatever the
  format costs. C against patched oQh is the remainder and is reported as such.

### E2. Chained-graph kernel timing of the oQh block (the isolating one)

**Question.** Is the format (5-bit down, rotation launch, `act_split_had`) a separate term,
and how large, once the sync floor is removed?

**Method.** In the fork, outside the server. Build one layer's grouped oQh block from random
codes (kernel time does not depend on values; the shapes and bits are what matter, so no
checkpoint load is needed beyond the shapes). Time a chain of N = 400 block calls whose
outputs feed the next call's input, with one `mx.eval` at the end, so the per-call number is
GPU-side and the 172 to 195 us floor is paid once. Arms, each its own chain:

| arm | down | rotation launch | `act_split_had` |
|---|---|---|---|
| 4-bit down, full path | 4 | yes | yes |
| 5-bit down, full path | 5 | yes | yes |
| 5-bit down, no rotation launch | 5 | skipped (output is wrong, timing only) | yes |
| 5-bit down, SwiGLU only | 5 | yes | replaced by an elementwise SwiGLU of equal size |

Add oQ4e's fused path and the oQh path with the composed shared expert in the same harness,
so the launch chain is measured with the same method.

**Reading rule.** Per-call time in us, median of five chains, spread reported.
- 5-bit minus 4-bit at least 1.5 us per call: down bits are a term, about 0.04 ms times the
  29 layers; below 0.5 us, not a term.
- Rotation-skipped minus full: that is the rotation launch's cost; likewise for
  `act_split_had`.
- The sum of the measured terms (format arms plus the shared-expert chain against the folded
  one) must come to at least 80% of 10.7 us per layer. If not, the residual is not in the
  expert block, and the next move is a launch-level capture of a served step.
- Chain-to-chain spread over 0.5 us per call: the method cannot see these terms, and E1 is
  the only readable result.

## Predeclaration: the shared-expert fold, matched run

Written 2026-12-05, before any run of the fold build. Fork commit `ef61171b` (branch
`perf/qwen4-oqh-shared-fold`, one commit on `ffee47d2`) folds the affine shared expert and
its gate into the grouped oQh launches, for one-token decode and for verify windows. Its
tests assert bit-identity with the composed block on synthetic layers (an implementation
check, not a measurement). The fold removes 3 of the 8 extra launches counted above
(Inferred); the separate top-k, the rotation and `act_split_had` launches stay.

**Arms.** Three server builds on the same machine: stock `020e17c5`, `ffee47d2` (#5998) and
`ef61171b` (fold). Models: oQ4h-hc8 and oQ4e on every build. The build goes into
`model_revision` and `server_git_sha` names the commit, as in the earlier build pairs.

**Settings.** Two runs, three rounds each, build order rotated every round so each build
sees every stretch of machine time:
- MTP off: `config/04-model-pair-grid.yaml` (1K/8K/32K, cold, offload off, thinking off).
- MTP depth 1: `config/05-mtp1-build-pair.yaml` (code and prose at 1K/8K, warm,
  `mtp_fixed_depth: 1`).

**Primary metric.** oQ4h-hc8 decode tok/s, fold build against `ffee47d2`, median per cell,
converted to ms per step. The oQ4e rows are the controls; stock is the reference for how
much of the original gap each build has closed.

**Reading rule** (MTP off, the gap being 0.43 ms per step as above):
- Fold gains at least 0.29 ms per step (two thirds of the gap) at both 1K and 8K: the
  unfolded shared expert is the main residual. Next: the top-k and rotation launches.
- Fold gains 0.14 ms or less at either length: the shared-expert chain is not the main
  residual, and E2 (chained-graph timing) is next.
- Anything between: report both as partial.
- MTP depth 1: fold at least 3% faster than `ffee47d2` on code and prose at 1K means the
  window fold also helps; under that, the fold's gain is an MTP-off gain.
- oQ4e moves by more than 3% between any two builds: the build switch disturbs a format it
  should not touch, and the run does not answer the question.
- The oQ4h-hc8 output token counts match across the three builds in every pair. Text
  identity on the real checkpoint is checked in process before the run, not
  by this one.

**Not claimed in advance.** That the fold closes the whole gap; the three launches it removes
are a share of eight. A gain below the reading rule's lower line is still a result and goes
upstream only if it clears the speed bar `oqh-fusion-fix.md` used (5% at 1K and 8K, MTP off).

## Result: the shared-expert fold, matched run

Recorded 2026-12-05 against the predeclaration above. Source: `data/raw/oqh-shared-fold/`,
`sf04-*` (`config/04`, MTP off, 9 rows per arm) and `sf05-*` (`config/05`, MTP depth 1, 12
rows per arm), six arms of three builds on oQ4h-hc8 and oQ4e, 126 rows. `server_git_sha` is
`020e17c5`, `ffee47d2` or `ef61171b` on every row; every row is 256 output tokens with no
reasoning tokens. Three rounds, build order rotated (timestamps in the rows). Median per
cell, decode tok/s.

### MTP off, oQ4h-hc8

| length | stock | #5998 | fold | stock ms/step | #5998 ms/step | fold ms/step |
|---|---|---|---|---|---|---|
| 1K | 101.7 | 112.2 | 112.8 | 9.836 | 8.912 | 8.862 |
| 8K | 93.1 | 101.3 | 101.3 | 10.746 | 9.873 | 9.876 |
| 32K | 91.1 | 99.2 | 100.4 | 10.981 | 10.081 | 9.963 |

- **Measured.** The fold build decodes oQ4h-hc8 0.6% faster than `ffee47d2` at 1K, 0.0% at
  8K and 1.2% at 32K. The three rounds of each cell are within 1.0 tok/s of each other at
  1K and 8K (fold 112.8 to 112.9 at 1K), so the 1K difference of 0.6 tok/s is about the
  round-to-round spread of the other arms.
- **Derived.** In ms per step the fold gains 0.050 ms at 1K, -0.003 ms at 8K and 0.118 ms at
  32K. The predeclared line for "the shared-expert chain is the main residual" was 0.29 ms
  at both 1K and 8K; the line for "it is not" was 0.14 ms or less at either. Both 1K and 8K
  are under 0.14. **By the rule, the unfolded shared expert is not the main residual.**
- **Derived.** Against stock oQ4e in the same session (8.497, 9.431 and 9.588 ms), the
  remaining oQ4h gap is 0.415, 0.442 and 0.493 ms on `ffee47d2`, and 0.365, 0.445 and 0.375
  ms on the fold build. The fold closes 12% of the 0.43 ms gap at 1K and none at 8K.
- **Measured.** The oQ4e control moves by at most 0.8% between builds (fold at 8K, 105.2
  against 106.0), inside the 3% neutrality check. Output token counts are 256 everywhere.
- **Derived, Inferred.** The fold removed about three launches per layer (the shared
  expert's five became two), about 120 per step (counted from code reading, not measured).
  The net gain is about 0.4 us per removed launch (1 us at 32K); the fold also adds work
  inside the fused launches, so this does not bound the launch cost. If each of the
  remaining five extra launches cost that much, they would explain 0.1 to 0.2 ms of a
  0.4 ms residual. This neither confirms nor rules out the launch-count
  reading in the ranked table above. It is **Inferred**: no per-launch cost was measured.

### MTP depth 1

| cell | oQ4h-hc8 stock | #5998 | fold | fold vs #5998 | oQ4e stock | #5998 | fold |
|---|---|---|---|---|---|---|---|
| code 1K | 139.7 | 146.9 | 150.4 | +2.4% | 157.0 | 153.5 | 155.6 |
| code 8K | 127.4 | 138.4 | 139.6 | +0.9% | 139.1 | 141.1 | 138.2 |
| prose 1K | 119.8 | 128.8 | 133.2 | +3.4% | 137.5 | 134.9 | 139.6 |
| prose 8K | 108.9 | 119.0 | 120.3 | +1.1% | 125.6 | 127.2 | 126.0 |

- **Measured.** The fold is 2.4% faster than `ffee47d2` on code at 1K and 3.4% on prose at
  1K. The predeclared line was 3% on both, so by the rule the fold's gain is an MTP-off
  gain. At 8K the gains are 0.9% and 1.1%.
- **Observed.** The cells are confounded by acceptance. oQ4h-hc8 code at 1K accepted
  0.868 of drafted tokens on stock in all three rounds, 0.798, 0.868 and 0.798 on
  `ffee47d2`, and 0.913 in all three rounds on the fold build. The prompts and the greedy
  setting are the same, so the builds do not produce the same token stream, and
  `ffee47d2` differs from itself between rounds. That is not identified as numerics or
  scheduling; not established.
- **Derived.** Per cycle, the fold's decode time against `ffee47d2` (decode time over MTP
  cycles, which does not depend on how many drafts were accepted) is -5.2% on code at 1K
  (13.15 against 13.87 ms), -0.5% at 8K, -2.0% on prose at 1K and -1.7% at 8K. The oQ4e
  cycle time moves by up to +2.4% between the same builds (code at 1K, fold against
  `ffee47d2`), so most of the code-at-1K figure is not separable from that spread.
- **Measured, rule not met.** The oQ4e control moves by more than 3% in one cell: prose at
  1K, fold against `ffee47d2` (+3.5%), where `ffee47d2` accepted 0.671 in rounds 0 and 2
  and 0.716 in round 1 and the other builds 0.716 throughout. The other eleven oQ4e
  comparisons across builds are within 2.3%. By the predeclared rule the run does not
  answer the MTP question in that cell. Neither does it show the fold failing there.
- **Observed.** Round 0 acceptance is higher than rounds 1 and 2 in the code-at-8K cells
  of the stock and fold arms (oQ4h-hc8 stock 0.870 against 0.821, fold 0.857 against
  0.791; oQ4e stock 0.908 against 0.832, fold 0.900 against 0.793), with decode tok/s
  higher in step (oQ4e fold 145.2 against 136.2 and 138.2). `ffee47d2` shows no round-0
  effect, and the round-0 arm order was stock, `ffee47d2`, fold, so it does not follow the
  order. This is the same round-0 pattern recorded in `oqh-fusion-fix.md`. The medians set
  it aside; cause not identified.

### Verdict

- **Measured.** The shared-expert fold does not close the oQ4h-hc8 gap that remains after
  #5998: 0.6% and 0.0% at 1K and 8K MTP off, under the 5% bar `oqh-fusion-fix.md` used for
  sending a change upstream.
- **Not established.** Whether the fold helps with MTP on; the one cell that clears 3%
  (prose at 1K) is also the cell where the oQ4e control fails. Whether any per-launch cost
  explains the rest of the 0.37 to 0.44 ms.
- **Next candidate (as written 2026-12-05; E2 ran and was invalid, see its result below).** The reading rule's next step: E2, the chained-graph timing of one
  oQh block (5-bit against 4-bit down, rotation launch skipped, `act_split_had` replaced by
  an elementwise SwiGLU). The shared expert is ruled out as the main term, so what is left
  is the kernels that exist only for the oQh format: the paired gate/up kernel, the
  5-bit down, the rotation and `act_split_had` launches, plus the separate top-k launch. E1
  is not needed: its arm B (shared expert unfolded on oQ4e) has been answered from the
  other side.

## Predeclaration: E2, chained-graph timing of the oQh block

Written 2026-12-05, before any run of E2, after the shared-expert fold result above. It
fixes the details the E2 sketch in section 2 left open and replaces the sketch where they
differ (real checkpoint layers instead of random codes, the arm list, the thresholds). The
tool is `tools/qwen4_profile/block_chain.py`; its reading rule is in code, with tests on
synthetic rows (`tests/test_block_chain.py`), and is copied here.

**What is timed.** One layer's whole MoE block (router, routed experts, shared expert,
combine) on a one-token bf16 input, as the served decode runs it: the oMLX router and
routed-decode patches applied exactly as the engine applies them. `N = 200` calls form one
lazy chain (`x -> x0 + 0.01 * block(x)`, so every call depends on the one before and the
routing changes with the input), and one `mx.eval` ends it. The metric is total time over
`N`, in us per call, of the median of 5 chains after a warm-up chain. Chains of different
arms alternate and the arm order rotates every repetition, so arms share each stretch of
machine time.

**Models and build.** oQ4h-hc8 and oQ4e, the oQ4e as the affine reference, one process each
(a model at a time). Build: the fold commit `ef61171b`. Layers: 5, 8, 30 (4-bit down in
oQ4h-hc8) and 4, 20, 31 (5-bit down); the same indices for oQ4e. Layer 0 is excluded: it is
a warm-up outlier in both models in the expert microbench.

**Arms** (each also on oQ4e where it applies):

| arm | what it is | oQh only |
|---|---|---|
| fused | the build under test: fused routed path with the shared expert folded | no |
| no-shared-fold | `_shared_formats` forced to None: the `ffee47d2` structure | no |
| composed | the routed-decode patch disabled: the stock composed block | no |
| no-rotation | the input rotation replaced by the identity (output wrong, timing only) | yes |
| swiglu-for-act-split | `act_split_had` replaced by an elementwise SwiGLU of equal size (output wrong, timing only) | yes |
| chain-only | the chain's own `x0 + 0.01 * y` with no block | no |

Every reported time is the arm's time minus chain-only, per layer, then the median over
layers.

**Terms** (us per call, one layer): shared fold = no-shared-fold minus fused; fusion =
composed minus no-shared-fold; rotation = fused minus no-rotation; `act_split_had` = fused
minus swiglu-for-act-split; 5-bit down = median of the three 5-bit layers minus median of the
three 4-bit layers (fused arm); isolated gap = oQ4h-hc8 fused minus oQ4e fused, median over
the six layers.

**Validity check, applied first.** The run answers nothing unless all of these hold:
- Graph build time per call is under half of the time per call in every row (otherwise the
  host, not the GPU, sets the chain's speed).
- The three-to-five chain times of a row differ by at most 5% of their median.
- The fused and no-shared-fold arms engaged their plan, and the fused arm of the fold build
  has the shared expert folded.
- The method sees the known served effects: 40 times the fusion term is 0.92 ms within
  0.30 ms (stock to #5998 at 1K, MTP off), and 40 times the shared-fold term is 0.050 ms
  within 0.07 ms (#5998 to the fold, same run).

If any fails, E2 is a method failure and is reported as one; its terms are not read.

**Reading rule, if valid.**
- Isolated gap at least 5 us per call: the gap is in the block. At most 3 us: the gap is not
  in the block's isolated kernels (the served residual is 9.1 to 11.1 us per layer), and the
  next step is a launch-level capture of a served step. Between: partial.
- Down bits: 5-bit minus 4-bit at least 1.5 us per call is a term, under 0.5 us is not a
  term, between is partial. Its cost per step is that figure times 29 layers.
- The terms that exist only for oQh (rotation, `act_split_had`, and 29/40 of the 5-bit down
  term, positive ones only) must account for at least 80% of the isolated gap. If they do,
  the largest of them is the next change in the fork. If not, the remainder is the paired
  gate/up kernel and the separate top-k launch, which E2 does not ablate, and the next
  experiment times those two alone.

**Not claimed in advance.** That the isolated gap equals the served one: an isolated chain
leaves out the rest of the layer and the cache state of a served step. The identity-input
and elementwise-SwiGLU arms give wrong values; they say what the kernel costs, not what a
replacement would produce. The run needs the GPU alone for about ten minutes plus two
checkpoint loads.

## Result: E2, chained-graph timing of the oQh block

Recorded 2026-12-05, after the run (`data/raw/oqh-block-chain/`, fold build `ef61171b`, the report from
`python -m tools.qwen4_profile.block_chain report`). Same code and thresholds as the predeclaration above; nothing
was changed after the run.

**E2 answers nothing: the method is invalid by its own validity check.** Failed checks:

- **The method does not reproduce the served fold gain.** Forty times the shared-fold term is 0.27 ms; the check
  needs 0.050 ms within 0.07 (Observed). The fusion check passed (0.75 ms against 0.92 within 0.30), so one of the
  two known effects is seen and the other is not.
- **Chains are not stable.** 17 of the 60 rows have a chain spread above 5% of their median: 9 of 36 on oQ4h-hc8
  (up to 20.6%, `no-shared-fold` at layer 5) and 8 of 24 on oQ4e (up to 18.4%, `no-shared-fold` at layer 5; the
  `chain-only` arm reaches 16.6% at layer 20). The chain-only baseline, which every term subtracts, is among the
  unstable rows.
- **The affine reference is broken.** On oQ4e the fused plan was not engaged in the `fused` and `no-shared-fold`
  arms at any of the six layers (12 rows), and the shared expert was not folded in the `fused` arm at any layer
  (6 rows). So the oQ4e `fused` arm ran the composed block, and the isolated gap against it (reported as
  -22.2 us per call, oQh faster) compares oQh with a path that is not the stock fused path. That number is
  meaningless and is not read. Why the plan did not engage on oQ4e was not investigated.

By the predeclared rule none of the reading rule applies: no verdict on the gap being in the block, on the 5-bit
down term, or on the share the oQh-only terms account for.

**Observed, not graded.** The terms the tool printed, medians over the six layers of oQ4h-hc8, in us per call:
shared fold 6.8, fusion (composed minus no-shared-fold) 18.8, rotation 0.3, `act_split_had` -7.8, 5-bit down minus
4-bit down 3.6. The negative `act_split_had` term means the SwiGLU replacement arm ran slower than the kernel it
replaced, so that arm is not a lower bound on anything. These numbers come from a run that failed its own validity
check and are not evidence for or against any candidate in the ranked table.

**Not established.** Whether the isolated oQh block is slower than the oQ4e block, which term carries the
0.42 ms-per-step residual, and whether launch structure or kernel work is the cause. The residual after #5998 stays
unexplained. No follow-up experiment is predeclared: the optimization program stopped here on the owner's decision
of 2026-12-05.

## Limits

- No profile in `data/` resolves a single launch at this scale: the profiler's own sync
  floor is larger than the quantity.
- The launch counts come from reading source and have not been confirmed by a trace.
- The speed rule is MTP off. With MTP on, the one-token path is not what runs and the
  window path (`_oqh_window`) has its own composed shared expert, so a fix for one is not a
  fix for the other.

# Does giving oQ3.5h-hc8's GDN input projections one bit width per layer restore the fused path, and does that speed up MTP-on decode?

**Status (2026-12-07): Graded 2026-12-06. `u5` and `u3` are positive on the oQ3.5h-hc8 base; the `ple2-u5` release gates failed (tools 0.86 against 0.92 and others), so nothing is published and the quantizer PR is held. Later GDN-width measurements on the oQh base are in [`allocator-v2.md`](allocator-v2.md).**

Written 2026-12-06, before any run of this experiment. Arms are built; nothing has been timed or scored.

## Question

[`gdn-bits.md`](gdn-bits.md) observed, without predeclaring it, that the published oQ3.5h-hc8 loses oMLX's fused
GDN path in 22 of its 30 GDN layers. In those layers oQ's bit plan gives some of the four GDN input projections
(`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) 5-bit group 128 and leaves the rest at the checkpoint
default of 3-bit group 64. The fused Qwen4 GDN plan needs all four to share bits, group and mode. The probe showed the
verify plan rejected in those 22 layers on every verify step (`verify_none` 5,940 against `verify_plan` 2,160, 22:8
over 270 verify steps, in the snapshot at the 40,000th plan lookup of a server start), and
the one-row decode in-projection unfused (`in_qmv=0`). In the same session oQ3.5h-hc8 was 11% to 13% faster than
oQ4h-hc8 with MTP off but only 1% to 4% faster with MTP depth 1. The question is whether a layer-uniform bit
width brings back the fused path, and whether that recovers MTP-on decode at an acceptable KL.

## Arms

All arms are the published oQ3.5h-hc8 with only the named GDN input projections re-quantized from the BF16
checkpoint (revision `849378c8db0d`) by round-to-nearest affine, with
[`scripts/requant_tensors.py`](scripts/requant_tensors.py). Every other tensor is byte-identical to the
published checkpoint, and the script asserts both properties. The script now selects targets from the
checkpoint index, because a tensor at the default bit width has no per-path config entry. The rule for
earlier arms is unchanged.

The 22 mixed layers are 0, 1, 2, 4, 10, 12, 13, 14, 16, 18, 20, 21, 24, 28, 29, 30, 32, 33, 34, 36, 37 and 38
(Observed in `config.json`). In the other 8 layers the four projections already share a width (4 at 5/g128,
4 at 3/g64). Those layers are left alone in every arm.

| arm | change in the 22 mixed layers | tensors | stored bytes | GDN bytes | vs published |
|---|---|---:|---:|---:|---:|
| published (`base`) | — | — | 31,819,471,482 | 560,321,792 | — |
| `u5` | the 3/g64 input projections raised to 5/g128 | 33 | 31,902,175,866 | 643,026,176 | +82.7 MB (+0.26%) |
| `u3` | the 5/g128 input projections lowered to 3/g64 | 55 | 31,780,434,554 | 521,284,864 | −39.0 MB (−0.12%) |

Bytes come from `tools.optkit.adapter` (Observed, headers only). After the build, all 30 layers share one
input width in both arms (Observed in the arms' `config.json`).

Rounding: the projections kept from the published checkpoint are oQ-refined; the re-quantized ones are
round-to-nearest. In [`gdn-bits.md`](gdn-bits.md), round-to-nearest at 8 bits cost 3.9% of mean KL on oQ4h-hc8. So
`u5` raises bits with a weaker rounding method, and `u3`'s KL change is an upper bound on what oQ would get at the
same widths.

## Gate

The probe is [`scripts/gdn-plan-probe/`](scripts/gdn-plan-probe/sitecustomize.py) on the server's `PYTHONPATH`.

- **Pass** for an arm if all 30 GDN layers report `plan=1` for decode with `in_qmv=1`, and `plan=1` for verify;
  and if, over the speed session, the cumulative counts show `decode_none=0` and `verify_none=0`.
- **Fail** otherwise. That arm gets no speed verdict, and the failure is recorded here.
- The published arm runs with the same probe. Its expected result, from `gdn-bits.md`, is 22 layers rejected.

## Measurements

1. **Quality.** `tools.quant_kl score` against the cached BF16 reference (32,704 positions; top-64 plus a tail
   bucket, so a lower bound on full KL), all three arms in one session. Mean KL and top-1 agreement. The
   published arm should reproduce its recorded 0.06303 (`data/quality/kl-gdnbits-oQ3.5h-hc8.jsonl`).
2. **Speed.** `tools.optkit.compare`: arms `base`, `u5`, `u3`; three rounds with the arm order rotated each round
   (matched in time); each arm on its own server start per round. Per round: code prompts of 1,024 and 8,192
   tokens, 256 output tokens, cold cache, thinking off, greedy, first MTP off, then `mtp_fixed_depth: 1`. The
   n-gram table is resident and SpecPrefill is off.

       compare --baseline <dir>/Qwen4-35B-A3B-oQ3.5h-hc8-mtp --candidate <u5> <u3> \
           --rounds 3 --prompt-tokens 1024 8192 --mtp-depths 0 1 --max-tokens 256

3. **Per-cycle cost.** In MTP-on cells, decode time per MTP cycle (`decode_s` / `cycles`, both per request).
   Acceptance changes with the generated text, and `gdn-bits.md` showed it moving tok/s between arms. Time per
   cycle is closer to the kernels' cost.

## Primary metric and reading rule

Primary: median decode tok/s over the three rounds, per arm and cell, as the ratio arm / base. Secondary: median
ms per MTP cycle, as the ratio base / arm (above 1 means the arm is cheaper per cycle). KL is mean KL from the
same session.

- **Positive** for an arm if, with MTP depth 1, its tok/s ratio is at least 1.03 at both 1K and 8K, and its
  per-cycle ratio is at least 1.03 at both. With MTP off, it must not be slower than base by more than 1% in either
  cell. Its mean KL must be at most 1.05 × base.
- **Positive, not from fusion** if the tok/s line passes but the per-cycle line does not. The gain then comes from
  acceptance, not from the restored path. This counts as a negative for the quantizer change.
- **Negative** otherwise.
- **Validity.** A cell where any arm's three rounds spread more than 3% around their median is marked noisy. A
  pass there needs the arm's worst round against the base's best round to stay at or above 1.03. A failed gate
  gives **no answer** for that arm.
- **If both arms are positive**, the one with lower KL is carried forward. If their KL differs by less than 3%,
  the smaller one is carried forward.

## If a uniform arm is positive

1. **Release candidate.** Apply the same change to the 2-bit-table release candidate,
   `oQ3.5h-hc8-ple2` (`combo-reap-ple.md`, `ple-precision.md`). Run the same gate, KL and speed pair against
   `oQ3.5h-hc8-ple2`, with the same rule.
2. **Quantizer finding.** Write it up for an oQ pull request: oQ should keep the four input projections of a
   GDN layer at one bit width and group size, as jundot/omlx#6000 does for the HC projections. The finding goes
   to the oMLX fork as a pull request; nothing here patches the server.

## Not established by this design

- Task accuracy.
- Whether oQ-refined rounding at these widths would change the KL comparison.
- Prompts longer than 8K, concurrency, and the n-gram table on SSD.
- Whether other oQ levels (oQ3e, oQ2.x) have the same mixed GDN widths. Their `config.json` files were not
  read for this design.

## Machine time

Gate about 10 minutes, KL about 10 minutes (three models), speed about 40 minutes (three arms × three rounds × two
loads). All GPU work goes through the program's GPU-job wrapper.

## Result

Run 2026-12-06 on the research build (`46a31ded` with this program's patches), one 64 GB machine. KL and speed
were one GPU job ending 08:17. Graded by [`scripts/grade_gdn_uniform.py`](scripts/grade_gdn_uniform.py) on
`data/raw/gdn-uniform/` and `data/quality/kl-gdnuniform-*.jsonl`.

**Verdict: `u5` and `u3` are both positive. `u5` is carried forward, because its mean KL is 12% below `u3`'s,
outside the 3% band.**

### Gate

Passed for both arms, in all three of each arm's server starts (Observed, `data/raw/gdn-uniform/probe.log`).

- **Decode:** all 30 GDN layers built the fused decode plan with `in_qmv=1`, on each of the two loads per start
  (MTP off, then on).
- **Verify:** all 30 built the verify plan, and no plan build was rejected.
- **Lookups:** the cumulative counts in each start's snapshot at the 40,000th plan lookup show `decode_none=0` and
  `verify_none=0`, with `verify_plan` 8,095 to 8,160. The probe prints its cumulative counts each time their total
  reaches a multiple of 20,000; the exit-time line never reached the log, so these are snapshots, not session totals.
- **Published arm:** reproduces the `gdn-bits.md` observation in all three starts. 22 layers reject the verify
  plan, and 44 decode builds (22 layers × 2 loads) have `in_qmv=0`. In the same snapshot the counts are
  `verify_plan` 2,160 against `verify_none` 5,940: 22:8 over 270 verify steps.

### KL

Same session, 32,704 positions, lower bound on full KL (Measured, one run each). The published arm reproduces
its recorded 0.06303.

| arm | stored bytes | mean KL | top-1 | KL / base |
|---|---:|---:|---:|---:|
| `base` (published oQ3.5h-hc8) | 31,819,471,482 | 0.06303 | 0.8268 | 1.000 |
| `u5` | 31,902,175,866 (+0.26%) | 0.05671 | 0.8219 | **0.900** |
| `u3` | 31,780,434,554 (−0.12%) | 0.06465 | 0.8276 | **1.026** |

`u5` lowers mean KL by 10% for 82.7 MB. It is lower in every category except prose top-1 (0.578 against 0.620),
where its prose KL is still lower (0.0523 against 0.0537). `u3` is within the 1.05 line.

### Speed

Median decode tok/s over three rounds, matched in time (Measured). No cell is noisy: every arm's rounds fall
within ±2.1% of their median. Brackets give the ratio to the base. ms per cycle is `decode_s` / MTP cycles.

| arm | MTP off 1K | MTP off 8K | MTP 1 1K | MTP 1 8K | ms/cycle 1K | ms/cycle 8K | acceptance 1K / 8K |
|---|---:|---:|---:|---:|---:|---:|---|
| `base` | 112.8 | 104.1 | 130.1 | 117.8 | 14.52 | 16.04 | 0.881 / 0.881 |
| `u5` | 115.5 (1.024) | 106.9 (1.027) | 142.6 (**1.096**) | 126.5 (**1.074**) | 13.55 (1.072) | 15.50 (1.035) | 0.885 / 0.867 |
| `u3` | 116.0 (1.028) | 107.1 (1.028) | 142.2 (**1.093**) | 126.7 (**1.076**) | 13.18 (1.102) | 15.48 (1.036) | 0.868 / 0.921 |

- **MTP depth 1.** Both arms are 7.4% to 9.6% faster. The worst arm round against the best base round is still
  at least 1.064. Per-cycle cost is 3.4% to 9.2% lower (ratios 1.035 to 1.102), so the gain does not come
  from acceptance: `u5`'s acceptance is within 1.4 points of base, and the arm with the larger 8K acceptance (`u3`, 0.921) has the same 8K per-cycle
  ratio as `u5`. The per-cycle 8K margins (1.035, 1.036) are close to the 1.03 line.
- **MTP off.** Both arms are 2.4% to 2.8% faster, which is consistent with the fused one-row in-projection now
  serving decode in the 22 layers. The rule only required no loss here.
- **TTFT** is unchanged: 0.69 to 0.72 s at 1K and 4.94 to 5.15 s at 8K in every arm.

Mechanism (Inferred): the fused verify and decode plans now serve all 30 GDN layers (Observed in the probe), and
the speed and per-cycle changes are consistent with that. No arm isolates the verify path from the decode
in-projection.

### Against oQ4h-hc8

Context only, from `gdn-bits.md`; not part of this rule, and a different session. oQ4h-hc8 ran 129.3 and 114.7
tok/s with MTP depth 1 at 1K and 8K. Here `u5` ran 142.6 and 126.5 at 3.3 GB less storage (3,279,659,008 bytes). That comparison is
across sessions, so it is not a matched pair.

## Next steps (predeclared)

- `oQ3.5h-hc8-ple2` with the same `u5` and `u3` changes was the next step when this was written (2026-12-06); it ran, and its release-gate outcome is in
  'Release gate outcome for oQ3.5h-hc8-ple2-u5' below (fails Gates A, B and D).
- Quantizer finding, written for an oQ pull request: see the section below.

### Quantizer finding (for an oQ pull request)

oQ's sensitivity plan sets bits per tensor. In Qwen4 GDN layers it can give the four input projections
(`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) different widths. In the published oQ3.5h-hc8 it does so in
22 of 30 layers: 5-bit g128 for some, the 3-bit g64 default for the rest.

oMLX's fused Qwen4 GDN path concatenates the four into one quantized matvec and needs one bits/group/mode. A mixed
layer loses the fused one-row decode in-projection and is rejected by the fused verify plan, so MTP verification
runs the stock path there.

Making each layer's four input projections uniform restores the fused plan in all 30 layers. Matched in time on
one M4 Max, MTP depth 1 decode is 7.4% to 9.6% faster, and `u5`'s per-cycle cost is 6.7% (1K) and 3.4% (8K) lower; MTP-off decode is
2.4% to 2.8% faster. Raising them all to the layer's widest setting (+82.7 MB, +0.26%) also lowered mean KL against
BF16 by 10% (0.0630 to 0.0567). Lowering them all to the narrowest (−39 MB) cost 2.6% KL.

The change asked of oQ: after the bit plan is chosen, lift every GDN input projection of a layer to the widest
bits/group in that layer, the same kind of post-plan floor jundot/omlx#6000 applies to the HC projections, and
charge the bytes to the budget. The arms here used round-to-nearest for the re-quantized projections, so an oQ
build with its own rounding should do at least as well on KL (Inferred).

## Not established

- Task accuracy of either arm.
- Prompts longer than 8K, concurrency, and the table on SSD.
- Whether other oQ levels have mixed GDN widths. Not read.
- How the gain splits between the verify path and the decode in-projection.

## Release gates for oQ3.5h-hc8-ple2-u5

Written 2026-12-06, before any of these checks was run, and before the `ple2` speed pair was graded.
Release decision: if `ple2-u5` passes, it is published in place of the held
`oQ3.5h-hc8-ple2`. If any gate fails, nothing is published and the failure is reported. The thresholds are
those of the `oQ3.5h-hc8-ple2` release (`ple-precision.md`, "Release gates" and "Task quality"). The
comparison is `ple2-u5` against the published `oQ3.5h-hc8-ple2`.

**Gate A, the predeclared follow-up above.** `ple2-u5` passes this file's own rule against the published
`ple2`: gate with the probe, mean KL at most 1.05 ×, MTP depth 1 tok/s and per-cycle ratios at least 1.03 at 1K
and 8K, and MTP off no slower than 0.99 ×.

**Gate B, speed floor (the `ple-precision.md` Gate 1 thresholds).** In every cell of the same pair:
- median decode tok/s at least 0.95 of the published `ple2`'s;
- median TTFT at most 1.05 of its;
- median MTP accept rate within 0.05 of its.

The pair has 1K and 8K cells only. [Superseded by the 32K amendment below: a 32K pair is added to Gate B.]

**Gate C, long-context multi-turn tool use (the `ple-precision.md` Gate 2 rule).**
`evals.run --tasks tools_long --n 25 --needle-lengths 32768 --seed 0 --no-thinking`: 100 scored turns per arm.
Pass, all of:
- `ple2-u5` score at least the published `ple2`'s score − 0.05;
- `ple2-u5`'s share of turns with no parsable call at most the published share + 0.03;
- the published `ple2` scores at least 0.70. Below that, the gate is uninformative, not passed.

**Gate D, task quality (the `ple-precision.md` "Task quality" reading).**
`evals.run --tasks tools,gsm8k --n 200` and `--tasks vision --n 60`, seed 0, greedy, thinking off. Fail if, on any
of the three tasks, `ple2-u5`'s Wilson 95% upper bound is below the published `ple2`'s score, which is a loss the
interval resolves. Otherwise pass. Differences under about 5 points on n=200, and about 15 on vision n=60, cannot
be resolved.

**Session.** Gates C and D run both arms in one server session, after the speed pair, in one GPU job, the
published arm first for each task. MTP is at its stored setting, the same for both arms. The data go under
`data/evals/` with a `-u5` suffix.

**Amendment, 2026-12-06, before any gate result was read.** Gate B gets the 32K cells
the original Gate 1 covered, because the current card shows 32K rows. The 32K pair compares the published
`ple2` and `ple2-u5` only. Settings as above: three rounds rotated, 256 output tokens, cold cache, MTP off then
depth 1. It runs as its own job after the 1K/8K pair. The Gate B thresholds apply to its cells unchanged. Gate A
stays at 1K and 8K as predeclared, and the 32K cells are reported, not graded under Gate A.


## Release gate outcome for oQ3.5h-hc8-ple2-u5, 2026-12-06

**`ple2-u5` fails Gates A, B and D and passes Gate C. Nothing is published, and the held `oQ3.5h-hc8-ple2`
stays held.** All data from one machine and session on research build `46a31ded`: the speed pair
`data/raw/gdn-uniform-ple2/`, the 32K pair `data/raw/gdn-uniform-ple2-32k/`, KL
`data/quality/kl-gdnuniform-oQ3.5h-hc8-ple2{,-u5,-u3}.jsonl`, and evals `data/evals/u5gate-*.jsonl`. Ratios are
`ple2-u5` over the published `ple2`, medians of three rotated rounds.

**Gate A: fail.** The probe gate passes: every `ple2-u5` and `ple2-u3` start builds decode and verify plans in
all 30 layers with no rejected build, and the published `ple2` starts reject 66 builds, as on main (Observed).
KL passes: 0.06617 vs 0.07121, 0.929 × (Measured; the published arm reproduces its 0.0712). MTP off passes
(1.028 × at 1K, 1.013 × at 8K), and per-cycle cost passes at both lengths (1.110 × and 1.107 ×). MTP depth 1
tok/s fails at 8K: 120.15 vs 121.54, 0.989 × (edge 0.973), against a floor of 1.03; at 1K it is 1.135 ×.
`grade_gdn_uniform.py` returns "negative". `ple2-u3` is also negative, at 1.016 × (edge 0.994) for 8K.

**Gate B: fail, in one cell.** At 8K with MTP depth 1 the median accept rate is 0.814 against 0.942, a 0.128
drop, over the 0.05 limit. Its decode ratio (0.989) and TTFT ratio (0.998) are within the limits. The other five
cells pass all three limits:

| cell | decode ratio | TTFT ratio | accept rate, ple2 → u5 |
|---|---:|---:|---|
| MTP off, 1K | 1.028 | 1.004 | |
| MTP off, 8K | 1.013 | 0.997 | |
| MTP 1, 1K | 1.135 | 1.006 | 0.854 → 0.896 |
| MTP 1, 8K | 0.989 | 0.998 | 0.942 → 0.814 (fail) |
| MTP off, 32K | 1.021 | 0.996 | |
| MTP 1, 32K | 1.043 | 0.997 | 0.860 → 0.841 |

The accept rate is the same in all three rounds of each arm (greedy decoding, one prompt per cell), so this
difference comes from the text each arm generated for that one prompt, not from timing noise (Observed). Per-cycle
cost still falls by 10% in that cell, and the lower acceptance cancels it (Derived). On main the same 8K cell
went 0.881 → 0.867. **Not established:** whether `ple2-u5` accepts less on 8K prompts in general. One prompt
cannot separate a model property from that prompt.

**Gate C: pass.** tools_long, 100 scored turns per arm: `ple2-u5` scores 0.97 against 0.99, inside the 0.05
margin. `ple2-u5` has 1 turn of 100 without a parsable call (case 11, turn 0) against 0 for the published arm, within the predeclared 0.03 allowance. The published arm is above the 0.70
floor, so the gate is informative (Measured).

**Gate D: fail on tools.** The tools score is 0.86 against 0.92 at n=200, and the Wilson 95% upper bound of
`ple2-u5` is 0.901, below 0.92. GSM8K is 0.97 for both (upper bound 0.986). Vision is 0.800 against 0.833 (upper
bound 0.882), not resolved (Measured). In the paired tools samples, 24 are right only on the published arm and 12
only on `ple2-u5`; 27 `ple2-u5` samples pick the wrong tool name against 15 for the published arm (Observed).
On that 24 against 12 split, an exact two-sided sign test gives p ≈ 0.065 (Derived; descriptive only, because no
paired test was predeclared and Gate D is graded by the Wilson rule above).
**Not established:** which tensor change causes the tools loss. The arms differ in the GDN input projections only,
and the KL gain shows the change is not a loss on the KL corpus.

The checkpoint stays local and unpublished.

## Planner results for the upstream quantizer change, 2026-12-06

Question from the quantizer PR: what does oMLX's bit planner give the four GDN input projections of the real Qwen4-35B-A3B, on upstream
main and on the branch that gives the four one format ("widest in the group")? Method: `tools/optkit/gdn_planner.py` runs the
real `quantize_oq_streaming` up to its bit plan and stops. Nothing is calibrated and no weight is quantized or written; the cached imatrix and
the layer-sensitivity map the published builds measured go in. Revisions: upstream main `8b153658`; the branch `cffade21`; the hyper-connection
8-bit floor (the open `hc8` change the published builds carried) applied as a second arm of each, because the published checkpoints
are not on plain main. All planner output is under `data/raw/gdn-uniform/planner-*.json`.

**The instrument reproduces the published build (Observed).** With the floor applied, main's plan at oQ3.5 gives 4.01 bpw and 491 boosts, the
count in the published build's log, and the format of all 120 GDN input projections (30 layers x 4) equals the published
checkpoint's `config.json` entry for entry (0 of 120 differ). At oQ4 it gives 625 boosts, as the published oQ4h-hc8 build logged, and
every one of the 120 is 8-bit group 64, as the published oQ4h-hc8 config has. Without the floor, main plans 505 boosts at oQ3.5 where the
earlier build at `46a31ded` logged 512; that difference is not attributed (main and `46a31ded` differ by more than the floor, and the saved
sensitivity values carry only 4 decimals).

**1. Does main give `in_proj_a`/`in_proj_b` 5-bit group 128, or 8-bit? (Observed.)** Neither extreme. At oQ3.5 with the floor (the published
configuration) main gives `a` 5/g128 in 22 layers and 3/g64 in 8, `b` 5/g128 in 21 and 3/g64 in 9, `z` 5/g128 in 23 and 3/g64 in 7,
`qkv` 3/g64 in 25 and 5/g128 in 5; the four differ within a layer in 22 of 30 layers, the mixed layers the first section of this file starts from. Without the
floor, main plans 6/g64 and 5/g128 for those tensors and still leaves 24 layers mixed. Nothing lands at 8-bit at oQ3.5. At oQ4 all
four are 8-bit group 64 in every layer, so the layer is uniform already.

**2. The branch's widest-in-group rule (Observed).** Every layer is uniform (30 of 30). With the floor the 120 projections become 104 at
5/g128 and 16 at 3/g64 (those 4 layers were already uniform at 3/g64); without it 60 at 6/g64 and 60 at 5/g128. Never 8-bit, because the widest member
in any layer is 5/g128 (or 6/g64). Bytes against main with the same floor setting:

| arm (oQ3.5) | floor | boosts | bpw | in_proj bytes | in_proj vs main, same floor setting | all planned tensors vs main, same floor setting |
|---|---|---:|---:|---:|---:|---:|
| main (published configuration) | yes | 491 | 4.012 | 393.2 MB | baseline | baseline |
| branch, widest | yes | 524 | 4.030 | 475.9 MB | +82.7 MB | +82.7 MB |
| branch, largest member (`qkv`) | yes | 493 | 4.004 | 359.7 MB | -33.5 MB | -33.5 MB |
| main | no | 505 | 4.012 | 461.1 MB | baseline | baseline |
| branch, widest | no | 521 | 4.033 | 557.3 MB | +96.2 MB | +96.2 MB |
| branch, `qkv` | no | 505 | 4.002 | 414.2 MB | -46.9 MB | -46.9 MB |

"All planned tensors" is the sum, over every tensor of the plan with two or more dimensions that the quantizer would quantize, of its quantized bytes at the
format `_get_predicate_bits` gives it under the plan's boost map (Derived from the planner output; the plan before the oQh pass, which was not run,
so it is not a checkpoint size). Each arm is differenced against the main plan **with the same floor setting**. An earlier version of this table differenced every
arm against main with the floor, which mixed the floor's own effect into the no-floor rows: the floor moves the plan's other tensors by +159.9 MB
(summed bytes +92.0 MB with the in_proj bytes -67.9 MB, main with the floor against main without), so a no-floor arm showed +164.1 MB of in_proj but only +4.2 MB
summed. Against its own baseline the no-floor branch adds +96.2 MB in both columns, about +0.021 bpw over the 35.9 billion planned weights, and
in every pair here the two columns agree: the unification step moves only the in_proj tensors and nothing re-spends the budget afterwards (Derived).

The widest-rule figure, +82.7 MB with the floor, is the byte increase the earlier `u5` arm measured from stored headers (+82.7 MB), so the
planner's plan and the built arm agree on the bytes (Derived: same number from two methods; `u5` re-quantized the same 22 layers to the same
5/g128). Widest therefore makes the checkpoint 82.7 MB larger than the published size at the same level. The level's budget is 3.8 bpw target and 4.0 bpw cap (read from `_bpw_targets_for_level`); every arm reports an effective bpw of 4.00 to 4.03, main included, so how the reported figure is counted against the cap is not established here. At oQ4 every arm is identical (4.789 bpw, 625 boosts,
806.3 MB of input projections), so the branch changes nothing there.

**3. The "format of the largest member" rule.** Computed although widest did not land at 8-bit, as it bounds the choice. With the floor it gives 100
projections at 3/g64 and 20 at 5/g128 (5 layers whose `qkv` is 5/g128 raise the other three to match; elsewhere the three smaller projections drop to
`qkv`'s 3/g64), 33.5 MB below the published size. It is not the `u3` arm (-39.0 MB), which lowered all 22 mixed layers to 3/g64.
Quality of the `qkv` rule's plan was not measured; only `u5` and `u3` were built and scored.

**Limits (Not established).** The plan, not a checkpoint: the layers' actual KL and speed under the widest or `qkv` plans are not measured here
(the earlier sections measured the two bounding arms, `u5` and `u3`). The sensitivity map is the logged values, rounded to 4 decimals; the
exact reproduction above is evidence the rounding did not change this plan, not proof it cannot at another level. One model, two levels.

## Note, 2026-12-07: how far the tools loss can be attributed

The Gate D tools loss of `ple2-u5` (0.86 against 0.92, 24 against 12 paired, sign p about 0.065) is **unresolved on one run**, not shown to be caused by the round-to-nearest build. A later control, [`allocator-v2.md`](allocator-v2.md) Stage 1, re-quantized all GDN projections of oQ4h-hc8 by round-to-nearest at 8 bits and at 5 bits and scored `tools` n = 200: 0.940 and 0.955 against the base's 0.950, with no resolved loss (Measured). That does not clear `ple2-u5`, which differs in base, formats touched and layers; it removes "round-to-nearest requantization of the GDN projections" as an explanation that the data support. **Not established:** why `ple2-u5` scored lower, or whether it did.


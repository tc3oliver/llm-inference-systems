# Do lower-bit GDN projections (and a 4-bit `lm_head`) make oQ4h-hc8 decode faster at acceptable KL?

**Status (2026-12-07): Closed 2026-12-06 as negative for all three graded arms (KL past the 1.10 line). Follow-up measurements on GDN width are in [`allocator-v2.md`](allocator-v2.md) (Stage 1 and 2).**

Written 2026-12-05, before any run of this experiment. Arms are built; nothing has been timed or scored. (This line is the predeclaration; results are below.)

## Question

[`survey.md`](survey.md) derived that on oQ4e the 8-bit GDN projections are about 37% of the weight bytes
read per decoded token and the routed experts about 20%. The production checkpoint, oQ4h-hc8 (Hub revision
`e8101ddc`), has the same trunk: the four GDN input projections and `out_proj` of all 30 GDN layers are
affine 8-bit g64, `lm_head` is 6-bit g64 (Observed in its `config.json`). If decode time follows bytes, GDN
at 4 or 5 bits should decode measurably faster at a small size change. The question is whether it does,
on the served path, and what it costs in KL against BF16.

## Arms

All arms are oQ4h-hc8 with only the named tensors re-quantized from the BF16 checkpoint (revision
`849378c8db0d`) by round-to-nearest affine (`mx.quantize`), group size 64, with
[`scripts/requant_tensors.py`](scripts/requant_tensors.py). Every other tensor is byte-identical to the base;
the script asserts both properties on its output.

Stored bytes from `tools.optkit.adapter` (Observed, headers only). "Per-token" is Derived: GDN + QSA
attention + HC + shared expert + `lm_head` + router + 8/256 of the routed experts, assuming each is read once
per decoded token, MTP off. The n-gram table and `embed_tokens` are row gathers and are left out.

| arm | changed | total bytes | GDN bytes | `lm_head` bytes | per-token bytes (Derived) | vs base |
|---|---|---:|---:|---:|---:|---:|
| `base` (oQ4h-hc8) | — | 35,181,834,874 | 1,075,703,040 | 413,204,480 | 2.895 GB | — |
| `gdn5` | GDN projections 5-bit | 34,802,872,954 | 696,741,120 | 413,204,480 | 2.516 GB | −13.1% |
| `gdn4` | GDN projections 4-bit | 34,676,552,314 | 570,420,480 | 413,204,480 | 2.389 GB | −17.5% |
| `head4` | `lm_head` 4-bit | 35,054,695,034 | 1,075,703,040 | 286,064,640 | 2.767 GB | −4.4% |
| `gdn8rtn` | GDN projections 8-bit, round-to-nearest | 35,181,834,874 | 1,075,703,040 | 413,204,480 | 2.895 GB | 0 |
| oQ3.5h-hc8 (published) | reference | 31,819,471,482 | 560,321,792 | 413,204,480 | 2.136 GB | −26.2% |

Two facts the arms are built around:

- **Rounding method is a confound.** The base's GDN projections are not round-to-nearest: re-quantizing
  three of them at 8-bit g64 reproduces only 9% to 16% of the codes, and the published tensors are closer
  to BF16 (relative error 0.0079 to 0.0105 against 0.0097 to 0.0108 for round-to-nearest; checked on
  layer 0 `in_proj_qkv` and `out_proj` and layer 20 `in_proj_z`). So the 4- and 5-bit arms change bits
  *and* rounding. `gdn8rtn` changes only the rounding; it is scored for KL and not timed.
- **oQ3.5h-hc8 already stores GDN near 4 bits** (560 MB of GDN against `gdn4`'s 570 MB). It is the
  same-size reference the brief asks for. It is not the same size as any arm (31.8 GB against 34.7 GB), so
  its row is reported, not graded.

## Gate: does the fused GDN path serve 4- and 5-bit projections?

Read from source in the research oMLX build (46a31ded with this thread's patches), `omlx/patches/qwen35_gdn_prework.py`:
the fused Qwen4 decode plan accepts affine projections of bits {2, 3, 4, 5, 6, 8} and group size {32, 64,
128}, and fuses the four input projections only when they share bits, group size and mode; the tuned
one-row kernel in `row_exact_qmv.py` accepts the same bits. So 4 and 5 bits should be served (Inferred
from code). A source reading is not a run, so it is checked first, before any timing:

- Probe: [`scripts/gdn-plan-probe/`](scripts/gdn-plan-probe/sitecustomize.py) on `PYTHONPATH` of the
  server. It prints one line per GDN layer when its decode and verify plans are built (plan accepted or
  not, and whether the tuned one-row kernels serve the in- and out-projections), and cumulative counts of
  plan lookups that found a plan or none. It changes no result.
- Gate run: `gdn4` and `gdn5`, one short request each with MTP off and with MTP depth 1.
- **Rule.** If any of the 30 GDN layers reports `plan=0` for decode or verify in `gdn4` or `gdn5`, or any
  `decode_none`/`verify_none` count is above zero during decode, that arm falls back to the stock path:
  record it here and stop that arm, with no speed verdict (the HC-floor lesson in
  [`../qwen4-mac/hc-floor-mtp.md`](../qwen4-mac/hc-floor-mtp.md)). The probe stays on during the speed
  run, and the same rule applies to its log.

## Measurements

1. **Quality.** `tools.quant_kl score` against the cached streamed BF16 reference (`qwen4-35b-a3b-bf16-r849378c`,
   32,704 positions: code, prose, tool-call JSON, wikitext; top-64 plus a tail bucket, so a lower bound on
   full KL), for every arm, the base and oQ3.5h-hc8, all in one session. Mean KL and top-1 agreement.
2. **Speed.** `tools.optkit.compare` with arms `base`, `gdn5`, `gdn4`, `head4` and oQ3.5h-hc8, three
   rounds, arm order rotated each round (matched in time), each arm on its own fresh server start. Per arm
   and round: code prompts of 1,024 and 8,192 tokens, 256 output tokens, cold cache, thinking off, greedy;
   first with MTP off, then `mtp_fixed_depth: 1` (one reload). n-gram table resident, SpecPrefill off.
   Peak RSS is sampled. MTP acceptance comes from the server log where available.

       compare --baseline <dir>/Qwen4-35B-A3B-oQ4h-hc8-mtp --candidate <gdn5> <gdn4> <head4> <oQ3.5h-hc8> \
           --rounds 3 --prompt-tokens 1024 8192 --mtp-depths 0 1 --max-tokens 256

3. **Bytes.** The table above.

## Primary metric and reading rule

Primary: median decode tok/s over the three rounds, per arm and cell (MTP off or depth 1 × 1K or 8K), as
the ratio arm / base. Mean KL is the same-session `quant_kl` value.

- **Positive** for an arm in an MTP setting if its ratio is at least 1.05 at both 1K and 8K and its mean KL
  is at most 1.10 × the base's. Reported per MTP setting; the arm's verdict is positive if both settings
  pass, positive with MTP off only or with MTP on only if one passes.
- **Negative** if the ratio is below 1.05 at 1K or at 8K, or KL exceeds 1.10 × base.
- **Expected for `head4`:** its Derived byte saving is 4.4%, below the 5% line, so a pass is not expected.
  It is graded by the same rule and its effect size reported.
- **Validity.** A cell where any arm's three rounds spread more than 3% around their median is marked
  noisy; a pass in a noisy cell needs the ratio's lower edge (worst round of the arm against best of the
  base) to stay above 1.05. A failed gate (above) is **no answer** for that arm.
- **Rounding control.** KL is also reported relative to `gdn8rtn`. If `gdn8rtn`'s mean KL is more than 3%
  above the base's, part of any 4- and 5-bit KL increase is the rounding method, not the bits; the KL
  verdict stands on the base comparison as predeclared, and the split is reported.
- **Same size.** oQ3.5h-hc8's KL, speed and bytes are reported next to the arms. No verdict.

Also reported, not graded: peak RSS, TTFT, MTP acceptance, per-category KL.

**Not established by this run, whatever it shows:** task accuracy (tool calling, coding) of any arm; that
oQ-refined rounding would give the same KL as round-to-nearest at 4 or 5 bits; anything about prompts
longer than 8K, concurrency, or the n-gram table on SSD.

## Machine time

Gate about 10 minutes, KL about 15 minutes (six models, about a minute of scoring each plus loads), speed
about one hour (five arms × three rounds × two loads). Every GPU job goes through the program's GPU-job
wrapper, which pauses the production server and restarts it.

## Result

Run 2026-12-06 on the research build, one 64 GB machine. Gate 22:45 on 2026-12-05, KL session ended 03:37,
speed session 03:38 to 04:13. Graded by [`scripts/grade_gdn_bits.py`](scripts/grade_gdn_bits.py) on
`data/raw/gdn-bits/` and `data/quality/kl-gdnbits-*.jsonl`.

**Verdict: negative for all three graded arms.** Each fails the KL line (at most 1.10 × base). `gdn4` and `gdn5`
pass the speed line with MTP off and fail it with MTP depth 1. `head4` fails both lines.

### Gate

Passed. In the gate and in every speed-session server start of `gdn4` and `gdn5`, all 30 GDN layers built the
fused decode plan with the tuned one-row kernels on the in- and out-projections (`plan=1 in_qmv=1 out_qmv=1`).
All 30 also built the verify plan. In each speed-session start's snapshot at the 40,000th plan lookup, the counts
show `decode_none=0` and `verify_none=0` for these arms, for example `gdn4`: `decode_plan=31900`, `verify_plan=8100` (Observed, probe log
`data/raw/gdn-bits/gate/`, speed-session lines in the server log). In the gate, the exit-time counters printed 0;
the session's periodic lines show the counters do count in the server process. The plans are built only on a
lookup, so the gate's build lines already showed that decode looked them up.

### KL

Same session, 32,704 positions, lower bound on full KL (Measured, one run each).

| arm | mean KL | top-1 | KL / base | KL / `gdn8rtn` |
|---|---:|---:|---:|---:|
| `base` | 0.02820 | 0.8749 | 1.000 | 0.963 |
| `gdn5` | 0.03446 | 0.8711 | **1.222** | 1.176 |
| `gdn4` | 0.04459 | 0.8477 | **1.581** | 1.522 |
| `head4` | 0.04343 | 0.8151 | **1.540** | 1.483 |
| `gdn8rtn` | 0.02929 | 0.8736 | 1.039 | 1.000 |
| oQ3.5h-hc8 | 0.06303 | 0.8268 | 2.235 | 2.152 |

The base reproduces its recorded value (`../qwen4-mac/data/quality/kl-oq4h-hc8.jsonl`: 0.02820, 0.8749).

**Rounding control triggered.** `gdn8rtn` is 3.9% above the base, over the 3% line. So oQ's refined rounding
accounts for part of the 4- and 5-bit increase. Measured against `gdn8rtn`, both still fail: `gdn5` is 1.176 ×
and `gdn4` 1.522 ×. As predeclared, the verdict stands on the base comparison.

Per category, the increase is largest on prose and wikitext. `gdn5`: prose 0.0254 against 0.0207, wikitext
0.0867 against 0.0728. `head4` loses most of its top-1 agreement on prose (0.591 against 0.717). Rows are in the
data files.

### Speed

Median decode tok/s over three rounds, matched in time (Measured). No cell is noisy: every arm's rounds fall
within ±2.0% of their median.

| arm | MTP off 1K | MTP off 8K | MTP 1 1K | MTP 1 8K |
|---|---:|---:|---:|---:|
| `base` | 101.3 | 92.2 | 129.3 | 114.7 |
| `gdn5` | 107.3 (1.059) | 98.2 (1.065) | 129.5 (1.002) | 113.2 (0.987) |
| `gdn4` | 107.4 (1.060) | 99.4 (1.078) | 135.6 (1.049) | 121.5 (1.059) |
| `head4` | 103.2 (1.019) | 94.4 (1.024) | 130.1 (1.007) | 113.8 (0.992) |
| oQ3.5h-hc8 | 112.7 (1.113) | 104.5 (1.134) | 131.1 (1.014) | 119.0 (1.037) |

Ratios to the base are in brackets.

- **With MTP off**, `gdn4` is 6.0% and 7.8% faster and `gdn5` 5.9% and 6.5%. The Derived per-token byte cuts
  are 17.5% and 13.1%, so decode moved by less than half of what bytes alone predict (Derived). This is the
  same pattern as the top-k arms (`topk-reduction.md`).
- **With MTP depth 1**, the arms' greedy outputs differ, and so does acceptance. That makes the MTP-on
  ratios partly a property of the generated text rather than of the kernels. Acceptance, constant across
  rounds:

  | arm | 1K | 8K |
  |---|---:|---:|
  | `base` | 0.868 | 0.841 |
  | `gdn5` | 0.814 | 0.807 |
  | `gdn4` | 0.881 | 0.868 |
  | `head4` | 0.827 | 0.789 |
  | oQ3.5h-hc8 | 0.881 | 0.881 |

  `gdn5`'s lower acceptance is consistent with its MTP-on parity, and `gdn4`'s higher acceptance with its
  MTP-on gain. That link is Inferred: no control isolates acceptance.
- **TTFT** is unchanged within 1% across arms (0.69 to 0.73 s at 1K, 4.93 to 5.16 s at 8K).
- **Peak RSS** is not quoted. MTP-off rows sampled 1.5 to 6 GB, far below the roughly 32 GB of the MTP-on
  rows, which is the same sampling artefact noted in `../qwen4-mac/data/README.md`.

### Same size

oQ3.5h-hc8 is smaller than `gdn4` (31.8 against 34.7 GB). With MTP off it is faster (1.113 to 1.134 × base
against 1.060 to 1.078 ×); with MTP on it is slower (1.014 to 1.037 × against 1.049 to 1.059 ×). Its mean KL is
2.235 × base, against 1.581 × for `gdn4`. No verdict, as predeclared.

### Observed in passing: oQ3.5h-hc8 loses the fused GDN path in 22 of 30 layers

Not predeclared, and recorded as an observation only. The probe also ran on the oQ3.5h-hc8 starts.

- In 22 of its 30 GDN layers, the verify plan is rejected (`plan=0`), and decode runs the four input projections
  without the fused in-projection (`in_qmv=0`).
- In the snapshot at the 40,000th plan lookup of a server start, `verify_none=5940` against `verify_plan=2160`:
  22:8 over 270 verify steps, so the 22 layers found no verify plan on any step. The probe prints its cumulative
  counts each time their total reaches a multiple of 20,000 and the exit-time line never reached the log, so these
  are snapshots, not session totals.
- Cause, from its `config.json`: oQ's plan gives some GDN input projections 5-bit g128 and leaves the others at
  the 3-bit g64 default. Only 8 layers have all four input projections at one setting (4 with all four at 5-bit
  g128, 4 with all four at the default). That is exactly the share-bits condition of the fused path.
- This is the GDN analogue of the HC-floor finding (`../qwen4-mac/hc-floor-mtp.md`). How much MTP-on decode it
  costs is **not established**: no arm here has oQ3.5h-hc8's weights with uniform GDN input bits.

## Not established

- Whether oQ-refined rounding at 4 or 5 bits would pass the KL line. `gdn8rtn` shows rounding is worth about 4%
  of KL at 8 bits; at 4 and 5 bits it was not measured.
- Task accuracy of any arm.
- Why the MTP-off speed-up is less than half the byte cut. Inferred: decode on this build is not bound by weight
  bytes alone. No trace was taken.
- Whether GDN at 6 bits, or 5 bits on some projections only, would fit inside the KL line.

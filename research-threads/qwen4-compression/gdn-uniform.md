# Does giving oQ3.5h-hc8's GDN input projections one bit width per layer restore the fused path, and does that speed up MTP-on decode?

Written 2026-12-06, before any run of this experiment. Arms are built; nothing has been timed or scored.

## Question

[`gdn-bits.md`](gdn-bits.md) observed, without predeclaring it, that the published oQ3.5h-hc8 loses oMLX's fused
GDN path in 22 of its 30 GDN layers. In those layers oQ's bit plan gives some of the four GDN input projections
(`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) 5-bit group 128 and leaves the rest at the checkpoint
default of 3-bit group 64. The fused Qwen4 GDN plan needs all four to share bits, group and mode. The probe showed the
verify plan rejected in those 22 layers (`verify_none` 5,940 against `verify_plan` 2,160 lookups per session), and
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

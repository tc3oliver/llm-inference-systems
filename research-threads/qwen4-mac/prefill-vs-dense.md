# How much faster is Qwen4-35B-A3B prefill than the dense 27B on this machine?

Written 2026-12-05, before any run of this experiment.

## Question

A dense 27B model, Qwen3.8-27B-oQ4e-mtp, computes every parameter for every prompt token, while the
mixture-of-experts Qwen4-35B-A3B activates about 3B parameters per token. At 8K and 32K, the Qwen4 oQ4h-hc8 checkpoint
reaches about 1,630 to 1,650 tok/s (`data/raw/ple-oq4h-hc8.jsonl`). No measurement of the 27B exists in this
repository. How does time to first token (TTFT) on a cold prompt compare, at the same prompt text, on one machine?

## Arms

Research server (research build, oMLX 46a31ded, loopback port 8011), one machine, cold cache before every request,
thinking off, MTP on with the adaptive default depth for every arm, 32 output tokens, prompts of 1K, 8K, 32K and
64K tokens, three rounds (`config/14-prefill-vs-dense.yaml`, run by `scripts/prefill-vs-dense.sh`).

- **dense27b-plain**: Qwen3.8-27B-oQ4e-mtp, SpecPrefill off, ANE prefill off. The architecture comparison.
- **dense27b-prod**: the same checkpoint with the old production prefill settings: SpecPrefill keep 0.2, threshold
  8192, drafter `mlx-community/Qwen3.5-0.8B-MLX-4bit`; ANE prefill sequence 1024, dual ANE, MLP fraction 0.47,
  GDN fraction 0.38, 64 layers. What the old setup did.
- **qwen4-oq4h**: Qwen4-35B-A3B oQ4h-hc8, PLE resident.
- **qwen4-oq4e**: Qwen4-35B-A3B-oQ4e-mtp, PLE resident.

The four arms rotate over three rounds (round 0 in the order above, then reversed, then a third order), so every
arm shares machine time with the others. Each arm switch is a model reload, absorbed by the per-cell warmup. The
64K cells run no warmup, because the 32K cell of the same arm just before them has warmed the kernels.

The 27B settings use this build's own names. The build at 46a31ded accepts them; **whether ANE prefill actually
engages on the research build is not established**, since the setting does not say. SpecPrefill engages only when
the recorded prompt is at least 8192 tokens, and loading the drafter by repo id on the research server has not
been tried. Each is checked after the run (below), not assumed.

## Primary metric

Median TTFT per arm and length, and the median prefill rate, `prompt_tokens / prefill_s`, using the server's own
`prefill_s` and falling back to TTFT only where the server reports none (and saying so). Decode tok/s is
secondary and is over 31 tokens.

## Reading rule

R is the median Qwen4 TTFT over the median 27B TTFT, per length, each Qwen4 arm against each 27B arm.
Each round also gives a paired R (the four arms of a round ran back to back).

- **Validity first.**
  - An arm counts only if the model loaded and applying its settings raised no error (a rejected setting stops the
    run with an HTTP error), and `scripts/check-settings.py` passed the arm's settings against the build before
    the run. `model_settings` in a record is the settings the cell applied, not a readback from the server, so it
    is not evidence that the server honoured them. Where the server log has a line for a setting, it is read
    too.
  - The prompt text is identical across arms, so the TTFT ratio compares the same text. Prompt token counts may
    still differ with the tokenizer: if the medians of two arms differ by more than 10% at a length, report the
    rate in tok/s next to R and do not call R a like-for-like speed ratio.
  - A `dense27b-prod` cell with fewer than 8192 recorded prompt tokens did not trigger SpecPrefill and is read as
    ANE-only.
  - If `dense27b-prod` TTFT at 32K is within 5% of `dense27b-plain`, neither production prefill setting is shown
    to engage on this build, and that arm is not evidence about the old production behaviour.
- R of 0.5 or lower with all three paired R below 0.5: Qwen4 prefills at least twice as fast. Quote R.
- R above 0.5 and up to 0.8, all three paired R at or below 0.8: Qwen4 is faster by a margin that is smaller
  than 2x. Quote R.
- R above 0.8 and below 1.25, or paired R on both sides of the nearer threshold: no meaningful difference at
  n = 3.
- R of 1.25 or higher: Qwen4 prefills more slowly.
- Otherwise (an R exactly on a threshold with paired R on both sides, or any case the bands above do not
  settle): report R and the paired R, and give no verdict.
- A length with fewer than three paired rounds has no answer. The four lengths are read separately; there is
  no pooled number.

## Quality guard

SpecPrefill drops prompt tokens chosen by a draft model, so `dense27b-prod` is faster only by being approximate.
Its TTFT is reported as the cost of the old production setting, never as the 27B's prefill speed, and no
accuracy claim is made for it here. TTFT of the other three arms is exact prefill.

## Limits

One machine, three repeats, c1, one generated code prompt per length, 32 output tokens. The research build is
not the old production release, so the 27B numbers are for this build with these settings, not for
the deployment that was slow. Other services share the machine and are not controlled. This measures prefill
only; Qwen4's decode and quality against the 27B are not compared here.

## Outcome, 2026-12-05

Run on the research server, build 46a31ded, one M4 Max, 12 records per arm (four lengths, three rounds), graded by
`scripts/grade/prefill_vs_dense.py` on `data/raw/prefill-vs-dense/`. Nothing in the rule above was changed.

**Validity.** The four arms' applied settings match their values (`model_settings` is what each cell applied, not a
readback; **Observed**). The server log shows what the settings alone do not: the ANE prefill programs compiled at load
(64 MLP and 48 GDN procedures, sequence 1024), the 0.8B drafter loaded by its repo id, and SpecPrefill engaging at
32K and 64K only (**Observed**). Prompt token counts differ by 4.2% to 5.2% between the two families, inside the 10%
limit, so R compares like with like. The `dense27b-prod` 8K cell recorded 8,059 tokens, under the 8,192 threshold,
so SpecPrefill did not run there, which the rule says to read as ANE-only (the other production settings still applied). At 32K `dense27b-prod` is 0.18 of `dense27b-plain`, far outside the
5% band, so a production prefill setting does engage on this build. All cells were cold (`cached_tokens` 0).

**R, Qwen4 median TTFT over the 27B median** (the range is over the three paired rounds, both Qwen4 arms together;
**Measured**, arms interleaved in time):

| length | vs dense27b-plain | verdict | vs dense27b-prod | verdict |
|---|---|---|---|---|
| 1K | 0.169 to 0.170 (0.168 to 0.172) | at least 2x faster | 0.216 to 0.218 (0.216 to 0.220), no SpecPrefill | at least 2x faster |
| 8K | 0.168 to 0.169 (0.168 to 0.169) | at least 2x faster | 0.206 to 0.207 (0.205 to 0.207), no SpecPrefill | at least 2x faster |
| 32K | 0.155 (0.155 to 0.156) | at least 2x faster | 0.857 to 0.861 (0.857 to 0.863), SpecPrefill | no meaningful difference |
| 64K | 0.139 to 0.140 (0.139 to 0.140) | at least 2x faster | 0.787 to 0.792 (0.785 to 0.794), SpecPrefill | faster, by less than 2x |

Median TTFT in seconds, 1K / 8K / 32K / 64K (**Observed**): dense27b-plain 4.25 / 30.77 / 134.85 / 308.9;
dense27b-prod 3.32 / 25.1 / 24.3 / 54.6; qwen4-oq4h 0.72 / 5.19 / 20.96 / 43.2; qwen4-oq4e 0.72 / 5.16 / 20.85 / 43.0.
Prefill rate, recorded prompt tokens over server `prefill_s`: Qwen4 about 1,550 to 1,650 tok/s at every length, the
plain 27B 256 / 262 / 236 / 206 tok/s, falling as the prompt grows (**Derived**). oQ4h-hc8 and oQ4e agree within 1.1%
at every length. The rounds agree to within 1% for every arm, so the spread above is small by any reading.

**Reading.** Against the plain dense 27B, Qwen4 prefills about 6x to 7x faster at every length from 1K to 64K, and the
gap widens with length. The `dense27b-prod` arm is reported separately because SpecPrefill is approximate: at 32K and
64K it scores the prompt with the 0.8B drafter and prefills only the 20% of tokens it selects (6,368 of 31,840 and
12,746 of 63,690; **Observed** in the log), so its TTFT reflects prefilling a fifth of the prompt, not the 27B's
prefill speed. Against it, Qwen4 is still 4.6x to 4.9x faster at 1K and 8K (SpecPrefill not running), a difference the rule calls
no meaningful difference at 32K (0.86), and 1.3x faster at 64K (0.79). That the large `dense27b-prod` gain at 32K
and 64K comes from SpecPrefill and not from ANE prefill is **Inferred**: the production settings before SpecPrefill engages gave 22% and 18% at 1K
and 8K, the log's scoring plus sparse-prefill times (5.1 s + 19.2 s at 32K) add up to the
TTFT, and the two were never run apart at 32K or 64K.

Secondary, decode, over 31 tokens with MTP on (**Observed**, not graded): Qwen4 decoded about 50 to 124 tok/s and the
27B about 29 to 87 tok/s depending on length, with the Qwen4 median higher at every length.

**Not established.**
- Whether SpecPrefill degrades the 27B's output: no quality was measured, and no claim is made about it.
- Whether the old production deployment reproduces these `dense27b-prod` numbers: this is the research build, not that release.
- Anything about quality, long-output decode or concurrency for Qwen4 against the 27B.
- Whether another prompt shape changes the ratio: one generated code prompt per length.
- The 64K cells ran no warmup (as predeclared); the 27B 64K decode rate varies between rounds (17.7 to 37.6 tok/s for `dense27b-prod`), and the cause is not identified. It does not enter TTFT.

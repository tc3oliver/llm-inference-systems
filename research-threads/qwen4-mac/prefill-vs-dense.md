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
- **dense27b-prod**: the same checkpoint with the old production prefill settings from
  the old production prefill settings: SpecPrefill keep 0.2, threshold
  8192, drafter `mlx-community/Qwen3.5-0.8B-MLX-4bit`; ANE prefill sequence 1024, dual ANE, MLP fraction 0.47,
  GDN fraction 0.38, 64 layers. What the owner experienced.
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
Its TTFT is reported as the production setting's cost to the owner, never as the 27B's prefill speed, and no
accuracy claim is made for it here. TTFT of the other three arms is exact prefill.

## Limits

One machine, three repeats, c1, one generated code prompt per length, 32 output tokens. The research build is
not the old production release, so the 27B numbers are for this build with these settings, not for
the deployment that was slow. Other services share the machine and are not controlled. This measures prefill
only; Qwen4's decode and quality against the 27B are not compared here.

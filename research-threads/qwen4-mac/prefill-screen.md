# Does any model setting speed up Qwen4 prefill on an M4 Max?

**Status (2026-12-09): no valid run on oQ4h-hc8 (oMLX refused expert offload there, so the screen moved to oQ4e); the thread's index lists it as pending. Nothing is running.**

Written 2026-12-05, before any run of this experiment.

## Question

A cold 32K-token prompt takes about 20 s to first token on oQ4h-hc8, and an 8K prompt about 5 s: roughly 1,630 to
1,650 tok/s at both lengths, offload on or off (`data/raw/ple-oq4h-hc8.jsonl`, medians of three). Does any
per-model oMLX setting change that, and is it worth a full experiment?

The source read behind the arm choice (oMLX upstream main 020e17c5, read-only):

| Setting | Default | Range | Where | Per-model, harness can set | Verdict |
|---|---|---|---|---|---|
| `prefill_step_size` | 2048 | any | `scheduler.py:2106` | no, `SchedulerConfig` only; not in `settings.py` | not screenable |
| wide Qwen4 prefill step | 8192 when active | on or off | `scheduler.py:757`, `:3716` | no, derived | see next row |
| `moe_expert_offload_enabled` + `_resident_fraction` | false, 0.25 | (0, 1] | `model_settings.py:588`, `:589` | yes | **screened** |
| `a8_prefill_enabled` | off | on/off | `model_settings.py:584` | yes | excluded: INT8 tensor kernels, M5 and newer |
| `qwen35_ane_prefill_*` | off | various | `model_settings.py:132` | yes | excluded: no ANE backend for `qwen4_*` model types |
| `specprefill_enabled`, `_keep_pct` (0.1 to 0.5), `_threshold` | off | | `model_settings.py:592` | yes | excluded, see Quality guard |
| `turboquant_kv_enabled` | false | | `model_settings.py:542` | yes | excluded, lossy KV |
| `prefill_priority`, `concurrent_priority`, `chunked_prefill` | context, balanced, false | | `settings.py:356` | no, global `settings.json` | inert: the decode-fairness controls act only while another request decodes, the memory guard only under pressure |

The wide step is the lead. `_detect_qwen4_wide_prefill_step` returns 8192 for Qwen4-Exp only when the host has
NAX tensor units (M5) with 64 GB or more, **or** when MoE expert offload is active (`scheduler.py:3737`). An M4
Max has no NAX, so the default there is the 2048 step, and turning the offload wrapper on is the only per-model
way to reach 8192. The comment at that line gives the intent: a wider step feeds each expert more rows per GEMM.
That a wider step is faster on this machine is **Inferred** from the source, not measured; the server does not
log which step it chose, so no arm can check it directly.

## Arms

One server build and the oQ4h-hc8 checkpoint, thinking off, MTP off, SpecPrefill off, `qwen4_ple_ssd_offload`
false, 32 output tokens (TTFT is the metric; the other grids use 128 or 256), cold cache, 8K and 32K prompts,
three repeats per cell (`config/09-prefill-screen.yaml`).

- **default**: `moe_expert_offload_enabled` false.
- **moe-f1.0**: offload enabled, resident fraction 1.0. If the wrapper keeps every expert resident at 1.0, this
  isolates the step change from any expert streaming.
- **moe-f0.5**: offload enabled, half of each layer's experts resident. Experts are streamed, so this arm shows
  whether the wide step survives real streaming.

The arm order rotates over three rounds (a Latin square), so the arms share machine time.

## Primary metric

TTFT per request, as in the other grids. Server `prefill_s` is read alongside it and not substituted for it.

## Reading rule

For each length, the ratio is arm median TTFT over default median TTFT, and each round also gives a paired ratio
(the three arms of one round ran back to back).

- **Validity first.** An arm counts only if the settings readback shows its values and the model loaded without
  the runtime forcing a different state. An arm that fails to load, or reads back differently, is not that arm.
- Median ratio 0.90 or lower and all three paired ratios below 1: a real prefill gain worth a full experiment,
  with decode speed and memory measured next (the wrapper can cost decode speed; this screen does not measure
  that, since 32 output tokens are too few).
- Median ratio between 0.95 and 1.05, or paired ratios that disagree in sign: no detectable effect at n = 3.
  Say so; do not read a trend into it.
- Ratio 1.05 or higher: the setting slows prefill.
- If both moe arms are no faster than default, the wide step either did not engage or does not help here, and the
  screen cannot say which. It does not show that a wider step is useless.

## Quality guard

MoE expert offload loads the same weights and is expected to be exact, but this is **not established** here:
`record_output` is false and no quality number is taken. Any arm that wins is followed by the `evals/` subset
(gsm8k and tools at greedy decoding, n = 50) against the default before the card or any claim uses it.

SpecPrefill is excluded rather than screened. It drops prompt tokens chosen by a draft model, so it is
approximate by construction, needs a draft model that this thread has not chosen, and must be judged on
accuracy first and speed second. A screen of TTFT alone would reward it for the wrong reason. It needs its own
predeclaration with a quality arm.

## Limits

One machine, one checkpoint, three repeats, two prompt lengths, c1 only. Other services share the machine and
are not controlled. Throughput at the two lengths is already flat, so a gain would appear as a lower constant,
not a different slope; the screen cannot tell which part of prefill (attention, expert GEMMs, the gather)
a gain comes from.

## Changes

2026-12-05, before any run of this experiment. Two readings of the rule above are fixed here so the grader
(`scripts/grade/prefill_screen.py`) cannot choose them after seeing data.

- "No faster than default" means a median TTFT ratio of 1.0 or higher at every length. An arm 3% faster is
  faster, though not a gain. The wide-step note fires only when both offload arms are valid, have all three
  paired rounds, and are no faster in this sense.
- "Gain" requires all three paired rounds to be present as well as a median ratio of 0.90 or lower and every
  paired ratio below 1. An arm with fewer paired rounds has no answer, not a gain.

2026-12-05, after job f failed and before any valid run. The first attempt ran on oQ4h-hc8 and stopped with HTTP 400 on
the first offload cell: oMLX 46a31ded's `moe_offload_compat` refuses MoE expert offload for any oQh checkpoint
except DeepSeek V4.1 ("MoE expert offload does not read oQh experts of this model type"). Both offload arms are
therefore impossible on oQ4h-hc8, and no setting on that checkpoint reaches the wide step through this route.

- The screen runs on **Qwen4-35B-A3B-oQ4e-mtp** instead, which the same check accepts. Arms, cells, metric and
  reading rule are unchanged. The wide-step lever is in the scheduler, not the checkpoint, but oQ4e is a
  different checkpoint, so a result here is **not** a result for oQ4h-hc8. A gain on oQ4e would not give the oQh
  cards a setting to recommend, since the route is closed to them.
- The first attempt wrote two rows to `data/raw/prefill-screen-oq4h-hc8.jsonl`, the default arm in round 0 (8K
  and 32K cold, TTFT 5.00 s and 20.08 s). They were discarded and not committed: they are not part of this
  screen. The oQ4e run writes `data/raw/prefill-screen-oq4e.jsonl`.
- `scripts/check-settings.py` runs each cell's settings through the build's own validators, including this
  offload check, with no server. It reproduces the 400 on oQ4h-hc8 and passes all three arms on oQ4e.

2026-12-05, before any valid run. The validity rule above says an arm counts only if "the settings readback shows
its values". The harness has no such readback: `model_settings` in a record is the settings the cell applied
(`harness/run.py`), not what the server reports. The evidence for an arm's validity is instead:

- the model loaded and applying the settings raised no error (a rejected setting stops the run with an HTTP error,
  as it did on oQ4h-hc8);
- `scripts/check-settings.py` passed the arm's settings against the build's own validators before the run;
- any server log line for the setting, read after the run. The wide prefill step itself is not logged, so no line
  can confirm it engaged.

Nothing else in the rule changes.

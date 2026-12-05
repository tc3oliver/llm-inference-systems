# Can MTP settings recover the prose speed-up, and why is the adaptive setting erratic?

Written 2026-12-05, before any run of this experiment.

## Question

On oQ4h-hc8, `mtp_fixed_depth: 1` accepts 0.80 to 0.82 of drafts on code and 0.66 to 0.67 on prose
(`release/notes-oq4h-hc8.md`, MTP speed). On oQ3.5h-hc8 the adaptive setting (`mtp_adaptive_max_depth: 3`)
swung from round to round: decode 119.0 against 106.2 tok/s on prose at 1K between rounds, with acceptance
0.700 against 0.481 (`data/raw/mtp-oq3.5h-hc8.jsonl`), while fixed depth 1 repeated to within 2.5% with the same
acceptance to three digits in every round. Two questions: does any setting beat fixed depth 1 on prose, and is
the adaptive spread the controller or the machine?

## What the oMLX source says (upstream main 020e17c5; read from code, nothing run)

Paths are in the oMLX checkout. Qwen4 is served by the vendored `qwen4_exp` model and the shared Lightning MTP
loop in `omlx/patches/mlx_lm_mtp/batch_generator.py`.

- **Settings that reach the loop.** Three: `mtp_enabled`, `mtp_fixed_depth`, `mtp_adaptive_max_depth`
  (`omlx/model_settings.py:614-623`). A fixed depth wins over the adaptive ceiling and skips the controller
  (`omlx/utils/model_loading.py:1087-1099`). With neither set, Qwen4 takes the 3 default of the generic branch
  (inferred: no Qwen4 branch in that chain). Hard cap: `MAX_LIGHTNING_MTP_DRAFT_TOKENS = 8`
  (`model_settings.py:39`).
- **Acceptance threshold.** None exists. Greedy verify keeps a draft when it equals the argmax of the target's
  row (`batch_generator.py:1752-1757`); sampled requests use the Leviathan/Chen ratio against the draft
  distribution (`:880-892`). So there is no acceptance knob.
- **Draft sampling.** A greedy target gives greedy drafts (`_resolve_draft_sampler`, `:3076-3099`). A sampled
  request drafts at the request's own temperature, top-p and top-k; the 0.6 / 0.95 / 20 constants
  (`:3071-3073`) apply only to samplers without metadata. The request temperature is therefore the only
  sampling knob, and the benchmark at temperature 0 has never exercised it.
- **Controller parameters** are class constants, not settings (`_DepthController`, `:2708-2745`): acceptance EMA
  weight 0.08, cost EMA horizon 400 ms, probe period 1000 ms, probe length 4 cycles, probe duty 0.15, probe
  margin 1.15, switch hysteresis 1.03, exit margin 1.15 over 16 losing cycles. Changing them needs a runtime
  change in the fork; this repository cannot.
- **Verify window** is depth + 1 rows. Qwen4 sets `_omlx_mtp_row_exact_verify`
  (`vendor/.../qwen4_exp/language.py:5144`), so each verify row runs a serial-decode arithmetic and greedy output
  equals MTP-off output (`batch_generator.py:52-65`). That is why fixed-depth acceptance repeats exactly.

### How the adaptive controller picks a depth, and why it can differ between identical runs

Read from code (`:2644-3066`): per depth it scores expected tokens per millisecond,
`(1 + p1 + p1*p2 + ...) / t_est(d)`, where `p` is an acceptance EMA per draft position and `t_est` is a
wall-clock EMA of cycle cost per depth. It starts with a warmup sweep from the ceiling down to 1, then three
plain steps at depth 0, and keeps the best score. Every one of these ingredients except `p` is measured
wall time:

1. The cost EMA decays by elapsed milliseconds, not by cycles (`_time_alpha`, `:2891`).
2. Probes of a rival depth fire on a wall-clock cadence (`:2872-2889`), so which cycles run at which depth
   depends on how long earlier cycles took.
3. The departure to the plain step requires 16 losing cycles (`EXIT_STREAK`) and a handoff measures a loop tax
   against the standard decoder (`:2564-2641`), also timed.
4. The depth is switched on a 3% score difference (`HYSTERESIS`), small next to the roughly +/-10% single-cycle
   noise the source itself cites (`:2913`).

So two identical requests see different cycle timings and can walk different depth sequences; since acceptance
per cycle depends on the depth, the aggregate acceptance moves with it. Observed here: fixed depth 1 returned
the same acceptance in all three rounds in all eight cells of both models (for example 0.871 three times on
oQ3.5h-hc8 code at 1K), while adaptive acceptance ranged 0.481 to 0.700 on oQ3.5h-hc8 prose at 1K. That the
range comes from the controller's timing sensitivity is **Inferred**: three rounds, no control that holds timing
fixed. This study provides the control (below).

### Does the draft head see the HC and PLE features?

Read from code (`vendor/.../qwen4_exp/language.py`):

- **HC: yes, in full.** The head takes the backbone's four raw residual streams before the final mixer
  (`:5001-5003`), normalises them (`pre_fc_norm_hidden`, width `hc_count * hidden`), projects each with a shared
  `fc_hidden` and adds the projected token embedding (`fuse_inputs`, `:5062-5088`). Its own decoder layer runs
  with hyper-connections and its own mixer (`:5056-5060`, `Qwen4ExpMTPModule.__call__`).
- **PLE: not in the head's own layer.** The head layer is built with `ple_layer_ids=[]` (`:5054`), so the
  n-gram embedding that the backbone injects at its layer index 1 is absent from the head's layer. The streams it
  reads were already produced by a backbone that had it.
- It is a single sparse-attention layer with its own cache (`make_mtp_cache`, `:5297`) and its own expert
  count, optionally smaller than the backbone's (`mtp_num_experts`, `:5043-5051`).

**Hypothesis, not a finding:** a one-layer head drafting from a 4-stream state would lose more on text where the
next token depends on features the missing PLE layer adds, which would be n-gram-like context and would favour
prose. Nothing here tests it, and a quantity pointing the other way is on record: acceptance on code at fixed
depth 1 was 0.871 on oQ3.5h-hc8 and 0.798 on oQ4h-hc8, so a higher-precision backbone did not raise it, and the
head's own quantization was not compared. This screen cannot test the hypothesis; it only measures what settings
change.

## Arms

oQ4h-hc8 only, one server build, table resident, thinking off, 256 output tokens, warm cache, 1K prompts of
kind code and prose (`config/11-mtp-tuning.yaml`; prompts and seeds as in `02-mtp-grid.yaml`). Four rounds, every
arm once per round, arm order rotated one place per round, so each arm holds each position once.

| arm | change from the one above it in this list |
|---|---|
| `off` | MTP disabled (the ratio base) |
| `fixed1` | `mtp_fixed_depth: 1` (the recommendation on the card) |
| `adapt2` | adaptive controller, ceiling 2 |
| `adapt3` | adaptive controller, ceiling 3 (the erratic one) |

One factor: the depth policy (`fixed1`, `adapt2`, `adapt3`). Depth 2 and 3 fixed were already measured in the earlier grid and are not repeated. The controller
constants cannot be varied from a config; they are listed above as candidate runtime changes.

## Reading the result

Primary metric: decode tok/s, as a ratio to `off` in the same round; acceptance and the per-round values are
logged for every cell and reported beside it.

- **Controller instability.** For each `adapt*` cell, take the spread of acceptance and of decode ratio across
  the four rounds. If the acceptance spread is more than 0.05 while `fixed1`'s is below 0.01, the swing comes
  from the controller (it changes which depth runs) and not from the machine. If `fixed1`'s decode ratio spreads
  as widely as the adaptive one, the machine is the cause and the earlier reading was noise.
- **Does any setting beat `fixed1` on prose?** Only if its median ratio is at least 3% higher *and* it is higher
  in at least three of four rounds. 3% is the size of the controller's own hysteresis and about the round-to-round
  spread of `fixed1` in the existing data. Anything inside that is reported as level.
- If no arm beats `fixed1` on prose, the card's recommendation stands and the 0.66 acceptance is a property of the
  head on this content, which only a head-side change (not a setting) could move.

## Not covered

- Request temperature: the draft sampler follows it (see above), so sampled prose may accept differently from
  the greedy 0.66. That is a separate question and not run here.
- Controller constants, the draft head's weights and the verify path: runtime or checkpoint changes, in the fork.
- Other prompt lengths, thinking on, concurrent requests: the 8K behaviour was not erratic at this scale.
- A second model: oQ3.5h-hc8 showed the swing, oQ4h-hc8 less so. This screen runs oQ4h-hc8 because the card's
  recommendation concerns it; the instability reading is the part least likely to transfer.

## Changes

**2026-12-05, before any run.** Reload cost. The depth keys are read once when the engine is built and are part
of the engine's settings signature, so changing them reloads the model
(`omlx/engine_pool.py:1345-1351`, `omlx/admin/routes.py:3832`); the harness reloads whenever consecutive cells
differ in settings (`harness/run.py:413`). The first design (five arms, five rounds) needed 24 reloads. Now: the
`fixed1-t6` arm is dropped (temperature is not a load-time setting, but it is a separate question) and there are
four rounds, which keeps the Latin square balanced (4 arms, 4 rounds) and needs 15 reloads. The "at least four of
five rounds" requirement became "at least three of four".

**2026-12-05, before the run (grader, `scripts/grade/mtp_tuning.py`).** Two readings the rules above leave open are fixed
here, before any data exists. (1) If an adaptive arm meets both the "controller" condition (acceptance spread above
0.05 while `fixed1`'s is below 0.01) and the "machine" condition (`fixed1`'s decode-ratio spread at least as wide as the
adaptive arm's), the reading is "machine": the rule names that case as the one that overrides. (2) An adaptive arm
whose decode ratio does not spread at all across the four rounds has nothing to explain and is read as "neither", not
"machine", even though `fixed1`'s spread is then trivially at least as wide. Spread means maximum minus minimum over the
four rounds. "Beats `fixed1`" is the arm's median ratio divided by `fixed1`'s median ratio, at least 1.03, with the arm
above `fixed1` in at least three of the four rounds; prose decides, and code is reported with the same rule for
information only.

## Result

Recorded 2026-12-05. Source: `data/raw/mtp-tuning-oq4h-hc8.jsonl`, 32 rows (4 arms x 2 kinds x 4 rounds), graded by
`scripts/grade/mtp_tuning.py` with the rules above, unchanged. Decode ratio to `off` of the same round and kind,
per round (rounds 0 to 3), and the median:

| arm | prose ratio | prose accept | code ratio | code accept |
|---|---|---|---|---|
| `fixed1` | 1.157 1.165 1.160 1.145, median 1.158 | 0.671 in every round | 1.301 1.352 1.333 1.339, median 1.336 | 0.798 in every round |
| `adapt2` | 1.141 1.149 1.123 1.131, median 1.136 | 0.664 0.664 0.652 0.615 | 1.385 1.448 1.410 1.388, median 1.399 | 0.719 in every round |
| `adapt3` | 1.088 1.090 1.083 1.080, median 1.085 | 0.556 0.553 0.553 0.557 | 1.283 1.353 1.283 1.342, median 1.312 | 0.746 0.722 0.706 0.722 |

- **Measured (prose, the predeclared question).** No setting beats `fixed1`. `adapt2` is 1.9% below it and lower in
  all four rounds; `adapt3` is 6.3% below it, also in all four. The card's recommendation stands for prose.
- **Measured (code, reported for information; the rule decides on prose).** `adapt2` is 4.7% above `fixed1` in all
  four rounds, which meets the 3% and three-of-four rules read on code. `adapt3` is 1.8% below it. So the one setting
  that wins anywhere is the adaptive ceiling 2 on code, where its acceptance (0.719) is lower than `fixed1`'s
  (0.798) and its decode is higher: it spends the lower acceptance on a second draft. **Inferred:** that
  is the mechanism; no control isolated it. This is a single prompt of one kind at 1K, one model.
- **Measured (instability).** `fixed1`'s acceptance did not move in any round in either kind. Adaptive acceptance
  moved by more than 0.01 only on `adapt2`/prose (0.615 to 0.664, spread 0.049, just under the 0.05 threshold) and `adapt3`/code
  (0.706 to 0.746, spread 0.040). The rule reads `adapt2` (both kinds) and `adapt3`/code as "neither" and
  `adapt3`/prose as "machine": its decode ratio spread is 0.010, narrower than `fixed1`'s 0.020, so there was
  nothing erratic to explain. The 0.97x to 1.16x swing seen on oQ3.5h-hc8 did not reproduce on oQ4h-hc8: the widest
  adaptive spread here is 0.070 (`adapt3`/code), and it is not wider than that of `fixed1` by much (0.051).
  **Not established:** whether oQ3.5h-hc8 would swing again; this screen did not run it.
- **Round 0.** In round 0 `off`/code decoded 101.7 tok/s against 97.5 to 99.9 in rounds 1 to 3 (2% to 4% higher), the
  first cell of the session, so every code ratio in round 0 is pulled down a little (`fixed1` 1.301 against 1.339
  to 1.352). The prose `off` row of round 0 (101.4) is 0.3 tok/s above the others (100.2 to 101.1). Dropping round 0, the
  prose medians are `fixed1` 1.160, `adapt2` 1.131, `adapt3` 1.083 and the code medians 1.339, 1.410, 1.342:
  no verdict changes.
- **Not established.** Why `adapt3` on prose accepts only 0.556 against `fixed1`'s 0.671 (it drafts deeper, and a
  rejected second draft lowers the per-cycle rate; this is **Inferred** from the depth choice and was not read off
  a per-depth log). Whether the draft head, not a setting, caps prose acceptance: no setting tested raised it.

Consequence for the card: keep `mtp_fixed_depth: 1` as the single recommendation. A code-heavy user could try
`mtp_adaptive_max_depth: 2`, which this run reports at 1.40x against 1.34x on one code prompt at 1K; the code arm was
not a predeclared decision, that is not a measurement of code in general, and it is not on the card.

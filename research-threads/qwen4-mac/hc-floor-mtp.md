# Does the HC precision floor change MTP-on decode, and why?

Written 2026-12-05, before any run of this experiment.

## Question

jundot/omlx#6000 pins the hyper-connection (HC) projections of a Qwen4 checkpoint to 8-bit, group size 64, so they
stay eligible for `hc_fused`. With MTP off, `data/raw/hc-floor-pair/` compares oQ3.5e with oQ3.5e-hc8. With MTP on,
`decode-path-map.md` reads the code as follows: when `hc_fused` rejects the HC projections, MTP also disables the
compiled HC `_forward` and the exact hybrid projection, so every HC call falls to the eager `_forward`, about
81 calls per token. That is a reading of source (Inferred), not a measurement. This run times MTP depth 1 on the
same two checkpoints and counts which path serves each HC call.

## Arms

The same two checkpoints and revisions as `data/raw/hc-floor-pair/`, one server build, MTP fixed depth 1,
thinking off, 256 output tokens, cold cache, code prompts of 1K and 8K tokens, offload off
(`config/13-hc-floor-mtp1.yaml`), three rounds.

- **oQ3.5e**: HC projections as the quantizer left them.
- **oQ3.5e-hc8**: HC projections 8-bit, group size 64.

`scripts/model-pair.sh` runs the rounds and alternates the model order each round, so the arms share machine time.
The server is started with `scripts/hc-fused-probe` on `PYTHONPATH` in the launching shell. The probe prints
cumulative counts of HC calls by serving path, with a timestamp, to the server log; it does not change any result
or timing the harness records.

## Primary metric

Median decode tok/s per cell, over the three rounds, and the ratio oQ3.5e-hc8 over oQ3.5e per prompt length.

Also reported, not graded:

- **Acceptance** per build, from the MTP log line, median per cell.
- **Dispatch** per build: the share of HC calls served by `hc_fused` (`fused`, `prefill`, `dense`) against
  `fallback`, from the difference of cumulative probe lines across each arm's time window. The window edges are
  coarse (one line per 2000 calls), so read proportions, not exact counts.

## Reading the result

- **Validity first.** A cell counts only with `reasoning_tokens` 0 and `mtp.accept_rate` populated on every row. If
  the probe prints no line, the result carries no dispatch claim.
- A ratio of 1.03 or more, or 0.97 or less, counts as an effect, in either direction. Between those, no effect is
  claimed. A slowdown of the hc8 build is reported as a slowdown.
- If the ratio shows an effect and the probe shows `fallback` high for oQ3.5e and near zero for oQ3.5e-hc8, the
  mechanism in the question is consistent with the numbers (Inferred; no control isolates it). If it shows an
  effect with no dispatch difference, the code reading does not explain it and the page says so.
- If there is no effect and the dispatch differs, that is reported as dispatch that does not cost decode time.
- Acceptance is compared only to flag a difference between builds; a different acceptance is a different
  workload, so it qualifies the ratio rather than explaining it.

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

## Result (2026-12-05)

Data: `data/raw/hc-floor-mtp1/` (12 rows, 6 per build, three rounds, model order alternating), oMLX 46a31ded for
both builds, MTP fixed depth 1, 256 output tokens on every row, `reasoning_tokens` 0 on every row, `accept_rate`
populated on every row.

| Cell | oQ3.5e decode tok/s | oQ3.5e-hc8 decode tok/s | Ratio hc8 / oQ3.5e | Ratio without round 0 |
| --- | --- | --- | --- | --- |
| 1K | 142.4 | 160.2 | 1.125 | 1.132 |
| 8K | 124.4 | 134.4 | 1.081 | 1.078 |

Medians of three (Measured; the arms alternate within every round). Both ratios are above 1.03, so by the rule
there is an effect: with MTP on, oQ3.5e-hc8 decodes 12.5% faster at 1K and 8.1% faster at 8K. The verdict is
the same with or without round 0.

Pooled acceptance (accepted over drafted, three rounds): oQ3.5e 0.865 at 1K and 0.888 at 8K, oQ3.5e-hc8 0.914
and 0.916. The builds accept different shares of drafts, so the ratio compares two slightly different
workloads, as the rule says; this run cannot say how much of the gap acceptance accounts for.

Dispatch (Observed, from the probe's cumulative lines differenced across each build's time windows, totals in
`data/raw/hc-floor-mtp1/dispatch-probe.json`; the window
edges are coarse, so these are proportions):

| Build | HC calls | `hc_fused` (decode + prefill) | Fallback (`_forward`) |
| --- | --- | --- | --- |
| oQ3.5e | 116,000 | 54.2% | 45.8% |
| oQ3.5e-hc8 | 122,000 | 98.9% | 1.1% |

`eager_forward` equals `fallback` for both builds, so the fallback that ran was the eager `_forward`, never the
compiled one. `dense_forward` served no call in either build. The oQ3.5e fallback share is close to the 113 of the 242
decoder HC projections that are 3-bit (the figure on the cards), which fits `hc_fused` rejecting those layers.

The rule's mechanism case applies: an effect, with `fallback` high for oQ3.5e and near zero for oQ3.5e-hc8, is
consistent with the numbers (Inferred; no control isolates it, and the acceptance difference stays alongside).

Context, not a matched pair: the MTP-off medians in `data/raw/hc-floor-pair/` (a different session) give
118.8 and 106.9 tok/s for oQ3.5e and 141.3 and 124.1 for oQ3.5e-hc8 at 1K and 8K, ratios of 1.19 and 1.16. Read
against the table above, the gap is smaller with MTP on, but the two sessions were not run alongside each
other, so that comparison carries no grade.

Not established: that the speed difference comes from the dispatch difference alone; that it holds at lengths
or depths other than those run; that the probe's own counters cost nothing (both builds carried it, so the ratio
is read as unaffected to first order, and the absolute tok/s may sit slightly under an unprobed server's).
Prompt lengths were approximated at 4 characters per token, as in the other pair runs.

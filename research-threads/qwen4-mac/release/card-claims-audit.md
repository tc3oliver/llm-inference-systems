# Model card claims audit

Written 2026-12-05, before the verification runs below. The owner's rule for the cards is
simple: verify every claim, and remove any claim that cannot be verified.
This file lists every claim on the oQ4h-hc8 card (and the matching ones on oQ3.5h-hc8)
that was not backed by a run, together with what will back it or why it goes.

| claim on the card | status before | action |
|---|---|---|
| "with vision kept" | weights present; no image request was ever scored | score a seeded synthetic vision task (count, read digits, name a colour) on oQ4h-hc8, oQ3.5h-hc8 and oQ4e; report the score, or drop the claim if it fails |
| Quick start recommends `qwen4_ple_ssd_offload: true`, "Memory and Speed below show the measured effect" | oQ4h-hc8 was only timed with offload off | run `config/03-ple-offload-grid.yaml` on oQ4h-hc8 (offload on vs off, 1K/8K/32K, cold and warm) |
| "22.4 GB stays resident with SSD N-gram Offload" | weight-file arithmetic | keep as weight size (Derived from the files, which is exact), and add the sampled memory of the offload run |
| 32 GB and 48 GB Mac rows, "Memory tiers" | arithmetic against 75% of RAM; never run on those machines | remove the fit claims; state the measured memory on the 64 GB test machine and let readers compare |
| "Use oMLX at or after commit `46a31ded`", Compatibility "or later: Yes" | only `46a31ded` was run | load and score both oQh checkpoints on current oMLX main; if that passes, name both commits; otherwise name only `46a31ded` |
| Decode-gap mechanism paragraph ("Inferred", "Not reconciled") | partly inferred | remove from the card; the measured speed stays, and the analysis stays in this repository |
| "Batched serving and longer outputs are not measured" | true | keep as a limitation |

Anything on the card not listed here already has a run behind it in `data/`.

## Changes

**2026-12-05, before the memory runs.** The owner chose to verify the 32 GB and 48 GB rows
by emulation, not to drop them. `config/06-memory-cap.yaml` runs a 32K-token cold request with
oMLX's memory guard pinned at 21 GB (two thirds of 32 GB) and at 32 GB (two thirds of 48 GB),
for oQ3.5h-hc8 and oQ4h-hc8, offload on and off. Apple does not document the default GPU
budget per RAM size; community reports put it near 75%, so two thirds is the conservative
choice. A row stays on a card only if its cell passed (every repeat completed with 256 output
tokens and the server log shows the pinned ceiling). The card then says it was emulated with a
memory cap on a 64 GB Mac, and names the cap.

**2026-12-05, HC floor speed on the oQ3.5h card.** The notes now give the floor's decode effect,
measured on the oQ3.5e build: 16.1% to 18.9% faster with MTP off (`data/raw/hc-floor-pair/`,
medians at 1K, 8K and 32K) and 8.1% to 12.5% faster with MTP depth 1 (`data/raw/hc-floor-mtp1/`,
1K and 8K). Both are matched pairs, run in separate sessions. They are not timed on oQ3.5h-hc8 itself, so the card
attributes them to the oQ3.5e build.

**2026-12-05, offload cost with MTP on (oQ4h-hc8 card).** The headline now gives both offload costs from one
session (`data/raw/mtp-offload-oq4h-hc8.jsonl`, `mtp-offload.md`, medians of three, code and prose at 1K and 8K):
6.4% to 7.7% with MTP off and 2.5% to 3.4% with MTP depth 1. It replaces the 7% to 8% from the PLE grid
(`data/raw/ple-oq4h-hc8.jsonl`), a separate session with different cells, so the two sources are not mixed. Not measured on oQ3.5h-hc8, so
that card is unchanged.

## Memory-cap result

Recorded 2026-12-05. Source: `data/raw/memcap/`, one 32K-token cold request per repeat,
256 output tokens, MTP off. Decode tok/s per repeat.

| emulated Mac (cap) | model | n-gram table | completed | decode tok/s |
|---|---|---|---|---|
| 32 GB (21 GB) | oQ3.5h-hc8 | SSD | 5 of 6 | 93.7 to 95.2 |
| 32 GB (21 GB) | oQ4h-hc8 | — | 0: 507, does not fit (Observed) | — |
| 48 GB (32 GB) | oQ3.5h-hc8 | SSD | 3 of 3 | 81.8 to 90.0 |
| 48 GB (32 GB) | oQ3.5h-hc8 | resident | 0: 400, prefill guard (Observed) | — |
| 48 GB (32 GB) | oQ4h-hc8 | SSD | 6 of 6 | 57.7 to 84.5 |

The 32 GB oQ3.5h row merges the `ssd` and `resident` cells because oMLX moved the table to
SSD in both; likewise the 48 GB oQ4h row. The failed 32 GB repeat was aborted by oMLX's memory
enforcer at its hard watermark (20.5 GB against 20.4 GB; Observed in the server log, which is not kept). The cell that requested SSD completed 2 of 3; the one that requested a resident table, and ran on SSD, completed 3 of 3.

- Under the rule as written, the 48 GB rows pass for both models with the table on SSD, and
  the 32 GB row fails for oQ3.5h-hc8 at 32K. oQ4h-hc8 does not load under the 32 GB cap.
- **Not established.** Behaviour at shorter contexts under the 21 GB cap; only 32K was run.

**2026-12-05, after the result.** The owner decided that the 32 GB row for oQ3.5h-hc8 stays on
its card and states the measured completion rate (5 of 6 at 32K, with the table on SSD) next to
the speed, instead of being removed. This relaxes the all-repeats rule above, which was set
before the run; the row does not claim that 32K always completes on a 32 GB Mac.

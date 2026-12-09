# Does SSD N-gram Offload stay cheap under real memory pressure?

**Status (2026-12-09): graded 2026-12-05 (result below); nothing is running. It was measured on oQ4h-hc8 and oQ3.5h-hc8; the checkpoint now carried forward on the staged build is oQ4e ([`oqh-vs-oqe-quality.md`](oqh-vs-oqe-quality.md)), whose offload cost was not measured here.**

Written 2026-12-05, before any run of this experiment.

## Question

With `qwen4_ple_ssd_offload` on, oQ4h-hc8 decoded 7% to 8% slower than with the table resident, and
oQ3.5h-hc8 4% to 5% slower (`data/raw/ple-oq4h-hc8.jsonl`, `data/raw/ple-oq3.5h-hc8.jsonl`). Those runs had
tens of GB of free memory, so macOS could keep the memory-mapped table in its page cache, and decode may never
have read the SSD. oMLX models the table on SSD as 0.4x the resident speed
(`omlx/admin/model_recommender.py`, `_SSD_TABLE_SPEED`), from a measurement under memory pressure. The memory-cap
emulation in `release/card-claims-audit.md` pinned oMLX's own guard but left the system page cache free, so it
does not settle this either.

## Arms

One server build (oMLX 46a31ded, the patched release build) and both oQh checkpoints, offload on, MTP off,
thinking off, 256 output tokens, cold cache, prompts of 1K and 32K tokens (`config/07-ple-pressure.yaml`),
three repeats per cell.

- **free**: no other load beyond what normally runs on the machine.
- **pressure**: a separate process holds incompressible memory and touches every page in a loop, sized so the
  machine behaves like a smaller Mac: 16 GB for oQ4h-hc8 (64 - 16 = 48 GB) and 32 GB for oQ3.5h-hc8 (32 GB).
  oMLX's memory guard is pinned as in the memory-cap emulation (32 GB and 21 GB).

The arm order alternates each round (free, pressure; pressure, free; free, pressure), so the arms share
machine time. A sampler records `vm_stat` every second; page-ins during each request are read from it.

## Reading the result

The ratio is pressure decode over free decode, per model and prompt length, by median.

- **Validity first.** A pressure request counts only if page-ins during its decode exceed 1 GB, which shows the
  table was read from SSD. If no pressure request passes, the pressure was not real and the run does not answer
  the question.
- Ratio 0.85 or higher: offload stays cheap under pressure. The card's offload cost can say so, and oMLX's 0.4
  factor is too pessimistic for these checkpoints (an upstream issue or PR with this data).
- Ratio 0.5 or lower: oMLX's factor stands. The cards must give the pressure number next to the free one.
- Between: report both numbers on the cards, and no upstream change.

The machine also runs other services. Their memory is part of the background in both arms and is not
controlled; the result is a smaller-Mac approximation, not a run on one.

## Result

Written 2026-12-05, after the run (`data/raw/ple-pressure/`, graded by `scripts/grade/ple_pressure.py`
with the rule above and no other threshold). Three rounds per arm, arm order alternating; 24 requests, one
(oQ3.5h-hc8, 32K, pressure) has a null decode rate and is left out, not counted as zero.

- **Observed.** The validity condition failed in all four cells. The number the verdict rests on is the
  widest bracket of the one-second `vm_stat` samples around each decode: 0.01 to 0.16 GB of page-ins per
  pressure request, against the 1 GB the rule requires. The narrow window (samples inside the decode) gave 0.00 to
  0.03 GB, with one request unmeasured (null) because fewer than two samples fell inside it. No cell has a
  counted pressure request, so no ratio is graded.
- **Verdict by the predeclared rule: the run does not answer the question.** Neither "offload stays cheap" (0.85)
  nor "oMLX's factor stands" (0.5) can be claimed from it, and the card's offload cost does not change on this
  evidence.
- **Observed, not graded.** The pressure arm did move memory: the server's sampled RSS peak was 1.2 to 4.2 GB
  in pressure requests against 15 to 23 GB in the free arm, and system swap-ins during the pressure requests of
  oQ3.5h-hc8 were up to 2.1 GB and of oQ4h-hc8 up to 0.96 GB, against at most 0.19 GB in free requests. Decode
  rate medians, pressure over free, for orientation only: oQ3.5h-hc8 1K 1.00, 32K 0.90 (two requests);
  oQ4h-hc8 1K 0.98, 32K 0.65. The 0.65 sits between the two thresholds, but no pressure request there passed the
  gate, so it is not a ratio under the rule.
- **Not established.** That the SSD table was not read under pressure. The rule counts the `Pageins` counter, and the
  data show swap activity instead; where the table's pages are accounted when memory is squeezed was not
  separated here. Decode lasts only about 3 s (256 tokens), so one-second samples leave one or two samples inside
  the narrowest window, which can miss short bursts but cannot invent them.
- **Next.** An answer needs a new predeclaration that names which counter shows the table being read (for
  example swap-ins plus page-ins) and what to measure it over; this section does not change the rule above.

## Changes

- 2026-12-05, after the run. The grader's validity window is narrower than the rule's "during its decode": it
  starts one second after the first-token time, to allow for the request timestamp being floored to the second, and
  uses only samples inside it. That is stricter than the rule. It does not change this verdict, because the widest
  bracket, which is not stricter, also stays at or below 0.16 GB in every request. A window with fewer than two
  samples is now reported as unmeasured (null) instead of 0.0.

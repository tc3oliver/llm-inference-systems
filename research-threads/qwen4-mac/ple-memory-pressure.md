# Does SSD N-gram Offload stay cheap under real memory pressure?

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

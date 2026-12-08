# Can the n-gram (PLE) table and the vision tower give back size cheaply?

**Status (2026-12-07): Graded 2026-12-05 to 06: PLE2 dominates its control on pooled KL at 30.06 GB; release-gate and combination follow-ups are in [`gdn-uniform.md`](gdn-uniform.md) and [`combo-reap-ple.md`](combo-reap-ple.md). Nothing running here.**

Written 2026-12-05, before any lower-bit table was built or scored.

## Question

The size adapter (`tools/optkit`, Observed) puts the PLE n-gram table at 12.82 GB of
oQ4h-hc8's 35.18 GB (36.4%) and the vision tower at 0.89 GB, 16-bit. The table is a
per-row lookup, so its bit width should touch compute very little. Does a lower-bit
table (and an 8-bit vision tower) cut 3-5 GB while the mean KL against the BF16
reference stays well below the same-size pure quantization, oQ3.5h-hc8 (31.82 GB)?

## Arithmetic first (Derived)

The table is 20.50B parameters. "5.0 bits/param" in the adapter table is a 4-bit table
plus group-32 scales and biases (2 x 16 bits per 32 weights = 1 bit/param); the
published oQ4h-hc8 table is therefore already 4-bit, not 5-bit.

| table bits | bits/param stored | table GB | saving vs published |
|---|---|---|---|
| 4 (published) | 5.0 | 12.82 | 0 |
| 3 | 4.0 | 10.25 | 2.56 |
| 2 | 3.0 | 7.69 | 5.13 |

So a 3-bit table alone cannot reach the 3 GB the question asks for; 2-bit can. Vision at
8-bit saves at most 0.45 GB. A 2-bit arm is added so the stated window is testable.

## Arms

All arms equal the published oQ4h-hc8 in every non-table tensor (byte-identical, checked),
group 32, affine, the table quantized by `mx.quantize` from the BF16 source. This is the
"transplant" design of `research-threads/qwen4-mac/ple-table-precision.md`: a rebuild
drifted other tensors there, so no arm is rebuilt.

- **base**: oQ4h-hc8 as published (4-bit table). It is also the "PLE4" arm; no new file.
- **PLE3**, **PLE2**: table at 3 and 2 bits.
- **control**: oQ3.5h-hc8 as published.
- **vision8**: size only. Vision weights never enter the text-only KL corpus, so a text
  KL cannot score them, and oQ never quantizes the vision tower (the loader path for a
  quantized tower is untested). Reported as Derived arithmetic, not a measured quality
  claim; no vision-quality claim is made.

Reproduction check before scoring: requantizing the table to 4 bits from the BF16 source
must reproduce the published table's bytes. If it does not, the method differs from oQ's
and the arms are not comparable to base.

## Measurements

- KL, top-1 vs BF16: `tools/quant_kl`, same 32,704 positions and reference as
  `research-threads/qwen4-mac/data/quality/`. base and control reuse the recorded rows.
- Size: `tools/optkit` stored bytes.
- Decode and prefill: the compare runner, base vs the arm that passes the KL rule,
  alternated in time (a pair matched in time); run only if an arm passes.

## Reading the result

- **Dominates the control**: arm size at or below oQ3.5h-hc8 (31.82 GB) and mean KL below
  oQ3.5h-hc8's. That is the answer to "within the gap".
- **Cheap**: mean KL within 0.0035 of base (10% of the 0.0282-to-0.063 gap) and a size
  saving of at least 2.5 GB.
- The KL tool reports no interval. The earlier table study moved 0.0009 between two
  nominally equivalent builds, so differences under about 0.001 are not read.
- A table-bit saving that misses both readings is reported as a negative result for the
  table; it does not say anything about PLE-aware budgets in general.

## Result

Recorded 2026-12-05. Sources: `data/quality/kl-oq4h-hc8-ple3.jsonl`, `kl-oq4h-hc8-ple2.jsonl`,
and the qwen4-mac rows `kl-oq4h-hc8.jsonl`, `kl-oq3.5h-hc8.jsonl`. Sizes: `tools/optkit`.

| arm | stored GB | mean KL | top-1 | p99 KL |
|---|---|---|---|---|
| oQ4h-hc8 (4-bit table) | 35.18 | 0.0282 | 0.8749 | 0.369 |
| PLE3 | 32.62 | 0.0325 | 0.8683 | 0.409 |
| PLE2 | 30.06 | 0.0422 | 0.8624 | 0.583 |
| oQ3.5h-hc8 (control) | 31.82 | 0.0630 | 0.8268 | 0.780 |

- **Measured.** PLE2 is smaller than the control (30.06 vs 31.82 GB) with mean KL 0.0422
  against 0.0630 and top-1 0.8624 against 0.8268. It meets the "dominates the control"
  reading: 1.8 GB smaller and lower KL on this corpus. It is a text-KL result; no
  task-level score, decode or prefill measurement was taken for it.
- **Measured.** PLE3 saves 2.56 GB for +0.0043 KL (+15%). The "cheap" reading allowed
  +0.0035, so PLE3 misses by 0.0008, which is under the 0.001 level this note said it
  would not read. Verdict on the predeclared rule: missed; direction of the miss is not
  distinguishable from noise. PLE3 is 32.62 GB, larger than the control, so it cannot
  meet the dominance reading.
- **Measured.** Cost is not linear in table bits: 4 to 3 bits costs +0.0043, 3 to 2 bits
  costs +0.0097. The cost lands unevenly: tool_json KL goes from 0.0120 (base) to 0.0152
  to 0.0273, and wikitext from 0.0728 to 0.0832 to 0.1070, while code and prose move
  less in absolute terms.
- **Not established.** That PLE2 beats the control on tasks, long context, or
  generation quality: only top-64 text KL was measured. A 2-bit table shifts p99 KL
  from 0.37 to 0.58, so tail behaviour needs its own check before any claim.
- **Not established.** Whether a mixed-precision table (for example, 2-bit for some
  layers or shards) does better; one uniform bit width per arm was tried.
- **Not established.** Decode and prefill effects. The table is a row lookup, but no
  speed pair was run here; with the table resident or on SSD offload it may differ.
- Vision at 8-bit stays a size-only arm (at most 0.45 GB, Derived); no quality claim.

## Gates (2026-12-05/06)

Requested after the KL result: speed, KL tail, task quality, and the 2-bit table on the
smaller base. Run by `scripts/ple-pair.sh` and `evals.run`; data under `data/speed/`,
`data/evals/`, `data/quality/`. The oQ3.5h-hc8 published checkpoint is 31.82 GB stored, not
about 26.7 GB; 26.70 GB is the size of that checkpoint with the 2-bit table (arm below).

### KL by category (mean KL / p99 / top-1)

| arm | code | prose | tool_json | wikitext |
|---|---|---|---|---|
| oQ4h-hc8 | 0.0073 / 0.095 / 0.965 | 0.0207 / 0.126 / 0.717 | 0.0120 / 0.142 / 0.931 | 0.0728 / 0.803 / 0.886 |
| PLE3 | 0.0080 / 0.111 / 0.964 | 0.0236 / 0.135 / 0.705 | 0.0152 / 0.273 / 0.926 | 0.0832 / 0.917 / 0.878 |
| PLE2 | 0.0090 / 0.120 / 0.962 | 0.0257 / 0.173 / 0.702 | 0.0273 / 0.488 / 0.920 | 0.1070 / 1.234 / 0.866 |
| oQ3.5h-hc8 | 0.0171 / 0.194 / 0.948 | 0.0537 / 0.213 / 0.620 | 0.0230 / 0.294 / 0.908 | 0.1583 / 1.763 / 0.832 |
| oQ3.5h-hc8 + PLE2 | 0.0179 / 0.228 / 0.949 | 0.0556 / 0.240 / 0.612 | 0.0322 / 0.456 / 0.907 | 0.1791 / 2.002 / 0.821 |

- **Measured.** PLE2's p99 is not in one category: its p99 rises in all four relative to the
  base. The largest relative damage is `tool_json` (mean KL x2.3, p99 x3.4 over the base);
  wikitext has the largest absolute p99 (1.23, x1.5).
- **Measured.** PLE2 is better than the control in code, prose and wikitext but **worse in
  `tool_json`**: mean 0.0273 vs 0.0230, p99 0.488 vs 0.294, top-1 0.920 vs 0.908 (top-1 is
  higher). So "PLE2 beats the control" holds for the pooled mean, not for every category.
- Inferred, not isolated: tool-call text is made of rare identifier-like tokens, the kind
  an n-gram table is likelier to be consulted on. No control tested this.

### Speed (medians of 3 rotated rounds; spread in `data/speed/`)

| cell | metric | oQ4h-hc8 | PLE2 | oQ3.5h-hc8 |
|---|---|---|---|---|
| 1K, MTP off | TTFT s / decode tok/s | 0.71 / 99.5 | 0.70 / 99.5 | 0.71 / 106.6 |
| 8K, MTP off | | 5.00 / 93.4 | 5.00 / 93.6 | 4.98 / 102.4 |
| 32K, MTP off | | 20.10 / 90.6 | 20.10 / 89.8 | 20.02 / 98.4 |
| 1K, MTP 1 | | 0.72 / 142.1 | 0.73 / 143.6 | 0.73 / 141.6 |
| 8K, MTP 1 | | 5.22 / 126.3 | 5.21 / 125.7 | 5.17 / 129.9 |
| 32K, MTP 1 | | 21.03 / 111.9 | 20.93 / 113.3 | 20.87 / 114.5 |
| server RSS peak GB (lower bound) | | 32.3-32.6 | 27.7-27.9 | 30.0-30.1 |

- **Measured.** The 2-bit table does not change speed: PLE2 equals the base in TTFT and
  decode at every cell (inside the round-to-round spread). TTFT is the same across all three
  arms. This is speed with the table resident (offload off); the SSD-offload mode was not run.
- **Measured.** The oQ3.5h-hc8 control decodes 7-10% faster than PLE2 with MTP off (106.6 vs
  99.5 at 1K) and is level with it at MTP depth 1. PLE2's speed is the base's speed, not the
  control's. The control's lead is its smaller non-table weights, which PLE2 keeps at the
  base's precision.
- **Measured.** PLE2 lowers resident RSS by about 4.6 GB against the base and 2.3 GB against
  the control (sampled lower bound, resident table).

### Task quality (greedy, thinking off; control and base rows from `qwen4-mac/data/quality/`, scored earlier, not matched in time)

| arm | tools (n=200) | GSM8K (n=200) | HumanEval+ (n=164) | vision (n=60) |
|---|---|---|---|---|
| oQ4h-hc8 | 0.950 | 0.970 | 0.915 | 0.733 |
| PLE2 | 0.950 | 0.985 | 0.890 | 0.733 |
| oQ3.5h-hc8 | 0.920 | 0.980 | 0.890 | 0.750 |
| oQ3.5h-hc8 + PLE2 | 0.920 | 0.970 | 0.896 | 0.833 |

- **Measured.** No pair differs beyond its Wilson interval (for example tools 0.950 [0.910,
  0.973] vs 0.920 [0.874, 0.950]; vision 0.733 [0.61, 0.83] vs 0.750 [0.63, 0.84]). On these
  tasks PLE2 matches the control and the base within their resolution.
- **Not established.** Any difference smaller than about 5 points on n=200 (about 15 on
  vision n=60). The `tool_json` KL excess above did not show up in the tools score (0.950
  both), and these tasks do not exercise long context.

### New arm: oQ3.5h-hc8 with the 2-bit table (26.70 GB)

The published oQ3.5h-hc8's table is already 4-bit (adapter: 5.0 bits/param), so the same
requantization applies. Size 26.70 GB (Observed, adapter), 5.1 GB below the control. Mean
KL 0.0712 against the control's 0.0630 (+13%), top-1 0.822 vs 0.827, p99 0.983 vs 0.780.
Tools, GSM8K, HumanEval+ and vision equal the control within intervals (table above).
Speed was not run for this arm. It is a 5 GB smaller 3.5-bit tier at a measured 0.008 KL
cost; the `tool_json` and wikitext tails (p99 0.456 vs 0.294, 2.00 vs 1.76) grow most.

### Outcome against the predeclared rule

- **Dominates the control: yes for PLE2** (30.06 GB <= 31.82 GB, mean KL 0.0422 < 0.0630),
  on the pooled text KL, with one category (`tool_json`) where the control is better.
- **Cheap (within +0.0035 and >= 2.5 GB): no** for PLE3 (+0.0043; inside the noise margin),
  and no for PLE2 (+0.0140).
- Speed and task quality did not contradict the KL result, but they also could not
  separate the arms beyond noise on these tasks.
- **Not established.** Behaviour on long-context or multi-turn tool use, SSD-offload mode,
  and the new arm's speed.

## Release gates for the two 2-bit-table checkpoints

Written 2026-12-06, before gates (1) and (2) were run. Owner decision: if the gates pass, both
checkpoints (oQ4h-hc8-ple2, oQ3.5h-hc8-ple2) are published with the `tool_json` tail stated.
If a gate fails, nothing is published and the failure is reported.

**Gate 1, speed of oQ3.5h-hc8-ple2 against oQ3.5h-hc8.** The `config/ple-precision-speed.yaml`
cells (1K/8K/32K, MTP off and depth 1), three rounds, arm order alternating, the two arms
only. Pass: at every cell the PLE2 arm's median decode tok/s is at least 0.95 of the
control's and its median TTFT at most 1.05 of the control's, and its median MTP accept rate
is within 0.05 of the control's.

**Gate 2, long-context multi-turn tool use**, on each 2-bit-table checkpoint against its
4-bit-table base (oQ4h-hc8, oQ3.5h-hc8). New `tools_long` task in `evals/tasks.py`: each
case is one conversation with about 32K tokens of seeded filler in the first user message,
then four tool requests in sequence over the same three offered tools. After each request
the history carries the correct call and a scripted tool result (teacher-forced), so a turn
is scored on its own: exact tool name and exact arguments. 25 cases x 4 turns = 100 scored
turns per arm, greedy, thinking off, the same seed for every arm. Reported: score and
Wilson interval per arm, share of turns with no parsable call.
Pass, per pair, all of: PLE2 score >= base score - 0.05; PLE2 share of turns with no
parsable call <= base share + 0.03; base score >= 0.70 (below that the task cannot show a
loss, and the gate is reported as uninformative, not passed).
This gate cannot resolve a difference under about 7 points at n=100; a pass means no loss
this task can see.

**Not part of the gates**: SSD-offload mode and the oQ3.5h-hc8-ple2 KL, which are already
measured or out of scope; the card states them as such.

### Gate results (2026-12-06)

**Gate 1, speed, oQ3.5h-hc8-ple2 vs oQ3.5h-hc8** (`data/speed/gate1-*.jsonl`; medians of 3
rounds, TTFT s / decode tok/s, PLE2 arm then control; ratios PLE2 / control).

| cell | TTFT | decode | MTP accept diff |
|---|---|---|---|
| 1K, MTP off | 0.71 / 0.71 (0.992) | 106.4 / 106.6 (0.999) | |
| 8K, MTP off | 4.98 / 4.98 (1.000) | 101.5 / 101.4 (1.001) | |
| 32K, MTP off | 20.01 / 20.02 (1.000) | 98.7 / 98.2 (1.005) | |
| 1K, MTP 1 | 0.72 / 0.73 (0.992) | 147.3 / 140.9 (1.046) | -0.006 |
| 8K, MTP 1 | 5.16 / 5.18 (0.997) | 125.6 / 128.0 (0.982) | -0.018 |
| 32K, MTP 1 | 20.84 / 20.90 (0.997) | 111.5 / 112.5 (0.992) | +0.010 |

- **Pass.** Every cell has decode >= 0.95x, TTFT <= 1.05x and accept rate within 0.05.
  Measured. The 2-bit table does not change speed in this pair either; the earlier base-arm
  result held on the smaller checkpoint.

**Gate 2, long-context multi-turn tool use** (`data/evals/toolslong-*.jsonl`, 25 cases x 4
turns = 100 scored turns per arm).

| arm | score [Wilson 95%] | no parsable call | turn 1 / 2 / 3 / 4 |
|---|---|---|---|
| oQ4h-hc8 | 0.970 [0.915, 0.990] | 0.01 | 0.88 / 1.00 / 1.00 / 1.00 |
| oQ4h-hc8-ple2 | 1.000 [0.963, 1.000] | 0.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| oQ3.5h-hc8 | 1.000 [0.963, 1.000] | 0.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| oQ3.5h-hc8-ple2 | 0.990 [0.946, 0.998] | 0.00 | 0.96 / 1.00 / 1.00 / 1.00 |

- **Pass for both pairs.** PLE2 minus base is +0.030 (4-bit family) and -0.010 (3.5-bit
  family), inside the -0.05 allowance; no-parse shares are not higher; both bases score above 0.70.
- Correction to the predeclaration: it said "about 32K tokens"; the first turn's prompt is
  56,887 to 57,172 tokens (Measured, `prompt_tokens` in the rows). The context is longer
  than planned, which makes the test harder, not easier.
- **Not established.** Anything under about 7 points: scores are at or near 1.0, so the
  task has a ceiling and cannot show a small loss. Whether a loss shows at 4-bit-table
  vs 2-bit-table on harder tool schemas, or after the first turn in an unscripted
  (non-teacher-forced) session, was not tested. Every miss is on the first turn, where
  the filler is uncached.

**Both gates pass; release of both checkpoints proceeds** with the `tool_json` tail
stated on the card.

**Byte identity (Measured, `data/quality/byte-identity-ple2.json`).** In both 2-bit-table
checkpoints every non-table tensor is byte-identical to the checkpoint it was made from
(2,875 tensors for oQ4h-hc8, 2,995 for oQ3.5h-hc8, none different, no tensor present in only
one), so the KL, task and speed differences above come from the table alone.

### Memory-cap and function checks (2026-12-06, `data/raw/memcap/`, `data/raw/function-checks-ple2.txt`)

One 32K-token cold request, 256 output tokens, MTP off; TTFT s in the repeats, median decode tok/s.

| checkpoint | cap | offload on | offload off |
|---|---|---|---|
| oQ4h-hc8-ple2 | 32 GB | 3/3, TTFT 20, 83.4 tok/s | 3/3, TTFT 58/47/47, 91.2 tok/s |
| oQ4h-hc8-ple2 | 21 GB | refused (does not fit) | refused |
| oQ3.5h-hc8-ple2 | 32 GB | 3/3, TTFT 20, 95.6 tok/s | 3/3, TTFT 20, 103.7 tok/s |
| oQ3.5h-hc8-ple2 | 21 GB | 3/3, TTFT 61/80/48, 94.8 tok/s | 3/3, TTFT 56/81/66, 94.8 tok/s |

- **Measured.** The oQ3.5h-hc8 control under the same caps (`qwen4-mac/data/raw/memcap/`,
  earlier session): 21 GB, offload on 2/3 completed (TTFT 49-60 s, 95.2 tok/s); 32 GB, offload
  on 3/3 (TTFT 20 s, 87.4 tok/s). oQ4h-hc8 at 32 GB: offload on 3/3 (TTFT 20-24 s, 75.8 tok/s).
- **Measured.** oQ4h-hc8-ple2 at a 32 GB cap with the table resident is 2.3 to 2.9 times slower
  to first token (47 to 58 s against 20 s): the resident table fits but leaves little room;
  with offload on it behaves like the 4-bit-table build and decodes faster than it did
  (83.4 vs 75.8 tok/s, different sessions, not a matched pair).
- Under the 21 GB cap oQ3.5h-hc8-ple2 completes 6 of 6, all with TTFT of 48 to 81 s; the
  cap leaves it under memory pressure, as it left the control.
- **Observed.** All four offload x MTP combinations pass the four function checks (answer,
  tool call, stream, image) on both checkpoints, with the setting read back each time.
- **Not established.** Output equality between offload on and off (the run does not store
  outputs); whether the 2.3-2.9x TTFT is pressure or paging (RSS and TTFT only).

### Release (2026-12-06)

Both checkpoints were published publicly after the gates passed:
`tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp` and `tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp`.
After upload, every file's SHA-256 (LFS) or size on the Hub matched the local file
(23 and 21 files, none different, Observed). The cards are `release/card-*.md`; their
tables are generated from the files in `data/` by `release/make_notes.py` and
`qwen4-mac/release/make_card.py`. The cards state the `tool_json` tail (mean KL 0.0273 vs 0.0120
for oQ4h-hc8, 0.0322 vs 0.0230 for oQ3.5h-hc8). The cards link to this file on the
`research/qwen4-mac` branch of the repository; those links resolve only once that branch is pushed.

# Qwen4-35B-A3B: which quantization should a 64 GB M4 Max serve?

Opened and closed 2026-12-29. **Status: closed. Production changed: oMLX `v0.8.10.dev1` without patches, the same
oQ4e weights with the retrained MTP head, every setting as before. No other quantization was adopted.** The decision
and the production configuration are in "Decision" at the end; the plan and gates below were written before any
request was sent.

## Question

The served checkpoint is `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (revision `1818a053`, MTP fixed depth 2, 8 concurrent
requests; qwen4-serving final report). A public 16-question spatial-reasoning comparison ("ICE5", single post, not
retrieved here; the table was supplied by the owner) ranks oQ3e and a 4 bpw trellis build ("STQ-4") above BF16 and
far above oQ4e. Should production move to oQ3e, and does the trellis build have deployment value on this machine?

That table is not used as evidence for a choice. With 16 questions a pass@1 of 64.6% against 54.2% is inside the
sampling error, and a 4-bit build 19 points under BF16 while the 3-bit build of the same method is 10 points above it
contradicts every fidelity number on file (oMLX release notes: FLORES KL 0.162 for oQ3e against 0.073 for oQ4e,
**Reported**). **Inferred:** the oQ4e row reflects that run's setup, not the checkpoint; no control here isolates it.

## Arms

All arms run on the production build (oMLX `7850ee55`: upstream `5872dbca` plus jundot/omlx#5998, #6376, #6377) with
the production settings: 8 concurrent requests, 4 GB hot cache, MTP fixed depth 2, n-gram table resident, no KV
quantization. Only the model directory differs.

| arm | checkpoint | revision | differs from P by |
|---|---|---|---|
| P | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `1818a053` | (production) |
| M | same repository | `b2ba2a33` | the MTP head only (retrained head of 2026-12-07; shards 3, 4, 7) |
| C | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | `95e250a4` | routed experts at 3 bits instead of 4, trunk 5 to 8 bits mixed instead of 8, and the same new MTP head as M |

C against M is the quantization alone; M against P is the MTP head alone. The n-gram table is 4-bit group 32
(12.8 GB) in all three.

Not arms, and why:

- **STQ-4** (`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`) is a trellis-coded pack for the Sushi engine. oMLX has no loader
  for it (**Observed** in source, production tree and upstream `2aa6f365`). Serving it means replacing the runtime, so it
  is assessed as an engine change, in its own section.
- **oQ3h** (`Jundot/Qwen4-35B-A3B-oQ3h-mtp`) needs oMLX 0.8.7 or later (trellis v2); it is tied to the upgrade question.
- **PLE SSD offload, KV quantization**: measured before (qwen4-mac `ple-memory-pressure.md`, qwen4-compression
  `kv-quant-engaged.md`); not repeated.

## Run

`scripts/arm.sh`, one GPU job per arm per round, production stopped for the duration (owner's go, 2026-12-29).
Round 1 order P, C, M; round 2 order M, C, P.

| part | what | rounds |
|---|---|---|
| serving | `short-4k:1`, `poisson-8k`, `qsa-16k:1`, `qsa-32k:1`, `short-4k:4`, `short-4k:8`, `agent-tools`, `sustained-mixed:8`, `ctx-32k:4`, `mix-64k+7x16k`, `checklist` (qwen4-serving loadgen; SLO as defined there) | 2 |
| quality | `evals.run`, seed 0, greedy, thinking off, 2,048 max tokens: `tools` n=200, `gsm8k` n=200, `humaneval` n=164, `tools_long` n=25 (100 turns, about 57K tokens). MTP is **on** (depth 2), as served; the earlier pairs ran MTP off. M runs `tools` and `humaneval` only | 1 |
| agent | two coding tasks on a fixed repository (a two-file bug fix, a three-file feature), driven by a coding-agent CLI through the Anthropic API, graded by the repository's test suite with the tests restored first; 3 repeats per task per round, 20-minute cap. Tokens, turns and wall time per task | 2 |

## Gates (fixed before the run)

C is **not worse** than P when all hold:

1. `tools`, `gsm8k`, `humaneval`: C's score is at least the lower bound of P's Wilson 95% interval.
2. `tools_long`: C's score is at least P's minus 0.05 and its share of turns without a parsable call is at most P's plus 0.03.
3. Agent tasks: C passes at least as many of the 12 runs as P minus 2. This is a tripwire, not a measurement (n=6 per task).
4. Checklist 11/11 in both rounds; no failed request in any serving step.

C is **better to serve** when, in addition, at least one of these holds outside the round-to-round range and none
of the serving medians (SLO goodput, TTFT p95, decode at one request) is worse outside it:

- peak footprint at least 3 GB lower on the long-context steps;
- SLO goodput on `sustained-mixed:8` or `agent-tools` higher.

M replaces P's weights when `tools` and `humaneval` are within P's Wilson interval, decode at one request or MTP
tokens per cycle is higher outside the round range, and nothing above is worse.

**Decision:** production changes only if "not worse" and "better to serve" both hold. A failed quality gate ends that arm:
its second round is not run.

## Resolution limits

- Differences under about 5 points at n=200 cannot be resolved; a pass is "not shown worse", not "equal".
- One seed and one prompt set per task, greedy, thinking off, synthetic tool schemas; agent tasks are sampled and few.
- Two rounds per serving step; a gap smaller than the range of the rounds is not a difference.
- Other processes on the machine hold swap throughout (about 13 GB before the run); swap figures are not isolated.

## Plan change during the run (2026-12-29, owner: test the cheap and decisive things first, skip what is dominated)

The three-arm, two-round matrix above was not run as written. Order actually run, each step deciding the next:

1. M against P on the production build, three serving steps and `tools` (minutes).
2. The production build against upstream `v0.8.10.dev1` (`3c6dee19`, no patches; build `hpcp19-20261229`, mlx 0.33.0),
   same weights (M), reduced serving set, two rounds in the order old, new, new, old. This arm was not in the plan: the
   release notes report Qwen4 multi-request gains (#6955, #6956, #7061) that only this tag carries.
3. Screens on the new build, one round each: oQ3h, and M with the n-gram table read from SSD (`qwen4_ple_ssd_offload`).
4. `tools` on oQ3e; full quality and agent tasks (5 repeats, not 3) for production (old build, P) and for the candidate
   (new build, M); `tools` and agent tasks for the candidate with the table on SSD.
5. One serving round, `gsm8k` and `humaneval` for oQ3e on the new build.
6. `stability-mixed` on the candidate, planned for two hours and stopped by the owner at 58 minutes.
7. MTP fixed depth 2, 3 and 4 on the candidate, four short steps, two rounds in the order 3, 2, 4, 2, 3, 4. Not in
   the plan: depth 2 had been chosen with the old MTP head.

The gates were not changed. Where a step ran once, the text says so. Labels in `data/raw/`: `O`/`N` old/new build,
`P`/`M`/`C`/`H` weights (H is oQ3h), `Q` a quality run, `ple` the table on SSD, `Pdup` see "Errors in the run".

## Results

Evidence levels as in `EVIDENCE.md`. Serving steps and SLO: qwen4-serving `benchmarks/`. Tables:
`python3 scripts/compare.py data/raw <label>...`, `data/agent-tasks.txt`, `data/mtp-quality.csv`.

### 1. The retrained MTP head (M against P, production build)

| | P | M |
|---|---|---|
| `tools` n=200 | 0.955 | 0.955 |
| same run: output tokens / MTP cycles / acceptance | 11,606 / 4,536 / 76.9% | 11,606 / 4,037 / 92.4% |
| 4K prompt, one request: decode tok/s, seeds 1 and 2 | 133.6, 131.8 | 142.2, 137.7 |
| 16K prompt, one request: decode tok/s | 155.4, 156.3 | 154.3, 155.5 |
| 8 x 4K: aggregate tok/s | 58.9, 60.9 | 58.7, 60.2 |

**Measured**, pairs matched by seed; two repeats of P with the same seed differ by at most 0.2 tok/s on the 4K step
(`Pdup`). The output token counts are equal in every pair, so the head changes how many cycles a reply takes, not the
reply. Decode on a 4K synthetic-prose prompt is 4.5% to 6.4% faster; on the tool-call task the same tokens take 11%
fewer cycles. Nothing is worse outside the repeat range. **M replaces P's weights.**

### 2. oMLX `v0.8.10.dev1` against the production build (weights M, settings equal)

| step | production build, r1 / r2 | `v0.8.10.dev1`, r1 / r2 |
|---|---|---|
| 4K, one request: TTFT s; decode tok/s | 2.44 / 2.45; 142.5 / 137.5 | 2.42 / 2.23; 154.6 / 151.8 |
| 16K, one request: TTFT s; decode tok/s | 9.68 / 9.62; 155.5 / 153.1 | 8.64 / 8.49; 148.1 / 151.8 |
| 32K, one request: TTFT s; decode tok/s | 19.50 / 19.51; 120.3 / 127.9 | 17.04 / 17.01; 145.4 / 145.9 |
| 8 x 4K: SLO goodput tok/s; aggregate | 15.1 / 16.4; 57.0 / 63.6 | 7.7 / 0.0; 60.3 / 68.7 |
| agent-tools: SLO goodput; TTFT p95 s (worst class) | 27.8 / 31.3; 23.1 / 23.8 | 31.9 / 38.0; 19.1 / 17.9 |
| sustained-mixed, 8 workers: SLO goodput | 11.9 / 8.6 | 18.1 / 13.9 |
| 4 x 32K: TTFT p95 s | 82.2 / 82.1 | 73.2 / 72.3 |
| 64K + 7 x 16K: TTFT p95 s (worst class) | 123.0 / 123.1 | 108.4 / 108.9 |
| peak footprint over the steps, GB | 34.7 to 48.1 | 34.5 to 47.6 |
| failed requests; checklist | 0; 11/11, 11/11 | 0; 11/11, 11/11 |

**Measured**, two rounds, same seeds per round. The new build prefills long prompts 11% to 13% sooner, decodes after
32K 14% to 21% faster, and is ahead on every multi-request step but one. The exception is 8 simultaneous 4K prompts:
SLO goodput falls from 15 to 16 tok/s to 0 to 8, while aggregate output is equal or higher. On that step at most 2 of
8 requests meet the SLO on either build, so goodput there counts one or two requests. 16K decode is 1% to 5% lower.
The checklist's image request passes on the new build; the upstream report of HTTP 500 on Qwen4 image input in 0.8.7
(jundot/omlx#6737) did not reproduce.

Not carried on the new build: jundot/omlx#5998 (conflicts with `main`; it serves grouped oQh experts, which oQ4e does not
have), #6376 and #6377 (superseded upstream by #6410 and #6465). The agent-tools step, where #6377 gave its gain, is
higher on the new build without it.

### 3. Quality and agent tasks: production against the candidate

| | production (old build, P) | candidate (new build, M) | gate |
|---|---|---|---|
| `tools` n=200 | 0.955 (0.917 to 0.976) | 0.965 | at least 0.917: pass |
| `gsm8k` n=200 | 0.970 (0.936 to 0.986) | 0.975 | at least 0.936: pass |
| `humaneval` n=164 | 0.921 (0.869 to 0.953) | 0.896 | at least 0.869: pass |
| `tools_long`, 100 turns at about 57K | 0.970, 0 unparsed | 0.970, 0 unparsed | pass |
| bug fix, 5 runs: passed; wall s median (range) | 5/5; 50.7 (42 to 55) | 5/5; 45.0 (37 to 61) | pass |
| feature, 5 runs: passed; wall s median (range) | 5/5; 81.6 (50 to 101) | 5/5; 48.8 (44 to 123) | pass |
| feature: output tokens, turns (medians) | 6,574; 18 | 4,971; 17 | |
| MTP over all quality and agent requests: tokens per cycle; acceptance | 2.87; 76.3% | 3.10; 87.3% | |

**Measured**, one run per arm, the arms about 40 minutes apart. The candidate is not shown worse on any gate. `humaneval`
is 4 problems lower (151 to 147 of 164), inside the gate and not resolvable at this n; the weights of the backbone are the
same files, so if the difference is real it comes from the build (mlx 0.32.5 to 0.33.0), **not established**. Both agent
tasks are solved by both arms every time, so they do not separate the arms on success; the wall times overlap.

### 4. Other quantizations on the new build (one round each)

| | oQ4e, M | oQ3e, C | oQ3h |
|---|---|---|---|
| size on disk | 35.2 GB | 30.9 GB | 31.0 GB |
| `tools` n=200 | 0.965 | 0.975 | **0.790** |
| `gsm8k` n=200; `humaneval` n=164 | 0.975; 0.896 | 0.985; 0.890 | not run |
| decode tok/s, one request, 4K / 16K / 32K | 154.6 / 148.1 / 145.4 | 144.4 / 142.6 / 135.6 | 170.6 / 165.2 / 136.3 |
| agent-tools SLO goodput | 31.9, 38.0 | 34.2 | 28.0 |
| sustained-mixed SLO goodput | 18.1, 13.9 | 10.7 | 12.0 |
| peak footprint GB: 4K one request / 4 x 32K / 64K + 7 x 16K | 34.6 / 46.4 / 47.6 | 30.5 / 42.4 / 45.5 | 30.9 / 44.4 / 45.8 |

- **oQ3h fails the `tools` gate** (0.790 against a bound of 0.930) and was dropped. Whether that is the checkpoint or
  this build's handling of trellis weights is **not established**; nothing else was run on it.
- **oQ3e is not shown worse than oQ4e** on the three tasks run, which is what the public table suggested and not what
  its KL (about twice oQ4e's, **Reported**) suggested. It saves 2.2 to 4.1 GB of peak footprint. It is not adopted: one
  serving round, with sustained-mixed goodput below both oQ4e rounds and one-request decode 4% to 7% lower; `tools_long`
  and the agent tasks were not run on it; and the table-on-SSD setting below frees three times as much. It stays the
  first thing to test if 4 GB matters and the SSD setting is not wanted.
- The public table's oQ4e row (35.4% pass@1, far under BF16) has no counterpart here: oQ4e matches or beats oQ3e and
  the earlier oQ4h-hc8 on every gate in this repository. **Inferred:** a property of that run, not of the checkpoint.

### 5. The n-gram table on SSD (`qwen4_ple_ssd_offload`, candidate build and weights, one serving round)

| | table resident | table on SSD |
|---|---|---|
| peak footprint GB: 4K one request / 4 x 32K / 64K + 7 x 16K | 34.6 / 46.4 / 47.6 | 22.6 / 36.0 / 38.3 |
| 64K + 7 x 16K: minimum free memory; kernel pressure | 10%; warn | 34%; normal |
| decode tok/s, one request, 4K / 16K / 32K | 154.6 / 148.1 / 145.4 | 123.5 / 114.9 / 118.6 |
| TTFT s, one request, 4K / 16K / 32K | 2.42 / 8.64 / 17.04 | 3.03 / 9.10 / 17.20 |
| agent-tools SLO goodput; sustained-mixed SLO goodput | 31.9 (38.0 in r2); 18.1 (13.9) | 30.2; 14.8 |
| `tools` n=200 | 0.965 | 0.965 |
| bug fix, 5 runs: passed; wall s median (range) | 5/5; 45.0 (37 to 61) | 5/5; 56.3 (52 to 66) |
| feature, 5 runs: passed; wall s median (range) | 5/5; 48.8 (44 to 123) | 5/5; 51.3 (38 to 108) |

**Measured**, one round. The setting frees 9 to 12 GB and takes the machine out of memory pressure on the heaviest step.
It costs about 20% of one-request decode and 0.6 s of first-token time on a short prompt; multi-request goodput is
inside the resident arm's two rounds. The bug-fix task takes about 11 s longer at the median. This is a trade, not a
gain on every axis, so it is not part of the candidate: the table stays resident, and the setting is the documented
response to sustained memory pressure.

### 6. STQ-4 (Sushi), assessed, not run

`beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`: routed experts as 4.0 bpw trellis codes, trunk and head at 6.0 bpw trellis,
MTP experts at 3.0 bpw, embeddings and projections 8-bit affine, the n-gram table BF16 on SSD only (38 GiB), 18.4 GiB
resident (**Reported**, model card). Its card reports KLD 0.050 against BF16 on its own fixture, which is not comparable
with the KL figures here.

- It cannot be served by oMLX: neither the production tree nor upstream `main` has a loader for the format
  (**Observed**). Adopting it replaces the runtime, the release and rollback tooling, the prefix cache and the
  8-request scheduler this machine was qualified on.
- The memory case for it is real (18.4 GiB against 37 GB resident), but most of that difference is the table being on
  SSD, which oMLX also offers (section 5: 22.6 GB peak at 4K) with the cost measured.
- Open upstream at the time of writing: a report of prefill rate declining with process uptime on the Qwen4 STQ pack
  (beamivalice/sushi#1642), and shared prefill for concurrent same-prefix requests is a feature request there, filed for another model family (#1268).
- **Not established:** its task quality, its speed on an M4 Max, its behaviour at 8 concurrent requests. Deployment value
  here would need an engine qualification of its own; nothing measured in this thread argues for starting one.

### 7. Stability of the candidate (new build, weights M, table resident)

Mixed load, 4 workers, cut from the planned 2 h to 58 min by the owner once the picture was flat. The run is shorter
than the verdict script's one-hour minimum, so its slope check is reported, not passed.

| | Measured |
|---|---|
| requests / failed / aborts | 681 / 0 / 0 |
| server log errors | 0 |
| footprint, median per 10 min | 42.3, 43.4, 44.0, 43.5, 43.0, 43.3 GB (range 40.3–46.0 after the first 10 min) |
| footprint slope, whole run | +1.18 GB/h (includes the cache filling in the first 10 min) |
| footprint slope, after the first 10 min | −0.01 GB/h |
| median swap-in | 0.07 MB/s |
| checklist before / after | 11/11, 11/11 |

Not established: behaviour beyond one hour, and beyond one day of uptime. Production carries that risk with the previous
release kept on disk for rollback.

### 8. MTP fixed depth with the retrained head (candidate, two rounds)

Median server-side decode speed per request, tok/s, round 1 / round 2. Prompts differ between rounds, so compare
within a round.

| step | depth 2 | depth 3 | depth 4 |
|---|---|---|---|
| 1K prompt, single | 157.1 / 154.1 | 150.5 / 148.2 | 126.1 / 123.0 |
| 4K prompt, single | 176.9 / 153.1 | 173.9 / 140.3 | 148.2 / 115.9 |
| 16K prompt, single | 149.8 / 151.7 | 142.7 / 141.9 | 117.7 / 123.1 |
| 1K prompt, 4 at once (per request) | 63.1 / 63.9 | 57.3 / 55.4 | 43.2 / 47.9 |
| 1K prompt, 4 at once (aggregate) | 140.6 / 133.4 | 117.1 / 123.9 | 111.5 / 113.8 |

**Measured:** depth 2 is fastest in every step of both rounds. The retrained head raises acceptance but not enough to
pay for a deeper draft. Depth stays 2, so no quality run was repeated.

### 9. Open upstream pull requests

About 110 of the 300 open pull requests touch this model's path; eight were read. None was taken: each targets a path
production does not use (non-MTP decode, fixed depth 1, verify batches of 7, 8 or 16 rows where depth 2 uses 3, other
hardware, contexts over 100K), or reorders concurrent cold prefill, which the traffic below does not have, or is a
large cache change without review. #5998, carried by the previous production build, conflicts with the new tag and
was dropped; the workload it was kept for (agent-tools) is faster on the new tag without it (section 2).

### 10. What production traffic looks like

**Observed** in four days of production logs (counts and sizes only): about 12,400 requests a day, prompts of about
1,000 tokens of which 58 come from cache, output 72 tokens at the median and 310 at the 99th percentile, generation
1.6 s at the median, about 6.6 busy hours a day.

**Corrected 2026-12-29, after promotion.** This paragraph first said requests arrive one at a time, inferred from the
absence of any batched-MTP line in the logs. That inference was wrong: a multi-row batch never starts MTP, so the line
cannot appear. Counted directly, about 32% of requests overlap another one in generation time (seven days, 17% to 40%
by day). Section 12 re-checks the decision against that.

This is why three results weigh as they do:

- Single-request decode on short prompts is the number that reaches the user. The new build and the retrained head
  both raise it; the table on SSD lowers it by about 20%.
- The new build's lower SLO goodput for eight simultaneous cold 4K requests (section 2) is further from the traffic
  than the steps where it is ahead: real overlap is mostly two requests of about 1K tokens. It was first dismissed as
  traffic that does not occur, which was wrong (above); section 12 measures the overlapping traffic itself.
- Memory is not the binding constraint while swap I/O is near zero (0.07 MB/s median during the stability run), so
  3-bit weights and the table on SSD buy headroom that is not being used.

### 11. After promotion

On the production port with live traffic: the 11 checks passed in 3 of 4 runs. The first run failed `determinism`
(two identical temperature-0 requests returned different text). Twenty identical requests were then sent to each
build under live traffic: the new build returned 4 distinct texts (17 the same), the previous production build 3
(17 the same). **Measured:** greedy output is not bit-stable on either build under live traffic. The isolated
benchmark server passed `determinism` in every round on both builds.

**Cause, measured the same day:** a second request in flight. Sixty identical temperature-0 requests were sent to
production and each reply's hash was joined with the server's counters for that request. Of the 42 usual replies, 41
ran alone. Of the 18 different ones, 17 had a live request overlapping them; in those the server reports MTP inactive
for the multi-row batch and resumes it when the other request ends, or never starts it. **Observed** in the source:
rows that share a decode step take the standard multi-row decode, and MTP is engaged for single-row batches only.
**Inferred:** that path's arithmetic differs from the single-request path in the last bits, a near-tied token flips,
and the text diverges from there. **Not established:** which kernel differs, and whether the two builds differ in
rate. This is not the single-request verify-width dependence of jundot/omlx#4214; this model verifies row-exact, and
a request running alone is repeatable.

### 12. Real traffic after promotion

One half hour of production traffic with no test requests in it, against the same half hour on two earlier days on
the previous build (a third day had 2 overlapping requests and is left out). Requests with prompts of 600–1400 tokens
and 40 or more output tokens; server-side decode speed, median.

| | previous build, day 1 | previous build, day 2 | new build |
|---|---|---|---|
| requests | 255 | 221 | 143 |
| running alone, tok/s | 132.3 | 132.1 | 137.8 |
| overlapping another request, share | 44% | 37% | 21% |
| overlapping another request, tok/s | 75.9 | 78.4 | 80.9 (n=30) |

**Measured:** no regression on overlapping traffic, on one half hour. **Measured:** the gain for real single requests
is about 4%, not the 15% of the 4K benchmark step: real replies are 72 tokens at the median and the benchmark's are
longer. Not a controlled comparison: the days differ in load and in what was asked.

## Decision

| | Before | After |
|---|---|---|
| oMLX | upstream `5872dbca` + #5998, #6376, #6377 | upstream tag `v0.8.10.dev1` (`3c6dee19`), no patches |
| mlx | 0.32.5 | 0.33.0 |
| weights | oQ4e-mtp, revision `1818a053` | oQ4e-mtp, revision `b2ba2a33` (retrained MTP head only) |
| MTP | fixed depth 2 | fixed depth 2 |
| concurrency / hot cache / SSD cache | 8 / 4 GB / 100 GB | unchanged |
| n-gram table | resident | resident; SSD offload documented as the response to memory pressure |
| KV quantization, SpecPrefill | off | off |

Against the gates: every quality gate passes (section 3), agent tasks 5/5 on both tasks with lower wall time, no
failed request in any run, stability flat. The ICE5 ranking that prompted the review did not carry over: oQ3e is level
with oQ4e on these tasks, not above it, and oQ4e is not below either.

Why not the others:

- **oQ3e**: quality level, 2–4 GB less memory, sustained-mixed goodput lower in its one round, long tool session and
  agent tasks not run. Nothing to gain while memory is not binding. It is the fallback if 4 GB starts to matter.
- **oQ3h**: tool-call accuracy 0.790 against a gate of 0.930.
- **STQ-4**: needs a different server; not run (section 6).
- **n-gram table on SSD by default**: −8 to −12 GB for about −20% decode on the requests that are nearly all the
  traffic. Off by default, one setting to turn on.

The previous production build, its weights, its settings and its cache are kept whole as the rollback; switching back
and forward again was run once during the promotion.

Open, in order of value:

1. More than one hour under load on the new build.
2. Two overlapping 1K requests, old build against new, as a controlled step: the traffic's real concurrent shape was
   only checked on live traffic (section 12).
3. Which kernel makes multi-row decode differ from single-row (section 11), if repeatable greedy output under load is
   ever needed.

## Errors in the run

- The first M serving runs used P's weights: `bench-run.sh` re-read the machine's local settings and overwrote the model
  path it was given. Found because M's MTP counters equalled P's to the token. Fixed in `bench-run.sh`; the two runs
  are kept as `Pdup` (repeats of P) and M was run again. The `tools` run of that pass used M's weights (a separate
  server start) and is kept.
- A smoke run's tail failed on a script edited while it ran; it produced no data used here.
- The first stop signal for the stability load matched no process (wrong pattern), so the load ran 9 minutes longer than the owner asked. No effect on the data.
- Two waits on the test queue matched their own command line and never ended; they were stopped by hand. No effect on the data.

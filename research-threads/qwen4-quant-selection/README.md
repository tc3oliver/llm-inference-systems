# Qwen4-35B-A3B: which quantization should a 64 GB M4 Max serve?

Opened 2026-12-29. **Status: plan and gates written before any request was sent; results below when they exist.**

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

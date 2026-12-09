# New-model optimization playbook

**Status: research procedure, not a benchmark result.** Apply this to each new
model to decide what to measure, what to change, and when to stop. The unit of
research is a falsifiable question, not a model release or a list of patches.

## 1. Intake and reproducibility

Create an intake under `research-threads/` using
[the template](new-model-intake-template.md). Record primary sources and
immutable revisions for weights, config, tokenizer, chat template and runtime.
Inspect actual config and code instead of inferring support from architecture
names. Record model modalities, parameter groups (including offloaded tables),
layer types, state geometry, routing, precision, context limits, speculative
heads and required operators. Distinguish documented support, local smoke
tests and measured performance.

Record hardware class, accelerator count, memory, software and driver
versions, precision, parallelism, launch settings and effective sampling
configuration. Pin revisions. Follow the existing [data policy](../DATA_POLICY.md).

## 2. Baseline before optimization

Run a smoke test for load, generation, streaming, cache reuse, stop handling
and relevant tool parsing. Record unsupported paths and failures; do not
replace them with synthetic results. Establish the highest feasible reference
precision for quality evaluation, the documented deployment recipe for
operational comparison, and a matched control for each intervention.
Record effective precision separately for weights by component, activations,
accumulation, KV, indexer and recurrent state. A BF16 checkpoint requantized
at load is not a BF16 execution baseline. If a high-precision reference does
not fit, state the limitation. Disable optional optimizations individually
where supported; native sparse attention need not have a dense-equivalent
switch.

Start with a small matrix: 1K/8K/32K prompt tokens, 128 output tokens,
concurrency 1/4, cold and warm prefix, fixed workload seeds, at least three
measured repeats after warmup for screening (12 cells, 36 request groups
per configuration). Cold means verified empty reusable state; warm means a
defined priming request and observed cache hit. Record generation limits,
reasoning mode, template, actual generated tokens and early stops. Expand context and concurrency geometrically
only after correctness, memory and stability gates pass. Record actual token
counts and effective settings. Separate OOM, unsupported and unmeasured cells
from valid zero values. Use paired, interleaved trials where possible; retain
all runs and report spread rather than the fastest run. Increase repetitions
for confirmation based on pilot variance and minimum meaningful effect.
Report sample count, median, spread and paired effect. Three repeats cannot
establish p95/p99; use enough independent requests and report uncertainty,
accounting for within-session correlation. Keep arrival process fixed, and
distinguish client-side from server-side timing. TTFT ends at the first
generated token; TPOT is elapsed time from first to last token divided by
the number of subsequent tokens (null for fewer than two output tokens).
Aggregate throughput uses workload wall time, not the sum of request times.

Include isolated prefill/decode, mixed serving, and growing multi-turn sessions
with fixed continuation traces. For real agent tasks, record success, elapsed
time, tokens and tool rounds; differing trajectories are outcomes, not
matched request-level comparisons. Respect [data policy](../DATA_POLICY.md).

## 3. Profile and select hypotheses

Measure TTFT, TPOT/inter-token latency, end-to-end latency, input/output
throughput, tail latency, peak device/host memory, cache hits, reusable
checkpoint and uncached suffix where observable. Profile compute, memory
traffic, launch overhead, communication, CPU transfers and scheduling. Keep
the profiling run separate from the timed run when instrumentation adds cost.
Identify the dominant bottleneck at each workload shape.

| Area | Candidate interventions | Required checks |
| --- | --- | --- |
| Weights | Per-group mixed precision, INT4/FP8, quantization sensitivity | Memory, real kernel path, quality delta |
| Model compression | Structured expert/layer pruning, low-rank approximation, distillation, recovery fine-tuning | Separate weight-changing study; held-out quality, actual runtime savings, training cost |
| Attention and recurrent state | Fused kernels, KV/state precision, block geometry, prefix reuse | Position and state restoration, long-context quality |
| MoE / embeddings | GEMM tiling, dispatch, routing balance, table residency, transfer and locality | Expert routing, lookup correctness, tail latency and memory |
| Speculation | MTP or draft models, depth and adaptive control | Verify cost, accepted tokens per cycle, end-to-end gain and output correctness |
| Serving | Continuous batching, scheduling, prefix policy, TP/EP, prefill/decode separation | Session latency, QoS, communication and resource costs |

Screen cheap runtime settings first. Use profiles and evidence to prioritize
changes; skip unsupported or irrelevant techniques explicitly. Rank candidates
by observed bottleneck, end-to-end impact, quality risk, effort and resource
cost; reprioritize as evidence arrives. Do not launch a
training campaign or quantize every component just because the model is new.
Treat deployment of a smaller artifact as a separate question from whether a
kernel makes the same model faster.

For the order of the compression tools and what did not pay on Qwen4, see
[optimization recipes](optimization-recipes.md).

## 4. Experiment and validation gates

Before a numbered experiment, define hypothesis, mechanism, control, one
primary metric, workload, quality budget, stopping rule and resource budget.
Use the existing [manifest schema](../schemas/manifest.schema.yaml) for
completed experiments; planned protocols remain explicitly unmeasured.
Do not assign a measured evidence level to a planned manifest.
Change one factor at a time before testing interactions. Predeclare acceptance
criteria per workload. A useful candidate improves an end-to-end objective
without violating its correctness, quality or resource budget; a negative
result is equally publishable. For approximate methods measure held-out
perplexity or task scores, coding, reasoning, tool use and long-context tasks
as applicable. Evaluate text and vision separately when the model supports both.
Use exact or tolerance-based reference checks for semantics-preserving paths
as appropriate; do not equate greedy agreement with all downstream quality.

Re-run the winning configuration against the original baseline on representative
workloads. Confirm effect size and variation, cache behaviour and regressions.
For cross-runtime work match model, revision, precision, token geometry and
metric semantics; otherwise report separate observations, not a causal
comparison. Do not infer cross-hardware performance from a single device.

## 5. Repository layout and incremental tooling

| Location | Responsibility |
| --- | --- |
| `research-threads/` | Model intake, hypotheses, blockers, negative screening |
| `experiments/exp-NNN-*/` | Promoted question, config, findings and limitations |
| `harness/`, `workloads/` | Reusable runner, workload generation, telemetry |
| `schemas/` | Versioned run/manifest contracts and nullable metrics |
| `data/`, `analysis/`, `figures/` | Sanitized raw measurements, analysis and reproducible plots |
| `RESEARCH.md`, `README.md` | Research index, verified findings and scope |

The existing harness is oMLX-specific in lifecycle and telemetry. Extract a
backend interface only when a second runtime is actually available. Keep the
existing oMLX behaviour and run records compatible; test lifecycle, request
formatting, cache reset, unsupported features, metric normalization and
resumption. Separate portable request timing from optional runtime counters.
A backend should expose capabilities, start/attach/stop (only its own
process), request, reset, and collect telemetry; unavailable metrics are null.
Add model inspection and profiling helpers only when exercised by an experiment.
Do not create unused framework directories or replace the research repository
with a serving library.

The qwen4-amd thread drove vLLM on ROCm with shell scripts and no backend
interface. The parts a second vLLM or ROCm thread would repeat are in
`research-threads/qwen4-amd/scripts/grade/`: launching one arm in a container
on a leased GPU (`serve_arm.sh`), the timed and quality blocks
(`speed_block.sh`, `eval_block.sh`, `gsm8k_serial.sh`, `kl_pair.sh`) and the
collector (`aggregate.py`). When that second thread starts, extract them into
`tools/` with tests, and leave the originals where they are: they are the
record of how the qwen4-amd numbers were produced. Runtime patches belong in the relevant upstream/fork;
weight artifacts belong in a separately licensed artifact repository.

## 6. Independent platform tracks

A model intake can have multiple agents working on different platforms at
the same time. Each owns its runtime-specific branch, pinned environment,
baseline, profiles, interventions and regression tests. Use separate git
worktrees or clones; do not share a mutable checkout or a results file.
For Qwen4, the initial tracks are Apple Silicon (oMLX/MLX) and AMD (ROCm/vLLM).
A blocked track does not block the other.

- Share the workload definitions, seeds, metric definitions, quality tasks,
  run schema and intake protocol.
- Keep platform results in disjoint run namespaces (experiment, platform,
  runtime, revision, configuration, seed and repeat); avoid duplicate
  experiment IDs. Use
  platform-specific subdirectories within the existing data layout when
  needed; never rename existing datasets.
- Each track compares an intervention against its own matched baseline.
  Report absolute results with their configuration and relative changes
  separately. Compare mechanisms or trends across tracks only when
  measurement semantics match; differing quantization, runtime or hardware
  cannot isolate a hardware effect.
- Maintain separate upstream branches/PRs for each runtime. A reviewer checks
  the results and regressions independently of implementation. Do not wait
  for unrelated platform PRs before running the next experiment.
- Record blockers, failed runs and next tasks in the platform's research
  thread. Reconcile shared changes and experiment IDs when integrating results.

## 7. Execution and publication

Parallelize independent work: architecture/source review, baseline and
telemetry, profiling and hypotheses, quality/evidence review. Coordinate GPU
allocation so timed runs do not compete for the same device; dependent tests
wait for their baseline, not for unrelated documentation PRs. Continue
independently through research, implementation, benchmarking and review.
Do not stop at each PR or experiment; move to the next useful task. Use
reviewable PRs and applicable tests.

Promote a thread when its question and control are ready for an experiment;
label the experiment planned until data exists. Publish measured/derived/
inferred claims using [EVIDENCE.md](../EVIDENCE.md). Link raw records,
reproduction steps, figures, limitations and upstream PRs. Keep failed runs
and negative results. Update the research index. Preserve existing paths,
historical results and evidence boundaries; do not retroactively promote claims.

The first application is [Qwen4](../research-threads/qwen4-inference-optimization.md).

## 8. Keeping the record cumulative

A thread outlives the session that started it, and usually the agent too. The
rules below are what let the next one pick it up without reading the history.

**Thread layout.** A thread starts as one page from the
[intake template](new-model-intake-template.md). When it has data of its own it
becomes a directory under `research-threads/`:

| file | role |
| --- | --- |
| `README.md` | index: one row per topic page with its status, and a status line at the top |
| `FINDINGS.md` | numbered results log, newest first; each entry carries its evidence label and what it feeds |
| `<topic>.md` | one page per question: predeclaration, method, result |
| `data/README.md` | provenance and row count for every file under `data/` |
| `config/` | run configs, when the harness drives the runs |
| `article-notes.md` | the article outline, pointing at the findings that carry each number |

Thread data stays beside the thread rather than in the top-level `data/`, and
[`data/README.md`](../data/README.md) links to it. An existing path is never
moved to fit this layout.

**Finding numbers.** Numbers restart in each results log and are never reused
or renumbered. A correction is a new entry that names the one it corrects;
the old entry stays. When an open thread's log passes about 1,000 lines,
start a new file for later entries (for example `FINDINGS-2.md`), continue
the numbering, and link both files from the thread README; the first file
keeps its path. Outside its own thread a finding is cited with the thread
name, as in "qwen4-amd F53".

**Registration.** A new thread gets a row in
[`research-threads/README.md`](../research-threads/README.md) in the commit
that creates it. A pull request gets a row in [`UPSTREAM.md`](../UPSTREAM.md)
in the commit that first mentions it, and a state change updates that row,
the "last checked" date and every page that states the old state.

**Closing a thread.** Write a close-out finding that says which directions
were tried, which gate each one missed and what state each pull request is
in. Then, in the same change: put the status line and close date at the top
of the thread README, update its row in the thread index and the pull request
ledger, and replace any "no measurements" or "in progress" wording about the
thread in `README.md`, `RESEARCH.md` and the intake page. Scratch directories
and leased resources are released outside the repository; nothing about
them is recorded here.

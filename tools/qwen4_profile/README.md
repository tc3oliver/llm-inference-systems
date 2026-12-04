# qwen4_profile

Per-component timing of the oMLX-vendored Qwen4 language model, for attribution:
which module owns the time at a given context, and which kernel path each
module actually took. It is an investigation tool, not a benchmark. Nothing it
prints is a step latency.

    # seconds, random tiny model with the real layer types (needs mlx + an oMLX checkout)
    OMLX_SRC=<omlx checkout> python -m tools.qwen4_profile --tiny --mtp --out tiny.json

    # real checkpoint: refused unless the GPU is yours to perturb
    python -m tools.qwen4_profile --checkpoint <dir> --allow-real-model \
        --contexts 1024,8192,32768 --chunk 2048 --mtp --ple-mode resident --out profile.json

Tests: `uv run --extra dev pytest -q tests/test_qwen4_profile.py`. The pure
accounting tests run in the repo environment; the tiny-model tests skip cleanly
when `mlx` or `omlx` is not importable (set `OMLX_SRC`, and use an interpreter
that can import mlx).

## Method

For each context C the tool prefills in chunks without profiling, profiles the
final chunk (`prefill_chunk@C`), then runs warm-up and unprofiled decode steps
(`unprofiled_ms_per_step`), then profiles the same number of decode steps
(`decode@C`). With `--mtp` it also times one MTP draft pass (`mtp_draft@C`). The
cache keeps growing across phases; each phase records its `offset`.

A wrapped module call is `mx.eval(inputs)`, start timer, call, `mx.eval(outputs)`,
stop timer. Wrapping patches `__call__` on the class and dispatches on
`id(module)`, so no module changes type (the fused kernels test
`type(x) is nn.QuantizedLinear`). Only coarse modules are wrapped: embedding,
PLE layer and its table lookup, each HC, GDN, QSA attention, QSA indexer, MoE
block, router, routed experts, shared expert, decoder-layer glue, final HC
mixer, lm_head, MTP head and its inner modules (`mtp_*`). Projections inside
them are not wrapped.

- **Inclusive** = the wrapped call. **Exclusive** = inclusive minus directly
  wrapped children, so exclusive times sum to `total`
  (`exclusive_sums_to_total`). Work between children, including lazy work
  forced inside a parent, is on the parent; `exclusive_includes` says what that
  contains for each parent component.
- `calls_per_pass` counts re-entrant calls: the HC module calls itself again
  after applying a pending residual write, so it can read 2 per layer
  position. Exclusive time is unaffected.
- `qsa_indexer` is timed through `Qwen4ExpQSAIndexer.from_projected`. On the
  gathered decode route the indexer is not called at all, and its work sits in
  `qsa_attention` exclusive. `never_called` lists registered modules that were
  not invoked in that phase (bypassed or fused into a parent).

### Which path ran

Each phase has `paths`: calls per pass of the kernel entry points
(`qsa_fast.*`, `attn_fused.*`, `hc_fused.*`, `hc_prefill_nax.*`,
`hc_projection.*`, GDN prework) and of the branch methods in
`Qwen4ExpAttention` (`_gathered_text_prefill`, `_gathered_text_decode`,
`_masked_decode`, `_fused_forward`, `_row_exact_*`) and `Qwen4ExpGatedResidual._forward`
(the canonical HC path). A path that is absent was not taken. Counts only, no
extra syncs, unless `--time-paths`, which syncs around each entry point and
therefore also lengthens the module timings that contain it.
`environment` records GPU architecture, NAX availability, whether the native
kernels loaded, and whether the fused HC and fused attention rows are enabled
for this process. `log_lines` keeps the runtime's own "not used / engaged"
messages from the run.

### Sync overhead

Synchronizing at every module call serializes CPU graph building and GPU work
that normally overlap, so the wrapped decode step is longer than the real one.
Three numbers bound it, none of which removes it:

- `overhead.identity_wrapper_us_per_call`: Python cost of the wrapper on an
  empty module with already-evaluated inputs.
- `overhead.eval_roundtrip_floor_us`: one `mx.eval(x + 1)` round trip, the lower
  bound on what each extra sync costs.
- `decode@C.measured_overhead_ratio`: profiled wall time over the unprofiled
  step time measured in the same process just before. Prefill has no repeatable
  pair; `unprofiled_same_size_chunks_ms` are earlier chunks of the same size at
  other offsets, so they are not a matched pair.

On the tiny model the ratio is several-fold because every op is dispatch bound;
on the real model the ratio is the number to read before trusting the shares.
Use the shares for ranking, never to subtract from an unprofiled latency.

## Limits

- Random tokens and random tiny weights say nothing about quality or about
  real-model speed. The tiny model does reproduce which branches are taken
  below and above the QSA budget and whether HC fusion is eligible.
- The first call of a kernel specialization compiles it. A throwaway chunk and
  `--warmup` decode steps absorb most of it; a new context length can still hit
  a new specialization.
- Modules called under `mx.compile` cannot be synchronized; they are timed as
  part of their caller and listed in `untimed_under_compile`. Not exercised
  here: the real load applies `compile_hyper_connections`.
- Real-checkpoint loading (`cli.load_checkpoint`) follows oMLX's load order
  (runtime configure, sanitize-on-load, lazy load) but was written without a GPU
  free to run it. Treat the first real run as its smoke test.
- `--max-seconds` (default 110) stops between steps; the output then has
  `truncated_by_deadline: true` and fewer contexts.

## Metal capture

`--metal-capture out.gputrace` re-executes the process with
`MTL_CAPTURE_ENABLED=1` (it must be set before Metal initializes) and wraps the
first profiled decode phase in `mx.metal.start_capture` / `stop_capture`. The
path must not exist. Keep captures to a few decode steps (`--decode-steps 2`);
open the trace in Xcode. Capture was not run here.

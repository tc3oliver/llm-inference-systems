# Does KV or recurrent-state quantization buy memory at long context on Qwen4 without costing speed or retrieval?

**Status (2026-12-07): Closed 2026-12-06: all five arms were inert (oMLX could not quantize the QSA cache on that build). Superseded by [`kv-quant-engaged.md`](kv-quant-engaged.md), which engaged it.**

Written 2026-12-05, before any run of this experiment.

## Question

oMLX can compress the KV cache. Qwen4 is a gated-delta-net (GDN) hybrid with few full-attention layers, so the
KV cache may already be small next to the weights. Is there enough to save at 32K and 64K to be worth a lossy
cache, and what does each option cost in speed and long-context retrieval?

## What oMLX offers (source read, research oMLX checkout, read-only)

| Option | Setting | Applies to | Qwen4 verdict |
|---|---|---|---|
| TurboQuant KV | `turboquant_kv_enabled`, `turboquant_kv_scheme: turboquant`, `turboquant_kv_bits` in 2, 2.5, 3, 3.5, 4, 6, 8 (`model_settings.py:542-544`) | per model, harness-settable | **Inferred inert**: the Qwen4 full-attention cache is `QSAKVCache`, whose comment says hybrid/TurboQuant caches cannot carry the indexer's raw keys and that only uniform quantization has a specialized class (`qwen4_exp/language.py:490`). The scheduler also refuses to pack a cache with `preserve_auxiliary_kv_state` (`scheduler.py:4302`). Run it as a no-op check, not as a candidate |
| Affine KV | `turboquant_kv_scheme: affine4` with bits 4, or `affine8` with bits 8 (`model_settings.py:181-191`) | per model | Supported path: `to_quantized` returns `QSAQuantizedKVCache`, which keeps the indexer state in float (`language.py:646`, `:1357`) |
| `turboquant_skip_last` | default true | per model | Leaves the last full-attention layer in float; with 10 such layers it keeps 10% of K/V uncompressed |
| GDN sidecar precision | `OMLX_GDN_SIDECAR_STATE_DTYPE` in fp32 (default), bf16, int8, rht_int8, rht_int16 (`boundary_snapshot_store.py:56`, `settings.py:1383`) | server-global, set at start | Applies only to GDN state saved to the SSD cache for prefix reuse, **not** to the live recurrent state during a request. Live state stays fp32 (`mamba_ssm_dtype`) and has no option |
| SSD / hot cache | `ssd_cache_max_size`, `hot_cache_max_size`, `hot_cache_write_through`, `hot_cache_only` (`settings.py:415-422`) | server-global | Storage tiers, not compression. Not an arm here |
| Eviction | LRU over cache blocks (`prefix_cache.py`) | server | Not a knob; out of scope |

The `ArraysCache` layers (GDN) have no per-layer precision setting. Whether the quantized schemes leave them alone
is read from `_apply_turboquant_kv_convert`, which converts only `KVCache` and `CacheList` members.

## Bytes per token, from `config.json` (Derived)

Config: 40 layers, `full_attention_interval` 4, so 10 full-attention (QSA) and 30 GDN layers; 2 KV heads,
`head_dim` 256; GDN 32 value heads, 128 key dim, 128 value dim, conv kernel 4; indexer head dim 128, 1 head.

| Item | Formula | Bytes |
|---|---|---|
| K+V, bf16, per token | 10 layers x 2 heads x 256 x 2 (K,V) x 2 B | 20,480 |
| Indexer keys, per token | 10 x 128 x 2 B, **assuming** bf16 and no pooled bank | 2,560 |
| GDN recurrent state, constant | 30 x 32 x 128 x 128 x 4 B (fp32), **assuming** that layout | 62.9 MB |
| GDN conv state, constant | 30 x 3 x 8192 x 2 B, **assuming** bf16 | 1.5 MB |

| Context | K+V bf16 (Derived) | Indexer (Inferred) | GDN state (Inferred) | Total (Inferred) | Weights (oQ4h-hc8, on disk) |
|---|---|---|---|---|---|
| 32K | 0.67 GB | 0.08 GB | 0.06 GB | 0.82 GB | 33 GB |
| 64K | 1.34 GB | 0.17 GB | 0.06 GB | 1.57 GB | 33 GB |
| 128K | 2.68 GB | 0.34 GB | 0.06 GB | 3.08 GB | 33 GB |

Where the memory goes: at every length the weights dominate (0.82 GB is about 2.5% of 33 GB at 32K, 9% at 128K).
The recurrent state is constant in context length and about 0.06 GB. The indexer's pooled bank
(`indexer_compress_ratio` 4) and the real state layout were not read, so the indexer and GDN rows are
**Inferred** sizes and could be off.

Upper bound on what quantization can save, K+V only. The bit counts assume an affine group size of 64 with a bf16
scale and bias per group (4 + 32/64 = 4.5 and 8 + 32/64 = 8.5 bits per value); the group size was not read from
the source, so these figures are **Inferred**. Affine8 stores about 8.5 bits per value against 16, saving
about 47% (0.31 GB at 32K, 0.63 GB at 64K); affine4 about 4.5 bits, saving about 72% (0.48 GB at 32K, 0.97 GB at
64K), less one layer if `skip_last` is on. That is 1.5% of weights at 32K for affine4. Against the worth-it floor below (2% of the footprint, about 0.68 GB), affine4 falls short at 32K (0.48 GB)
and clears it at 64K (0.97 GB, before skip-last). The expected result is therefore: not worth it at 32K, borderline
at 64K, and worth checking toward 128K; the experiment exists to check that and to find any speed or quality cost.

## Arms

One build, one checkpoint (oQ4h-hc8, MTP off, SpecPrefill off, thinking off), research port only, through the
GPU job wrapper. Each arm is a model reload with the setting applied.

Family A, live KV (per-model settings):
- **off**: `turboquant_kv_enabled` false.
- **affine8**: scheme affine8, bits 8, `skip_last` default.
- **affine4**: scheme affine4, bits 4, `skip_last` default.
- **affine4-all**: affine4 with `turboquant_skip_last` false. Separates the skip-last cost.
- **turboquant4**: scheme turboquant, bits 4. Expected inert; a server log line naming zero converted layers, or
  a 400, is the result. If it does convert, the indexer state was dropped and the quality arm decides it.

Family B, SSD sidecar (server-global, a separate server start per arm): `OMLX_GDN_SIDECAR_STATE_DTYPE` fp32, bf16,
int8. Measured only as warm-resume cost and output agreement; it cannot change live memory.

Every arm applied is checked with `research-threads/qwen4-mac/scripts/check-settings.py` before timing. A
record's `model_settings` is what the cell applied, not a readback.

## Runner (pre-run edit, nothing has run)

`tools/optkit/kv_arms.py` builds one `harness.run` config holding every (round, arm, length) cell with the arm
order rotated per round, so settings changes between cells reload the model and each round is one time window.
Every arm names every KV key (`turboquant_kv_enabled`, `_scheme`, `_bits`, `turboquant_skip_last`) plus MTP and
SpecPrefill off, because oMLX merges a settings PUT into the stored settings. Only the 32K cells record output
(the agreement prompt); the output sidecars stay out of the repository. Needle retrieval is a separate pass
after timing, one per arm, through `evals.run` against the same server with the arm's settings re-applied. The
`turboquant4` log-line check is not automated; read the server log after that arm.

## Metrics

| Metric | Source | Prompts |
|---|---|---|
| Peak memory | `peak_rss_gb`, sampled every 250 ms: a lower bound, includes touched mmap pages | 32K, 64K, cold cache |
| Prefill tok/s | `prompt_tokens / prefill_s` | 32K, 64K |
| Decode tok/s | `decode_tps`, 128 output tokens | 32K, 64K |
| Retrieval | `evals.run --tasks needle --needle-lengths 32768,65536`, `--no-thinking`, n 20 per length, same seed every arm | needle built by `evals/tasks.py` |
| Output agreement vs off | `output_sha256` and first-divergence index on one 32K prompt from `workloads/generator.py` (code, seed 453), greedy, 128 tokens, `record_output` | 32K |

Quality is not measured by `tools/quant_kl`: it scores the model in-process through `lm(ids)` and never builds the
server's KV cache, so it cannot see this change. Long-context KL would need a server logprob path, which is not
assumed to exist.

## Design

Three rounds. Each round runs every arm once in a rotated order (`tools/optkit/compare.py:rotation`), so no arm is
always first or last, and every arm of a round is run within the same session window: two arms compared across
rounds are not a pair. Cold cache before every timed request, one warm-up not counted. Decode and prefill are
medians of three. The needle task runs once per arm, in round 0, after timing, and is not paired in time.

## Reading rule

- Speed: a difference under 3% against **off** (median of three, same round) is no effect. Three repeats cannot
  resolve less.
- Memory: report the delta in GB against **off** at the same length. Compare it with the Derived K+V saving above;
  a delta far from it means the saving is not where the table says. `peak_rss_gb` is a lower bound and
  includes mmap pages, so a delta under about 0.1 GB is noise and is not read.
- Retrieval: an arm fails if its needle accuracy is below **off** by more than the width of the Wilson interval
  at n 20, which is wide (roughly +-20 points at 50%); a pass means "not distinguishable at this n", not "lossless".
  A passing arm with divergent greedy output at the first 128 tokens is reported as such.
- An arm is a candidate only if speed is within 3% (or faster), retrieval does not fail, and peak memory
  falls by at least 2% of the off arm's peak footprint at that length (about 0.68 GB for 33 GB of weights). If no arm
  clears the last condition at a length, the finding is that KV quantization is not worth it for Qwen4 at that length.
  The floor was changed from an absolute 0.1 GB before any run: 0.1 GB could never fail the expected 'not worth it'
  outcome, since it is below every Derived saving.

## Not established

That affine4 or affine8 is lossy or lossless for quality beyond the needle set; that the indexer or GDN byte sizes
above are right; that anything holds past 64K (128K is Derived only); that the sidecar dtype affects anything
but SSD-cache bytes and resume.

## Outcome (2026-12-06)

Run through the GPU job wrapper on the research port: oQ4h-hc8, three rounds, five arms, 32K and 64K cold prompts
(33,460 and 66,844 tokens), 128 output tokens, arm order rotated each round
(`data/raw/kv-state-quant/raw.jsonl`, 30 rows, `config.yaml`). Medians of three:

| Arm | 32K prefill tok/s | 32K decode tok/s | 64K prefill tok/s | 64K decode tok/s | 32K peak RSS GB | 64K peak RSS GB |
|---|---|---|---|---|---|---|
| off | 1665 | 90.3 | 1630 | 84.5 | 32.0 | 32.2 |
| affine8 | 1666 | 90.6 | 1630 | 83.8 | 32.4 | 32.4 |
| affine4 | 1664 | 90.0 | 1630 | 84.3 | 32.2 | 32.3 |
| affine4-all | 1666 | 90.2 | 1629 | 84.5 | 32.4 | 32.5 |
| turboquant4 | 1666 | 90.4 | 1630 | 84.6 | 32.5 | 32.6 |

**Measured: no arm differs from off.** Every speed is within 1% of off (rule: under 3% is no effect), and the
greedy 128-token output at 32K has the same SHA-256 in all 15 runs (all five arms, three rounds). Peak RSS is about
32 GB in every arm, which is the memory-mapped weights; it cannot resolve a 0.5 to 1 GB cache and the arms read
0.2 to 0.4 GB *higher* than off, inside the noise (the first off row of each length, 2.8 and 2.4 GB, was sampled
mid-load and is an artefact).

**Inferred, and the reason the table is uninformative: none of the arms quantized anything.** The server logged
"KV cache compression enabled" for each affine and turboquant arm, but never a "converted N cache layers" line, and
its cache signature reads `turboquant_kv_bits=None` in every arm. The scheduler's `_turboquant_eligible` returns
false for a cache with `preserve_auxiliary_kv_state`, which is `QSAKVCache`'s class attribute, and that check is not
scheme-specific. So the affine arms the predeclaration called the supported path were inert too; the
"turboquant4 is a no-op" expectation held, but it did not distinguish the arms. This reading is from the source and
the missing log line; no run isolated it. Identical outputs and speeds are what an inert setting would give.

**Not measured: retrieval.** The needle pass failed in all five arms with HTTP 404: the runner passed the server
URL without `/v1` to `evals.run`. The failed summaries are kept as `needle-<arm>.failed.jsonl`. The runner is
fixed (`tools/optkit/kv_arms.py`, and the same line in `compare.py`), but the needle was not rerun, because with the
cache unquantized every arm serves the identical model state and a needle score would only measure run-to-run noise.

**Verdict:** no arm improves memory at any quality cost, because no arm changed memory. Nothing here supports or
refutes KV quantization for Qwen4; oMLX on this build cannot quantize its QSA cache. Whether a build that can
(for example one that quantizes K/V and keeps the indexer keys float, as `QSAQuantizedKVCache` suggests) saves the
Derived 0.3 to 1.0 GB at 32K to 64K is still open, and by the Derived table it would be small next to 33 GB of
weights. The sidecar-dtype family (B) was not run.

## Upstream

The no-op was confirmed on upstream main `8b153658`, and upstream already tracks it. Each entry
is open at the time of writing (2026-12-06):

- jundot/omlx issue #5986: QSA KV quantization is accepted and logged as enabled but never applied. Open at the
  time of writing (2026-12-06).
- jundot/omlx PR #6015: affine4 and affine8 KV on QSA layers. Open at the time of writing (2026-12-06).
- jundot/omlx PR #6022: TurboQuant KV for QSA layers. Open at the time of writing (2026-12-06).

The two PRs would change the "inert" reading above only if merged and rerun here; the measurements in this file
are of the build named in the outcome, not of either PR.

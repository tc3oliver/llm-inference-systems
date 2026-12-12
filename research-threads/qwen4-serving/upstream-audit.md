<!-- Audit date 2026-12-12. Upstream = jundot/omlx at 5872dbca; production base = upstream 546aa681. Read-only: nothing was posted upstream. -->

# Upstream audit: Qwen4 serving (2026-12-12)

All state below was **Observed** through the GitHub pulls and issues API on 2026-12-12, and ancestry through
`git merge-base --is-ancestor` against the two bases. Open PRs change daily; re-read before relying on a row.
No benchmark in this file is ours: every throughput or memory figure is the PR author's own claim on their own
hardware (mostly M5 Max 64-128 GB, a different GPU generation from the M4 Max used here) and is **not
reproduced**.

## 1. Merged, and whether each base has it

| PR | What | upstream/main 5872dbca | production base 546aa681 |
|---|---|---|---|
| #5167 | qwen3_5 deferred ragged MTP rollback realignment | yes | yes |
| #6000 | pin Qwen4 hyper-connection projections to a fused-kernel width | yes | yes |
| #6052 | batched QSA decode: per-row selection and gathered attention kernels | yes | yes |
| #6170 | MTP: materialize the whole head cache while priming | yes | **no** |
| #6199 | fused batched GDN verify with per-row deferred rollback | yes | **no** |
| #6244 | compact MTP prefix snapshots | yes | **no** |

93 commits separate the two bases. Other merged items in that range that touch this program: #6100 (sparse KV
memory setting, Splash), #6105 (preserve the Qwen4 PLE table in quant), #6069 (Splash counts Qwen4 streamed PLE
rows), #6306 (drop the paged block table when a request finishes), #6305 (persist SSD cache read order across
restarts), #6311 (skip boundary snapshots when `skip_cache_store`), #6168 (canonical decode positions after
media). Rebasing production onto upstream/main picks up #6170, #6199 and #6244 at no cost to us, which is the
cheapest gain in this audit; it still needs its own matched A/B.

## 2. Open and reusable

| PR | Author | Size | State | What it gives |
|---|---|---|---|---|
| #6015 | stereosurfer | 16 files, +2398 | clean | affine4/affine8 KV quantization on QSA layers (fixes issue #5986), reuses the existing `turboquant_kv_scheme` setting; adds quantized cache handlers for SSD |
| #6079 | DT-HJ | 18 files, +2832 | clean | INT8 QSA KV with fused kernels, batched quantized cache, 8-tensor packed INT8 SSD blocks. Includes `qsa_nax.py`, an NAX prefill kernel |
| #6364 | artyomtrofimenko4-hub | 6 files, +697 | unstable | fixes #5952: per-row tails in `BatchQSAKVCache.trim_right`, reusing #5167 |
| #6341 | gonokie | 5 files, +143 | clean | avoid mixed-batch KV realign past `_MAX_TAIL` on plain layers (small, MTP) |
| #6342 | gonokie | 4 files, +484 | clean | per-model singleton MTP park memory, faster loss detection (~39 to ~13 cycles); fixes #6096 |
| #6169 | Nizlan | 2 files, +169 | dirty vs main | bound QSA prompt-priming cache growth |
| #5998 | tc3oliver (ours) | 4 files, +806 | clean | fused one-token and verify-window experts for grouped oQh |
| #5666 | DT-HJ | 28 files, +1851 | dirty vs main | GDN state codec for embedded payloads, auto-fallback layouts |
| #6098 | joshuaswarren | 7 files, +422 | clean | dedupe identical cross-layer tensors in SSD cache blocks and GDN sidecars |
| #5944 | joshuaswarren | 2 files, +311 | clean | snapshot the decode-end state so a follow-up turn resumes at the reply end (hybrid GDN) |
| #6278 | joshuaswarren | 2 files, +48 | clean | scheduler promotes queued requests past a cache-freshness-deferred head |
| #5542 | zviratko | 3 files, +238 | unstable | bound the memory-pressure requeue store; aborts can interrupt it |
| #6335 | gonokie | scheduler | clean | end memory-requeue serial admission once each request decodes again |
| #5276 | joshuaswarren | 20 files, +352 | clean | opt-in multi-row M1-kernel route for 3-5 row batched decode. **M1-class GPUs only** (`applegpu_g13`); not applicable to M4 Max |
| #6240 | masterfasa | 4 files, +1637 | clean | opt-in 16 KiB-aligned `F_NOCACHE` slab store and layer-major prefetcher for the SSD cache |
| #6241 | masterfasa | 4 files, +1138 | clean | decode-time sparse KV SSD paging (QSA/CSA2/DSA/MSA) |
| #6286, #6179 | nodelike, robrrrrt | MoE offload | open | two-tier slot cache; offload FP/oQh Flash-Next experts. Relevant only if experts are offloaded; the memory-bound case here is PLE/KV, not experts |

"Reusable" means the diff touches a path we run; none was built or measured here.

## 3. Overlaps and conflicts

**#6015 against #6079.** Both rewrite the same files: `qwen4_exp/language.py`, `qsa_fast.py`, `cache.py`,
`type_handlers.py`, `type_registry.py`, `paged_ssd_cache.py`, `memory_monitor.py`, `scheduler.py`. They cannot be
stacked as they stand. #6079's own description says it overlaps #6015 and that it will drop its `qwen4_qsa_kv_bits`
knob and rebase onto #6015's `affine8` path once #6015 lands. So the order is #6015 first, and #6079's residue is
the NAX Q8 prefill kernel, the 1-pass gather-dequant, and the 8-tensor packed INT8 SSD format. Both authors measure
on M5-generation hardware. #6079's NAX kernel is gated on the M5 GPU (`applegpu_g17s`); on an M4 Max only its
non-NAX parts (gather-dequant, fused SDPA fallback, packed SSD blocks) can apply. **Not established:** any speedup
of either PR on M4 Max.

**#6364 against #5952, #6199, #6341.** #6364 is the fix for #5952 (ragged rollback rolls the whole QSA bank on
qwen4_exp). It builds on #5167; #6341 edits `fused_batch.py` and `qwen35_deferred_realign.py`, the same mechanism.
A test merge (section 8) found #6364 and #6341 compatible with each other and with upstream/main (which contains #6199).
The #5952 reporter measured a 2-row MTP cycle of 118-149 ms against 46-49 ms for the same two requests as singletons at
500K+ context (their M5 Max numbers). This is the largest known scheduler-side gap for multi-tenant long context, and
it is already being fixed upstream.

**#6325 patches against #6015/#6079/#5666/#6098.** The issue offers patches (not yet PRs) that touch decode
growth, `extract()`, GDN block retention, MTP snapshot budget and the periodic pool clear. Item 3 (GDN state on fewer
blocks) is stated to complement #5666 and #6098. Items 1-2 touch the same cache classes as #6015/#6079.

**#6240 against #6241 and #6098.** Same author on the first two; both change `paged_ssd_cache.py`, and #6098
changes it too.

## 4. Already being worked on (do not duplicate)

- Ragged MTP rollback on qwen4_exp: #6364 (fixes #5952).
- QSA KV quantization: #6015 then #6079; the same commenter on #6325 runs a separate NVFP4 QSA KV branch from
  DT-HJ (`exp/qwen4-qsa-nvfp4-fp8-indexer` in their fork) and reports a 1M-token thread at 44.4 GB peak on a 64 GB M5
  Max. That is a third-party claim; the branch is not a PR.
- Memory copies on long contexts: issue #6325, patches offered.
- MTP park policy at long context: #6342.
- SSD cache layout and prefetch: #6240, #6098, #5666.
- Scheduler admission and memory-pressure requeue: #6278, #5542, #6335.

## 5. External references

| Reference | What it is | License | Reuse |
|---|---|---|---|
| DT-HJ fork branches (`perf/qwen4-qsa-int8-kv`, `exp/qwen4-qsa-nvfp4-fp8-indexer`) | source of #6079 and an NVFP4 QSA experiment | Apache-2.0 (same as oMLX) | code reusable, but see the NAX/M5 limit above |
| eatingDream/qwen4-lookahead | 41.46 MB FP16 MoE expert lookahead router for expert offloading; oMLX results are on a 16 GB M1 Pro with `F_NOCACHE` at 12.5% expert residency | MIT | relevant only if experts are offloaded; at 64 GB the experts are resident, so the gain does not transfer. Its README says to leave prefetch off at high residency |
| SaladDay/qwen4-mflashkv, lftxd1/MFlashKV-UVA | CUDA (RTX 5090 / 24 GB) SSD KV offload with lookahead prefetch | MIT | idea only (CUDA); same concept as #6241 |
| zouyee/dmlx | Zig runtime with DFlash2 speculative decoding and ANE prefill for Qwen4-35B-A3B-4bit; PLE streamed off-GPU | Apache-2.0 | a different runtime; its figures are its own and not matched to ours. Useful as a cross-check of PLE-streaming memory (it reports 7.6-8.6 GB peak RSS, which is a different configuration from oMLX) |
| mlx-lm #1849 | issue (IndenScale), open: paged KV storage with refcounts and copy-on-write, gather then the existing SDPA; reference code on a personal branch; asks mlx-lm whether it wants paged cache at all | mlx-lm is MIT | no maintainer decision, storage-only path has a gather regression by the author's own account; oMLX already has a paged cache. Idea only |
| mlx-lm discussion #2151 | "Running Qwen4-35B-A3B in 13.8 GB on a 24 GB M4 Pro" (CoderofTheWest, 2026-12-07): the COTW release below. Shares code and write-up in case pieces are useful upstream | n/a | see the COTW row |
| HF lazzyfair/Qwen4-35B-A3B-COTW-MLX-24GB ("COTW") | 3-bit GPTQ-calibrated experts on 1.05M tokens, no hot/cold MoE split, 40.96 GB PLE table as Q4 streamed from SSD with `F_NOCACHE` (10.88 GB), MTP K=3 sidecar, input-FWHT layers. Own runtime (`run.sh`, `runtime/*.py`, a C reader), not oMLX. Claims 14.15 GB load, 16.17 GB peak at 12.5K prompt, 632 tok/s prefill, 56-77 tok/s sampled decode, all on a 24 GB M4 Pro. 437 downloads | Apache-2.0 | a quantization recipe and a PLE `F_NOCACHE` reader. Targets the 24 GB regime, so most of it does not transfer to a 64 GB host where experts stay resident. Its own limits: verified only on one 24 GB M4 Pro up to ~12.6K tokens, no SWE-bench or MMLU-Pro run, a 12.2% higher teacher-forced think-KL than its v1. Stock loaders cannot read it (FWHT layers, sidecars), so it is not a drop-in for oMLX |
| HF austindixson/qwen4-35b-a3b-mlx-fused | code and two small artifacts (tool-call mask, abliteration direction), no weights; fused decode, DFlash2 drafter, 8-bit KV. M1 Max 64 GB: fused decode 34.6 to 38.6 tok/s, DFlash2 mean 51.4 tok/s, prefill +14% to +34%, 8-bit KV -46.9% full-attention KV. Fused decode is bit-exact on 8/8 greedy outputs; DFlash2 and MTP are "near-lossless, not bit-exact"; dials untested with DFlash2/MTP. 0 downloads | Apache-2.0 | M1 Max numbers, not M4 Max; the fused path is its own runtime and is not an oMLX patch. DFlash2 needs a separate drafter (RadixArk). Reuse limited to ideas; verify nothing here without our own A/B. Its 8-bit KV result is the same direction as #6015 |
| ddalcu/mlx-serve PR #1670 (cowboycoderhq, open, 37 files, +9438) | Zig `MFlashKvPager`: live NVMe-paged active KV, bounded GPU LRU slab, `exact_sync` (claims max |dlogprob| = 0 under no-MTP at 16K-128K on M5 Max) and an explicitly lossy `approx_async` mode that masks non-resident blocks; includes M5 NAX paged kernels with a non-NAX fallback | repo license file reads NOASSERTION, with both `LICENSE` and `LICENSE-APACHE-2.0` present: unclear | Zig plus Metal, so no code reuse in Python oMLX. The exact mode is the same idea as upstream #6241. The lossy mode must not be adopted without a quality gate. Numbers are from M5 Max 128 GB, not M4 Max |

## 6. Open gaps worth our effort

The roadmap file `roadmap.md` did not yet exist when this was written, so R01-R12 are not mapped by id.
Directions are named by topic; map them to ids when the roadmap lands.

1. **Batched MTP at long context.** Upstream is fixing the rollback (#6364) but the short-pair gap (36 ms against a
   15.5 ms plain step at 2 rows) is explicitly unexplained in #5952. Gap: measure it on M4 Max, with #6364 applied.
2. **Admission, prefill/decode interference, and SLO goodput.** No upstream PR measures goodput or P95 TTFT under
   mixed long/short tenants; #6278/#5542/#6335 are correctness fixes for specific stalls. **Real gap.**
3. **Padding cost across mixed contexts.** #6325 reports that a 30K request next to a 300K thread costs about as
   much as 300K (same effect as #5744). Nothing open fixes it. **Real gap**, and the one most specific to
   multi-tenant serving.
4. **Hot cache holds a full copy of the thread** (#6325 item 7) is raised as a design question with no patch.
   **Real gap.**
5. **QSA KV quantization.** Being solved by #6015 then #6079. Our value is a matched M4 Max measurement of quality and
   memory, not a new implementation.
6. **Cross-layer/GDN cache dedup and codec.** #5666, #6098 and #6325 item 3 cover it; wait for them.
7. **SSD offload of active KV.** #6240 and #6241 exist but are unmerged and unmeasured on M4 Max; the SSD on this
   machine is the internal disk for anything automatic.

## 7. Ranked recommendation (by topic, pending R-id mapping)

1. Rebase production onto upstream/main, then A/B: picks up #6199, #6170, #6244 for free. Already solved upstream.
2. Ragged MTP rollback: solved upstream pending #6364; do not write our own. Review and measure it on M4 Max.
3. QSA KV quantization: solved upstream pending #6015 (then #6079 residue); measure, do not reimplement. Skip
   #6079's NAX kernel: M5 only.
4. Padding cost under mixed tenants, hot-cache duplication, and SLO-aware admission: **real gaps**; spend effort here.
5. SSD sparse-KV paging, expert lookahead, M1 multi-row decode kernels: low value for this hardware and model
   (experts resident; #5276 is M1-only; #6241 unmeasured).

## 8. Test merges and what was not checked

Throwaway worktree on upstream/main 5872dbca, each PR head merged with `git merge --no-commit --no-ff`; the
worktree and the fetched PR refs were removed afterwards. This is textual only: nothing was built or tested.

| Merge | Result |
|---|---|
| #6364, #6341, #6015, #6079, #5998 each alone | clean |
| #6364 + #6341 | clean |
| #6364 + #6341 + #5998 | clean (production patch coexists with the rollback fixes) |
| #6015 + #6079 | **conflict**: `type_handlers.py` (15 hunks), `language.py` (15), `qsa_fast.py` (6), `memory_monitor.py` (2), `scheduler.py` (1), `test_scheduler_prefill_memory_guard.py` (1) |
| #6364 then #6015 (either order) | **conflict** in `qwen4_exp/language.py`, 2 hunks |
| #6364 + #6341 + #6015 (+ #5998, + #6079) | stops at #6015, same `language.py` conflict |

So: #5998 applies to upstream/main as a clean merge; #6364 and #6341 are compatible with each other; #6015 conflicts
with #6364 in one file and with #6079 widely, so a candidate stack needs a hand-resolved `language.py`. #6079 on top
of #6015 is a rebase by its author, as it says in its own description, not something to resolve here. The #6199
overlap suspected in section 3 does not show up: #6364 merges cleanly onto upstream/main, which already contains #6199.

Not checked: any build or run of the PRs, semantic correctness of a hand-resolved `language.py`, the contents of
every PR beyond its description and file list, the claims in any external README (all are authors' own numbers),
and whether the mlx-serve license is usable (the repository carries two license files).

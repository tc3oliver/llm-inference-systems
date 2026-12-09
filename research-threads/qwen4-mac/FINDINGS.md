# Qwen4-35B-A3B on a Mac (M4 Max, 64 GB): findings log

A running log, newest first, for the Mac track: this thread and the compression thread,
[`../qwen4-compression/`](../qwen4-compression/README.md). Both threads share one log so that one F-number sequence
serves the article; an entry from the compression thread says so in its title and cites `../qwen4-compression/`
paths.

Each entry is one finding with its evidence label ([`EVIDENCE.md`](../../EVIDENCE.md)), the file that supports it,
the data it rests on, and what it could feed: an **article** (meowcoder.com/study), an **OSS model** (Hugging Face
`tc3oliver`), or an **upstream** contribution (oMLX). A finding moves here only once its source file exists; a number
appears here only after it appears in `data/`. Entries are not edited to read better later: a correction is a new
entry that names the one it corrects. Where an entry and its source file disagree, the source file is correct.

Labels: **Observed** (runtime, binary or upstream page reported it), **Measured** (matched pair), **Derived**
(arithmetic), **Inferred** (consistent mechanism, not isolated), **Not established**.

Entries F1 to F29 were collected on 2026-12-09, after the fact, from results graded 2026-12-05 to 2026-12-08; each sits under the date
it was graded.

## 2026-12-09

### F32. Close-out of the Mac and compression threads: what was tried, which gate each direction missed, PR states
- Decode speed on oQh: the gap to oQ4e was diagnosed (F2) and mostly closed by the fused one-token and verify-window
  paths (F3, F4, F10; jundot/omlx#5998). The HC width pin sped up MTP-on decode (F1; #6000). What remained after
  #5998 missed the 3% rule: shared-expert fold (F5), top-k fold (F27), three fusions estimated from code (F26). The QSA
  block-budget step is real and small (F8). **Derived** from those entries.
- Serving choice: on the staged production source, oQ4e decodes faster than oQ4h-hc8 except under the 3% bar at 1K
  with MTP depth 1 (F28), and is not worse on four quality gates run with MTP off (F29); quality with MTP or thinking
  on, or beyond about 57K tokens, is not established. **Measured** (F28, F29). Deployment is outside this repository.
- Compression: only the 2-bit n-gram table won against the same-size quantization, on KL at a smaller size with a
  tool_json cost (F9), and shipped (F11); every structural technique lost, tied or produced no candidate (F31). KV
  quantization's memory saving is not resolved (F20); image calibration is parked (F23). **Derived** from those
  entries.
- No answer, closed as such: the SSD n-gram offload pressure test (F7), and the prefill settings screen (F6), whose
  oQ4e screen was never run; F6's "stays pending" is superseded by this entry.
- Pull requests, checked 2026-12-09 with `gh pr view`: #5998 open, mergeable, CI passing, head `e731d91e`; oMLX main
  (`8afab1cf`) has moved 70 commits past its base without touching its four files. #4461 and #3756 open, CI passing.
  #6000 and #5930 merged 2026-12-06 (F30). **Observed**. States are kept in [`UPSTREAM.md`](../../UPSTREAM.md).
- Not established: anything the threads did not run (F31's list). Left open: #5998's review, and the article
  ([`article-notes.md`](article-notes.md)).
- Feeds: article.

### F31. Against same-size pure quantization, only the n-gram table's own precision won; every structural technique lost, tied or produced no candidate (compression thread)
- The same-size control throughout is the lower-bit pure quantization oQ3.5h-hc8 (31.82 GB, mean KL 0.0630).
  Graded against it or an equivalent same-size rule: PLE2 wins on KL at a smaller size (F9); REAP pruning loses with
  64 experts removed and is mixed with 48 (F12); expert merging fails its similarity gate (F13); low-rank factors are
  larger than 3-bit quantization at equal error (F14); layer skip costs 3.9x the control's KL (F15); top-k reduction
  buys less speed than the control at more KL (F17); DWQ (F16, F24), error compensation (F21) and a 224-expert prune
  (F25) produce no candidate. **Derived** from those entries.
- The allocator's front says the same from the other side: inside the oQh family, the only front points without a
  structural change are the built pure-quantization and PLE2 points, and every other front point's speed comes from a
  change the tools task penalises (F22). **Derived**.
- Not established: that the structural techniques cannot win with recovery training, other expert counts or a
  calibrated 4-bit GDN build; none was run.
- Feeds: article (the compression arc's conclusion).

### F30. Upstream state on 2026-12-09: #5998 open; #6000 and #5930 merged on 2026-12-06 (corrects the thread README)
- jundot/omlx#5998 (F3, F4, F10): open, head `e731d91e`, not draft. **Observed** (GitHub API).
- jundot/omlx#6000 (HC projections pinned to a fused-kernel width, F1) merged 2026-12-06, and jundot/omlx#5930
  (`trust_remote_code` for the oQe refine tokenizer load) merged 2026-12-06. **Observed**. The thread README said
  "all open at the time of writing (2026-12-05)"; that line is updated in the same commit as this entry.
  `release/notes-oq4h-hc8.md` still calls #5930 open and is left to the stale-claims sweep.
- jundot/omlx#4461 and #3756 (the program's SpecPrefill fixes, not Qwen4-specific): both open. **Observed**.
- jundot/omlx#6015 (someone else's affine KV quantization for QSA layers, the patch F20 tested): open. This program
  has posted nothing on it. **Observed**.
- Feeds: article (upstream record), upstream.

## 2026-12-08

### F29. On one build, oQ4e is not worse than oQ4h-hc8 on tools, GSM8K, vision and tools_long; mean KL 0.0308 against 0.0282
- Same session, oMLX `9722db09` (the staged production source: upstream `546aa681` plus #5998), MTP off, arm order
  alternating per task. tools n=200: 0.955 oQ4e against 0.950 oQ4h-hc8; GSM8K n=200: 0.970 both; vision n=60: 0.750
  against 0.733; tools_long 100 turns: 0.970 both. All four predeclared non-inferiority gates pass. **Measured**
  (`oqh-vs-oqe-quality.md`; `data/raw/staged-build-quality-pair/`).
- KL, not gated: mean 0.03075 oQ4e against 0.02820 oQ4h-hc8; top-1 agreement 0.8785 against 0.8749. The two point in
  opposite directions and the tool has no interval. **Measured**.
- Not established: equality (the gates show "not measurably worse"), quality with MTP or thinking on, or beyond the
  roughly 57K tokens the tools_long prompts reach.
- Feeds: OSS model (which 4-bit checkpoint to recommend), article.

### F28. On the staged build, oQ4e decodes faster than oQ4h-hc8: 4.3% and 3.9% with MTP off, 6.9% at 8K with MTP depth 1, under the 3% bar at 1K
- oMLX `9722db09`, one session, arm order rotated. MTP off, three rounds: ratio 1.043 at 1K and 1.039 at 8K, oQ4e
  ahead in every paired round. **Measured** (`oqh-vs-oqe-staged-build.md`; `data/raw/staged-build-pair/`).
- MTP depth 1, six-round rerun after the first run's two outliers: 1K ratio 1.029 (oQ4e ahead in all six rounds by
  2.4% to 3.3%; "no difference at 3%" by the rule); 8K ratio 1.069 (ahead by 6.2% to 7.6%). **Measured**
  (`data/raw/staged-build-pair-mtp1-six-rounds/`). The first run's outliers did not recur; their cause is
  **Not established**.
- Draft acceptance at 8K is higher for oQ4e (0.898 against 0.841); that it carries part of the 8K lead is **Inferred**.
  At 1K oQ4e leads with the lower acceptance. TTFT is equal within 1% in every cell. **Measured**.
- Not established: the cause of the gap, anything beyond 8K or on another build.
- Feeds: OSS model, article (what is left of the oQh decode gap after #5998).

### F27. The oQh top-k fold gains 1.5% and 1.1%, under the 3% bar; the activation fold failed bit-identity
- Candidate 1 (top-k fold) on oQ4h-hc8, MTP off, median of three: 112.34 → 114.03 tok/s at 1K (+1.51%), 101.38 →
  102.53 at 8K (+1.13%); the oQ4e control moved at most 0.2%. **Measured** (`oqh-topk-fold.md`;
  `data/raw/oqh-topk-fold/`).
- The gain is outside the base spread at 8K only (at 1K the 1.51% is inside the base's 2.1% spread), and it fails the bar. Candidate 2 (activation fold) failed its
  bit-identity tests and was dropped; those test counts are **Observed** from fork runs not stored here.
- Deviation: the measured fold build is not the predeclared one; the source file lists the deviations.
- Feeds: article (a fold that is correct and real but too small); nothing upstream.

### F26. Fusing the gathered QSA projections, the PLE epilogue or the QSA dense leftovers: no-go on all three, estimated from code
- Each item's launch saving, at a per-launch cost chosen to favour it, stays well under 3% of an MTP-off token and of
  an MTP depth 1 cycle. **Derived** from launch counts read in code (**Observed** in code) and a per-launch cost that
  is **Inferred**; nothing was built or run (`fusion-estimate-qsa-ple.md`).
- The estimate's percentages are not in `data/` (they combine step times measured elsewhere with an assumed launch
  cost), so this log quotes none of them.
- Feeds: article (why the remaining unfused ops in `decode-path-map.md` were not pursued).

## 2026-12-07

### F25. A 224-expert prune is not killed on tools but loses to the same-size PLE3 build on KL (compression thread)
- reap12m (224 experts, 32.92 GB): mean KL 0.03834 against 0.03251 for PLE3 (32.62 GB), worse in every category but
  tool_json; tools n=200 0.950 for both reap12m and the unpruned base. **Measured**
  (`../qwen4-compression/expert-pruning-revisit.md`; `../qwen4-compression/data/quality/kl-oq4h-hc8-reap12m.jsonl`,
  `../qwen4-compression/data/evals/tools-oQ4h-hc8-*reap12*.jsonl`).
- Pruning cannot buy decode speed here: a token still reads 8 experts whatever their count. **Derived**. That 208
  experts switch the fused router off and so explain part of the earlier P19 slowdown is **Inferred** (source read).
- A pruned build's MTP accept rate of 1.000 is not skipped verification and not repetition; its cause is
  **Not established**.
- Feeds: article.

### F24. DWQ diagnosed and closed at this budget: block-wise training helps the text it trains on, and no run is a candidate (compression thread)
- Block-wise DWQ on synthetic-heavy text: full-set held-out KL falls 9.3%, in the synthetic categories only; wikitext
  rises 1.0%. On wikitext only: wikitext −3.02% (on the 3% kill line), mean −2.2% to 0.02973, tool_json +6.7%.
  **Measured**, one run each (`../qwen4-compression/dwq-diagnosis.md`;
  `../qwen4-compression/data/raw/dwq/blocks-full.jsonl`, `blocks-wiki-only.jsonl`).
- No run meets the candidate gate (full-set KL at or below oQ4h-hc8's 0.0282). That the tuning helps only its training
  text at 400 sequences is **Inferred** from two uncontrolled runs.
- The fused HC kernel carried the first run's forward mismatch; a straight-through wrapper reproduces the served
  forward. **Observed** (same file).
- Feeds: article (DWQ on this hybrid MoE needs a larger real-text set).

### F23. Image calibration moves oQ's layer ranking (rank correlation 0.86 to 0.87) but not the oQ4e plan; parked (compression thread)
- Text-only against image+text sensitivity: rank correlation 0.857 to 0.868 over nine pairs, below the 0.9 line, so
  the rule says proceed. **Measured** (`../qwen4-compression/image-calibration.md`;
  `../qwen4-compression/data/raw/image-calibration/`).
- The oQ4e plan at level 4 is identical for the production map, an inverted map and a flat map (0 tensors differ):
  the width ladder saturates before the map matters. **Observed** (`plan-control.json`, CPU). The oQh plan does move:
  6 of 120 expert widths change by one bit at the same size (`grade-level4.json`). **Observed**.
- Parked: the vision eval here (n=60) cannot resolve a 6-tensor swap. The text arm's three seeds drew one sample (a
  seed-handling defect), so the noise floor in the data is void.
- Feeds: upstream (oQ's documented "extra bits until the budget is used" is misleading for MoE at level 4; nothing
  filed), article.

### F22. Allocator v2: the speed cost model fails its kill rule on the one oQe build; GDN at 4 bits costs about 5 tools points, reproduced (compression thread)
- Leave-one-session-out backtest, 33 ratios: 31 within 7%, but two predictions for oQ4e miss by +39% and +43%, so the
  predeclared criterion kills the model; the oQe term cannot be identified out of sample. On the 31 oQh predictions
  the largest error is 5.1%. **Derived** (`../qwen4-compression/allocator-v2.md`;
  `../qwen4-compression/data/raw/allocator-v2/backtest.json`).
- Candidate C1 (PLE3 + GDN 4-bit): KL 0.0473 passes; tools 0.890 against 0.950, upper bound 0.926, killed.
  **Measured** (`../qwen4-compression/data/raw/allocator-v2/c1-gate-a/`). Mean KL did not predict the tools loss.
- Stage 1 and 2 on oQ4h-hc8, tools n=200 per seed: `gdn8rtn` and `gdn5` clean; `gdn4` loses 5.0 points on both seeds,
  pooled n=400 sign test p=0.0135, reproduced; `head4` not reproduced (pooled p=0.031 against a 0.025 line).
  **Measured** (`../qwen4-compression/data/raw/allocator-v2/stage1/`, `stage2/`). Round-to-nearest against width at
  4 bits is **Not established**.
- Feeds: article (KL is enough inside the width-only family, not outside it), OSS model.

### F21. Training-free low-rank error compensation of oQ4e: killed (compression thread)
- At 1% of bytes, a low-rank correction captures 3.0% of the activation-weighted error energy; the same bytes spent on
  +1 bit capture 12.3%. A zero-byte refit removes 0.76%. Both are under their bars. **Derived** from per-tensor rows
  (`../qwen4-compression/error-compensation.md`; `../qwen4-compression/data/raw/error-compensation/summary.json`).
- The 4-bit experts hold 99.5% of the sampled error energy, and their error spectrum is flat. **Derived** /
  **Observed**.
- Feeds: article.

### F20. Affine KV quantization engages on the QSA layers: no measurable TTFT cost to 131K, decode equal at 65K; memory saving not resolved (compression thread)
- With upstream PR #6015 applied, 9 of 40 cache layers convert to 4 bits (**Observed**, log). At 33K: TTFT equal,
  decode within 0.2%, tools_long 97 of 100 in both arms (quality pair not matched in time). At 65K and 131K: TTFT
  0.3% to 0.4% lower, decode equal at 65K, needle 8 of 8 per arm; decode at 131K is not resolved (one affine4 cell is an
  unexplained outlier). **Measured** (`../qwen4-compression/kv-quant-engaged.md`;
  `../qwen4-compression/data/raw/kv-quant-engaged/`).
- Greedy output departs from the unquantized arm within the first 15 tokens at every length tested. **Observed**. The
  served-request memory difference is inside the within-arm spread: **Not established**.
- Feeds: upstream (data for #6015, held as a draft), article.

## 2026-12-06

### F19. KV and recurrent-state quantization did nothing on the stock build: all five arms inert (compression thread)
- No arm changed memory, because oMLX could not quantize the QSA cache on that build. **Observed**
  (`../qwen4-compression/kv-state-quant.md`; `../qwen4-compression/data/raw/kv-state-quant/`). Superseded by F20.
- Feeds: article (a setting that silently does nothing).

### F18. Uniform GDN input widths restore the fused path and speed up MTP-on decode, but the PLE2 release candidate fails its gates on tools (compression thread)
- On oQ3.5h-hc8, `u5` decodes 9.6% and 7.4% faster with MTP depth 1 at 1K and 8K. **Measured**
  (`../qwen4-compression/gdn-uniform.md`; `../qwen4-compression/data/raw/gdn-uniform/`).
- `ple2-u5` release gates: KL 0.06617 against 0.07121 passes, but MTP depth 1 at 8K is 0.989x, the accept rate in that
  cell 0.814 against 0.942, and tools 0.86 against 0.92 (Wilson upper 0.901). **Measured**
  (`../qwen4-compression/data/raw/gdn-uniform-ple2/`, `../qwen4-compression/data/evals/u5gate-*`). The paired split
  (24 against 12, p≈0.065) is descriptive only. Nothing published.
- Lower GDN widths on oQ4h-hc8 (`../qwen4-compression/gdn-bits.md`) fail the KL line for all three graded arms.
  **Measured**.
- Feeds: upstream (quantizer change held), OSS model (not released).

### F17. Routing fewer experts buys less speed than a lower-bit checkpoint, at more KL (compression thread)
- Dropping 3 of 8 experts gains 1.6% to 1.8% on oQ4h-hc8 and 3.7% to 3.9% on oQ4e (against its fused-off base) with
  MTP off, at 5.1x the KL; oQ3.5h-hc8 is 12% faster than oQ4h-hc8 at 2.2x its KL. Any k<8 on oQ4e loses the fused
  decode path. **Measured** (`../qwen4-compression/topk-reduction.md`;
  `../qwen4-compression/data/raw/topk-reduction/`).
- Four MTP-on "passes" are an artefact of a rule that compared to the control only. **Derived**.
- Feeds: article.

### F16. The first DWQ run made oQ4e worse: the step-100 student is at 2.09x the control's KL (compression thread)
- Held-out mean KL 0.06437 against 0.03075, worse in every category; Gate 1 fails and the run was stopped.
  **Measured** (`../qwen4-compression/dwq.md`; `../qwen4-compression/data/raw/dwq/kl-heldout-step100.jsonl`).
- The diagnosis is F24.
- Feeds: article.

### F15. Layer skip is stopped by its KL rule: skipping 6 layers gives 0.246 against the control's 0.0630 (compression thread)
- S6 / S8 / S10 mean KL 0.246 / 0.307 / 0.414, against the control's 0.0630 (S6 is 3.9x) and oQ4h-hc8's 0.0282
  (S6 is 8.7x); no speed run. Single-layer deltas predict
  the set costs to within about 6%. **Measured** / **Derived** (`../qwen4-compression/layer-skip.md`;
  `../qwen4-compression/data/raw/layer-sensitivity/`).
- Feeds: article.

### F14. Low-rank factors never beat 3-bit quantization at equal weight-space error (compression thread)
- No GDN, attention, PLE or lm_head family has a spectrum steep enough, beyond a megabyte-scale sliver. **Observed**
  spectra, **Derived** bytes (`../qwen4-compression/low-rank.md`;
  `../qwen4-compression/data/raw/low-rank/svd-bf16.jsonl`).
- Feeds: article.

### F13. Expert merging fails its similarity gate in every layer; no merged arm was built (compression thread)
- Median best-partner output distance 1.365 to 1.409 in every layer (1.414 is uncorrelated at equal norm); the
  closest pair anywhere is 1.064 against a 0.5 gate. **Observed** (`../qwen4-compression/expert-merging.md`;
  `../qwen4-compression/data/raw/expert-merging/function-oq4e-natural.jsonl`).
- Not established: a routing-weighted distance, or trained merges.
- Feeds: article.

### F12. REAP pruning: 64 experts removed loses to the same-size control, 48 is mixed; the PLE2 route is ahead at this size (compression thread)
- P25 (30.65 GB) mean KL 0.0628 against the control's 0.0630, with worse top-1 and tails; P19 (31.78 GB) 0.0502, but a
  higher tool_json p99. PLE2 (30.06 GB, 0.0422) is smaller and lower than both. **Measured**
  (`../qwen4-compression/reap-pruning.md`; `../qwen4-compression/data/quality/kl-oq4h-hc8-reap{25,19}.jsonl`).
- P19+PLE2 is not a release candidate: decode 0.88 to 0.91 of its control, and the MTP head does not load.
  **Measured** / **Observed** (`../qwen4-compression/combo-reap-ple.md`).
- Feeds: article.

### F11. The two 2-bit-table (PLE2) checkpoints are published
- `tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp` and `tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp`, after their release
  gates passed (gate data in `../qwen4-compression/data/evals/` and `../qwen4-compression/data/raw/memcap/`). After
  upload, every file on the Hub matched the local file by hash or size. **Observed**
  (`../qwen4-compression/ple-precision.md`, "Release"; that comparison is not stored in `data/`, so no count is quoted).
- Every tensor other than the n-gram table is byte-identical to the published checkpoint it was made from (2,995 and
  2,875 tensors, none different). **Observed** (`../qwen4-compression/data/quality/byte-identity-ple2.json`).
- Their cards state the tool_json tail: mean KL 0.0273 against 0.0120 for oQ4h-hc8. **Measured** (F9's data).
- Feeds: OSS model.

### F10. #5998 rebased onto oMLX main `8603909e` and re-measured: the gains hold
- oQ4h-hc8, rebased head `e731d91e` against main: MTP off +10.5% / +9.1% / +8.9% at 1K / 8K / 32K; MTP depth 1 +9.0%
  to +9.7% on code and prose. oQ4e moves −0.5% to +0.2%. **Measured** (`oqh-fusion-fix.md`, Changes;
  `data/raw/oqh-fusion-fix-rebase/`).
- Feeds: upstream (#5998), article.

## 2026-12-05

### F9. With the 2-bit n-gram table, oQ4h-hc8 beats the lower-bit pure quantization on KL at a smaller size (compression thread)
- PLE2 30.06 GB, mean KL 0.0422, top-1 0.8624; oQ3.5h-hc8 31.82 GB, 0.0630, 0.8268. **Measured**
  (`../qwen4-compression/ple-precision.md`; `../qwen4-compression/data/quality/kl-oq4h-hc8-ple2.jsonl`).
- The cost lands on tool_json (0.0120 → 0.0273) and wikitext; p99 rises from 0.37 to 0.58. **Measured**.
- Feeds: OSS model (F11), article.

### F8. The context sweep shows a decode step at the QSA block budget: 3.4% (oQ4e) and 3.2% (oQ4h-hc8), about a fifth of the 1K-to-32K drop
- The step between 1.5K and 2.5K exceeds the next 1.5K's drop for both models; it is 20% and 21% of the 1K-to-32K
  drop. **Measured** / **Derived** (`qsa-long-decode.md`; `data/raw/context-sweep/`). The oQ4e margin is thin.
- Not established: that the four separate projections cause it; F26 estimates grouping them as no-go.
- Feeds: article.

### F7. The SSD n-gram offload pressure test answers nothing: its page-in validity check failed in every cell
- Page-ins per pressure request 0.01 to 0.16 GB against the 1 GB the rule required; no ratio is graded. **Observed**
  (`ple-memory-pressure.md`; `data/raw/ple-pressure/`). Swap moved instead; where the table's pages are accounted
  under pressure is **Not established**.
- Feeds: article (an instrument that did not see the thing it was built for).

### F6. The prefill settings screen has no valid run: oMLX refuses expert offload on oQh checkpoints
- HTTP 400 on the first offload cell for oQ4h-hc8. **Observed** (`prefill-screen.md`). The screen moved to oQ4e, and
  that run has no rows in `data/`; it stays pending.
- Feeds: nothing yet.

### F5. Folding the shared expert into the oQh launches does not close what #5998 leaves: 0.6% and 0.0% with MTP off
- oQ4h-hc8 at 1K and 8K, MTP off; the fold closes 12% of the remaining 0.43 ms per step at 1K and none at 8K. The
  MTP-on cells have no answer (the oQ4e control failed in one). **Measured** (`oqh-residual-gap.md`;
  `data/raw/oqh-shared-fold/`).
- The chained-graph timing of one oQh block (E2) failed its validity check. **Observed** (`data/raw/oqh-block-chain/`).
- Feeds: article.

### F4. A fused verify window for oQh adds 7.9% to 8.5% with MTP depth 1
- oQ4h-hc8, stock against patched: code 1K +8.5%, code 8K +7.9%, prose 1K +8.0%, prose 8K +8.4%; oQ4e within 0.6%.
  It closes 53% to 83% of the MTP-on gap. **Measured** / **Derived** (`oqh-fusion-fix.md`, follow-up 2;
  `data/raw/oqh-fusion-fix-window/`). The one-token path alone gave nothing with MTP on
  (`data/raw/oqh-fusion-fix-mtp1/`).
- Feeds: upstream (#5998), article.

### F3. A fused one-token routed path for oQh: 9% to 10% faster with MTP off, 65% of the gap to oQ4e closed
- oQ4h-hc8 +10.3% / +9.0% / +9.1% at 1K / 8K / 32K; oQ4e within 0.6%. **Measured** (`oqh-fusion-fix.md`;
  `data/raw/oqh-fusion-fix/`). It closes 65% of the gap at every length. **Derived**.
- Feeds: upstream (#5998), article.

### F2. The oQh decode gap is mostly the skipped routed-decode fusion
- Disabling the fusion on oQ4e recovers 83% of the oQ4e-to-oQ4h gap at 1K and 8K and 93% at 32K. **Derived** from
  a matched pair (`decode-fusion-control.md`; `data/raw/fusion-control/`).
- Feeds: article (the diagnosis that led to #5998).

### F1. Holding the HC projections at a fused-kernel width speeds up MTP-on decode
- With MTP on, oQ3.5e-hc8 decodes 12.5% faster at 1K and 8.1% at 8K. **Measured** (`hc-floor-mtp.md`;
  `data/raw/hc-floor-mtp1/`; the MTP-off pair in `data/raw/hc-floor-pair/` is another session, context only). Upstreamed as #6000, merged (F30).
- Feeds: upstream, OSS model (the `-hc8` builds).

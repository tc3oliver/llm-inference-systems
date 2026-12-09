# Qwen4-35B-A3B uncensored builds: survey of sources, competitors and the 2026-12-07 MTP update

Desk survey, 2026-12-10. Nothing here was run on a model: every statement is read from the Hugging Face API, from
safetensors headers and byte ranges fetched over HTTP (no checkpoint was downloaded), or from the GitHub pulls API.
Evidence labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Verdicts

| repository | pinned revision | MTP version | basis |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` (official) | `c93e56b88723` (weights last changed in `e45bb9529f2e`, 2026-12-07) | **post-2026-12-07** | Measured (bytes differ from the earlier revision in all 31 MTP tensors) |
| `OpenUncensored/Qwen4-35B-A3B-Uncensored` (source) | `0b86787a3396` | **pre-update** | Measured (sampled bytes equal the earlier official revision, differ from the new one in all 31 tensors) |
| `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` | `2c74665d3081` | **pre-update** | Inferred (built 2026-12-04 from the source above; cannot predate-check bytes after 4/8-bit quantization) |
| `zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp` | `9db9ee077e47` | **pre-update** | Inferred (same reason, built 2026-12-04) |

Runtime: only oMLX serves these checkpoints (verdict at the end). Grafting the post-update MTP onto the uncensored
checkpoint is tensor-compatible by name, shape and dtype (next section); whether it helps acceptance is **Not established**.

## Official `Qwen/Qwen4-35B-A3B`

| commit | date (UTC) | change |
|---|---|---|
| `849378c8db0d` | 2026-12-04 | last revision before the update |
| `e45bb9529f2e` | 2026-12-07 | "Update MTP weights (1207)": rewrites `model-00031`, `-00032`, `-00033` of 33 shards, and the README |
| `c93e56b88723` | 2026-12-08 | README only (adds the update note below); weights identical to `e45bb9529f2e` |

Observed: the card now says the MTP module "has been updated to improve generation speed; the main model weights remain
unchanged, so output quality should be unaffected". That sentence is the only description of the change; no recipe or
changelog exists. `config.json`, `model.safetensors.index.json` and every other shard have the same blob ids in all three
revisions.

Tensor diff, old (`849378c8db0d`) against new (`c93e56b88723`), from the safetensors headers of shards 31 to 33 and
three 4 KB byte ranges per tensor (start, middle, end):

- Measured: the same 31 `mtp.*` tensors, same names, same shapes, same dtype (all BF16) in both revisions.
- Measured: all 31 differ in the sampled bytes, so the whole head was replaced, not a subset. Sampling cannot prove two
  tensors fully equal, but one differing range proves a difference, and every tensor had one.
- Not established: whether the 1,207 other tensors in those three shards (`lm_head`, the final layers) changed. The card
  says the main weights did not; the shards were rewritten because the MTP tensors live in them. Layer tensors were not
  compared.
- Not established: what changed (distillation, re-training, a different head recipe). Same shapes say the architecture is
  unchanged; they say nothing else.

License: Apache 2.0 (the repository ships a `LICENSE`).

## Source `OpenUncensored/Qwen4-35B-A3B-Uncensored`

- Created 2026-12-04 03:04 UTC; current revision `0b86787a3396` (card edits only after `98e9ab722eca`, which replaced a
  pickle `edit.pt` with `edit.safetensors`). Every commit predates 2026-12-07.
- License Apache 2.0, `LICENSE` file present, base model `Qwen/Qwen4-35B-A3B`, relation "finetune". No gate.
- Method (Observed, from the card): directional ablation, not fine-tuning. Rank-2 refusal basis per layer, applied as
  `W' = W - 1.5 B Bt W` to the residual-writing projections of layers 8 to 33 (DeltaNet `out_proj` or attention
  `o_proj`, shared-expert `down_proj`, fused routed-expert `down_proj`): 78 tensors. Everything else, MTP head included,
  is stated to be byte-identical to the official files as of 2026-12-04. `edit.safetensors` (1.3 MB) holds the bases.
- Card's own numbers (third-party, self-reported, vLLM): refusals 2/100 thinking off and 1/100 thinking on, against
  97/100 and 99/100 for stock; MMLU 300 questions 71.3% against 70.0%. Its caveats say that quantizing the edited
  routed experts to 4 bits may weaken the edit, and that MTP acceptance on the edited weights was not measured.
- Layout: identical file list and index to the official repository plus `edit.safetensors`; 33 BF16 shards. Shards 15 to
  28 and 31 to 33 differ from the official ones (the edited layers); shards 1 to 14 and 29 to 30 are byte-identical.

MTP: Measured, 31 tensors in shards 31 to 33 of 33 (8, 9 and 14 tensors). Against the official history, the sampled bytes
of all 31 equal revision `849378c8db0d` and differ from `c93e56b88723`. This agrees with the card's "byte-identical" and
with the creation date.

### MTP tensor inventory (identical in official, source; BF16)

Index names, shapes from the headers. 256 experts, hidden 2048, four residual streams of width 2048 (`8192` flattened).

| tensor (prefix `mtp.`) | shape |
|---|---|
| `fc_embedding.weight`, `fc_hidden.weight` | 2048 x 2048 |
| `pre_fc_norm_embedding.weight` | 2048 |
| `pre_fc_norm_hidden.weight`, `hyper_connection_mixer.hc_norm.weight` | 8192 |
| `hyper_connection_mixer.input_mix_weight_up.weight` / `..._down.weight` | 8192 x 256 / 256 x 8192 |
| `layers.0.{attn,mlp}_hyper_connection.hc_norm.weight` | 8192 |
| `layers.0.{attn,mlp}_hyper_connection.input_mix_weight_up.weight` / `..._down.weight` | 8192 x 256 / 256 x 8192 |
| `layers.0.{attn,mlp}_hyper_connection.block_inject_weight.weight` | 4 x 8192 |
| `layers.0.self_attn.{q,k,v,o}_proj.weight` | 8192 x 2048, 512 x 2048, 512 x 2048, 2048 x 4096 |
| `layers.0.self_attn.{q,k}_norm.weight` | 256 |
| `layers.0.self_attn.indexer.index_qk_proj.weight` | 640 x 2048 |
| `layers.0.self_attn.indexer.{q,k}_layernorm.weight` | 128 |
| `layers.0.mlp.gate.weight` | 256 x 2048 |
| `layers.0.mlp.experts.gate_up_proj`, `.down_proj` (fused, unquantized) | 256 x 1024 x 2048, 256 x 2048 x 512 |
| `layers.0.mlp.shared_expert.{gate,up}_proj.weight` / `down_proj.weight` | 512 x 2048 / 2048 x 512 |
| `layers.0.mlp.shared_expert_gate.weight` | 1 x 2048 |

## Quantized competitors

Both were built with oMLX v0.8.5 from the source above, 2026-12-04, three days before the MTP update. Both ship the full
vision tower and the 20.5 B-weight n-gram (PLE) table, and keep the MTP head.

| | `dsif2012/...-oQ4e-mtp` | `zviratko/...-oQ4h-mtp` |
|---|---|---|
| revision | `2c74665d3081` | `9db9ee077e47` |
| created / last commit | 2026-12-04 / 2026-12-06 (card edits after the weights at `a5bd4099cba9`) | 2026-12-04 / 2026-12-04 |
| license | Apache 2.0, `LICENSE` present | none stated, no `LICENSE` file |
| size, shards | about 35 GB, 7 | about 35 GB, 8 |
| recipe | oQ level 4 enhanced (imatrix, 1024 x 512 tokens, refinement), affine 4-bit group 64 base | oQ level 4 with Hadamard-rotated experts ("oqh" block in the report), affine 4-bit group 64 base; imatrix cache named for 128 samples |
| **hyper-connection precision** | 242 overrides at 8-bit group 64 | 242 overrides at 8-bit group 64 |
| MTP head | 76 tensors; attention, fc, shared expert, router gate at 8-bit (group 64, shared expert 128); routed experts have no override and so take the 4-bit base | same 76 tensors, same overrides |
| other overrides | 243 at 8-bit g64, 120 at 8-bit g128, 1 at 6-bit, 128 PLE shards at 4-bit g32 | identical counts |
| MTP source | the source's head, pre-update (Inferred) | the source's head, pre-update (Inferred) |
| published numbers | self-reported only: decode 139 to 175 tok/s MTP off to on, 9/9 internal task check, 0 refusals (M5 Max, oMLX v0.8.5, native kernels, short contexts) | none; card is a bit-distribution table |

Observed: the quantized MTP head stores routed experts as `switch_mlp.{gate,up,down}_proj` (gate and up split, not the
fused `gate_up_proj` of the BF16 source), with `scales` and `biases` alongside; no `mtp.*experts*` tensor survives. A
graft therefore goes into the BF16 source before quantization, not into these checkpoints.

Observed: both cards disclose neither a KL against BF16 nor a refusal rate after quantization. dsif2012's README states that
its source files were checked against the published SHA-256 and that `edit.*` was dropped. Not established: that either
build keeps the refusal behaviour of the source at 4 bits; the source card itself warns it may not.

The oQh-named build is the pre-v2 Hadamard format. oMLX merged a different oQh "v2" trellis-coded writer on 2026-12-09
(#6211); a checkpoint written by the v0.8.5 recipe is not that format (Observed from the PR titles; the file layouts were
not compared).

## Grafting the official post-update MTP onto the uncensored checkpoint

Compatibility, all Measured from headers except where marked:

1. Names: the 31 `mtp.*` names are the same set in `849378c8db0d`, `c93e56b88723` and the source; the index files are
   byte-identical across all three (same blob id).
2. Shapes and dtypes: identical per tensor, all BF16, no scale or bias tensors in the BF16 head.
3. Location: the head lives in shards 31 to 33, which also hold `lm_head` and the last layers. The uncensored source's
   shards 31 to 33 differ from the official ones (edited tensors or the older MTP, not separated here). A graft takes only the 31 `mtp.*` tensors from the official shards, never a whole shard, or
   it would overwrite the edited tensors that share it.
4. Config: `config.json` is identical (same blob id) in official and source, and the update did not change it, so no
   config key needs to move.
5. Behavioural caveat (Inferred): the head was trained against the official model's hidden states. The ablation edit
   shifts the residual stream after layer 8, so draft acceptance on the edited trunk can fall, with the old head or the new
   one. The source card says it did not measure this. The graft is a question to measure, not a known improvement.
6. Quantization: a graft done in BF16 before oMLX quantization needs `preserve_mtp` as the existing builds used; the
   MTP overrides listed above are what oMLX v0.8.5 produced.

## Runtime support

oMLX (`jundot/omlx`), pulls API enumerated for updates since 2026-12-01 (439 pull requests touched):

- Main at the time of writing: `15574582`. Latest tag `v0.8.6rc1` (2026-12-07). The serving build in use is upstream
  `546aa6816acd` (2026-12-06) plus the open PR #5998 (`e731d91e`), which is 64 commits behind main.
- Merged since that sha and relevant: #6211 oQh v2 trellis format (12-09), #6266 one-row trellis decode (12-09), #6177
  `mtp_num_experts` in the Qwen3.5-MoE runners (12-08), #6170 and #6210 MTP priming and draft fixes, #6244 compact MTP
  prefix snapshots, #6199 batched GDN verify, #6207 Qwen4 final-mixer and `lm_head` calibration stats for oQ, #6226
  `indexed_attention` layer type, #6105 and #5567 PLE table precision. #5998 (fused oQh experts) is still open.
- Open and relevant: #5998, #6162 and #6161 (M5-only prefill and verify kernels, so inert on this machine), #6187 and
  #6169 (MTP buffer pool and priming growth), #5985 (Qwen4 tokenizer without trust-remote-code).
- Nothing in the PR list concerns the 2026-12-07 weights. The Qwen4 MTP loader at `546aa6816acd` keys the head by the
  `mtp.` prefix and tensor name (only a grep of the vendored loader was read, not a full trace); no checkpoint hash or
  version check was found there.

Verdict (e): the serving build will load the post-update head, because it is the same names, shapes and dtypes the loader
already accepts. This is Inferred from source and headers; no model was loaded. Whether MTP drafting then accepts more is
**Not established** and is the measurement this thread owes.

`ml-explore/mlx-lm`: main is `3c5fda5c25b7`, last updated 2026-12-01; no Qwen4 MoE support is merged (pull requests #2140
and #2141 open). MTP is not served there. `Blaizzy/mlx-vlm`: main `4a59281a` (2026-12-08) merged Qwen4 support (#2897,
#2901); loading the native MTP head is in open pull requests (#2899, #2911), so MTP drafting is not available from stock
mlx-vlm. Verdict: oMLX is the only runtime here that serves these checkpoints with MTP.

## Method and limits

- Sources: Hugging Face model API (`/api/models/<id>`, `/commits/main`, `/tree/<rev>?recursive=1`, `resolve/<rev>/<file>`
  with HTTP range requests), `gh api repos/.../pulls`, `.../compare`, and the oMLX source at `546aa6816acd`.
- Byte comparison is three 4 KB ranges per MTP tensor and three revisions; differences are conclusive, equalities are
  sampled. Official shards 31 to 33 were compared at tensor level only for `mtp.*`.
- All third-party numbers above are the authors' own and unreplicated. Nothing was downloaded, loaded or timed.

## oQh v2 (trellis) against the v1 format of the existing builds

Added 2026-12-10. Sources: the bodies and diffs of oMLX pull requests #6211 and #6266 (both merged 2026-12-09), the
oMLX source at `546aa6816acd` and at main `15574582`, and one small run (last subsection).

### What v2 changes (Observed, from the diff and the PR body)

- Format: v1 stores Hadamard-rotated affine codes (`weight`, `rscale`, `oqh_signs`, optional `oqh_scales` and
  `oqh_biases`). v2 stores trellis-coded linears (QTIP-style; tensors `tq_words`, `tq_rscale`, `tq_isign`, `tq_osign`),
  code types t2 to t6 at the planner's byte budget, block-LDLQ rounding with a Metal tile search. The oQ planner still
  chooses the bits per tensor; the file stays the planned size. `config["omlx_oqh"].version` becomes 2.
- The v1 writer is removed from main. A v1 build needs the pre-#6211 tree (`546aa6816acd` has it).
- Applies to decoder linears only: attention, DeltaNet and routed and shared experts. Not to embeddings, the head,
  routers, norms or MTP heads (the target matcher skips any path containing `mtp`); the PR states that the Qwen4
  hyper-connection projections stay affine 8-bit. MTP routed experts stay affine at 4 bits or more, as in the v0.8.5 builds.
- Entry points: the oQ admin build (Precision "oQh", `oq.py`, `omlx/oqh/quantize.py`, `writer.py`), plus a
  `--resume` of interrupted builds. No standalone CLI was found; the lowest-level API is `quantize.Job` and `Engine`.
- Not supported by v2, per the docs: mlx-lm, mlx-vlm, Splash, A8 and ANE prefill, cluster tensor parallel, and MoE expert
  offload (this is not the Qwen4 n-gram PLE offload; that is a separate path, not examined here).

### Claims and their evidence

- All numbers are the author's, on M3 Ultra, M5 Ultra, M5 Max and M2 Max; none on an M4 Max. Not replicated here.
- Quality (KL against BF16, same file size, v1 against v2): Qwen3.5-9B oQ2.5h 0.118 to 0.061; Qwen3.5-0.8B 0.322 to 0.215.
  For Qwen4-35B-A3B the PR gives v2 oQ3h only: FLORES KL 0.092 against oQ3e 0.162 and oQ4e 0.073 (oQ3h is 28.9 GiB, oQ4e
  32.8 GiB). **No Qwen4 oQ4h v2 number and no v1 to v2 comparison on Qwen4 is given.** The gain at 4 bits, where v1 already
  used group scales, is therefore Not established.
- Speed (oQ3h, MTP off): decode 92% to 96% of oQ3e, and 90% to 102% of oQ4e depending on the Mac; 8K prefill 93% to 103%
  of oQ4e. The same row says a busy system process made one M5 Max figure CPU-bound. With MTP on the share is unchanged
  (two Macs). #6266 gives micro-benchmarks only: Qwen4 t4 MoE block 3% to 13% faster, end to end +0.7% (within spread).
- Our own v1 oQ4h-hc8 already decodes 12% to 14% slower than oQ4e on the M4 Max (see `qwen4-mac/release/DECISION-oq4h.md`),
  so "a few percent slower" in the v2 PR is a different baseline from ours, not a contradiction.

### Can the serving runtime load v2?

No. Measured from source: at `546aa6816acd`, `omlx/oqh/loading.py` compares the checkpoint's `omlx_oqh.version` to the
loader's `FORMAT_VERSION` (1) and raises "this oMLX reads version 1" otherwise; the v2 tensors do not exist in that tree.
v1 checkpoints load on main, so the move is one-way: main reads both, the serving build reads only v1. Running v2 means
serving from main (64 commits ahead, including the unreleased `v0.8.6rc1` line), which is a runtime change for the whole
machine and falls outside this thread's remit. PR #5998 (fused grouped v1 experts) is a v1 optimization and would be
unrelated to v2 kernels.

### Small run (about 30 s of GPU, nothing else running)

Port 8011 had no listener and no oMLX, mlx-lm or mlx-vlm process was running before the run. A research-only environment
was built from main `15574582` with `uv` in a scratch directory outside the production release; it imports and reports
`TRELLIS_VERSION` 2. The v2 `Engine` and `Job` were run at code t4 on two real BF16 tensors of the uncensored source
(layer 9 shared-expert `down_proj` 2048 x 512 and DeltaNet `out_proj` 2048 x 4096) and decoded back through
`TrellisLinear`. The output error was measured against a BF16 reference on 64 random rows, with an identity-like
Gram (random inputs, so no calibration); the affine baseline is plain `mx.quantize` 4-bit group 64.

| tensor | trellis t4 relative output error | affine 4-bit g64 relative output error | stored bytes, trellis / affine |
|---|---|---|---|
| shared-expert `down_proj` | 0.065 | 0.100 | 524,288 / 589,824 |
| DeltaNet `out_proj` | 0.048 | 0.097 | 4,194,304 / 4,718,592 |

Measured, on two tensors with no calibration and an output-error metric that is not KL: the v2 path runs on this machine,
and at 4 bits its weight-space error is about half that of plain affine 4-bit, in 11% fewer bytes (the byte difference is
affine scales and biases; the real oQ4h plan also differs). Time was 13.9 s for the 8.4 M-weight tensor. Scaled linearly to
the 7.6 B decoder weights this is roughly 3.5 hours for a full build without calibration, Derived and likely a lower
bound, since the real build adds imatrix calibration, and the batched-expert path may differ. This does not say the
checkpoint is better by KL or by task quality.

### Recommendation

**Build ours as v1 now; run v2 as a separate, later experiment.**

- v1 matches the serving runtime (`546aa6816acd` plus #5998), so the build can be served, A/B-ed against the existing
  oQ4h-hc8 and the two third-party builds, and rolled back, without a runtime change. v1 is also what dsif2012 and
  zviratko published, so the comparison is like for like.
- v2's published evidence is oQ3h, M3/M5 hardware, and no Qwen4 4-bit v1-to-v2 pair. The POC shows the path works and
  hints at a weight-space gain; it does not show a KL or task gain, nor a speed result on the M4 Max.
- v2 costs a runtime move to main (loading, MoE expert offload unsupported, a longer build), and cannot be rolled back
  by the same serving build. If we want it, the falsifiable question is: at matched size and the same imatrix, does v2
  oQ4h have lower KL than v1 oQ4h-hc8 on Qwen4 and keep decode within the MTP-on tolerance on the M4 Max? That needs a
  research-only server on main on its own port and a full build, so it belongs in its own experiment ID, with a kill
  criterion after a one-layer or one-shard KL.
- For the MTP graft: `combine_mtp_into_output` exists at `546aa6816acd`, but `validate_mtp_donor_pair` accepts Qwen3.5 and
  Qwen3.6 recipients only and raises for `qwen4_moe` (read from source), so the quantizer's own donor route does not apply
  here. The graft goes into the BF16 source, as in the next section.

## Full-byte checks of the MTP verdict and the graft (2026-12-10)

Both CPU-only, run over the complete tensors rather than samples.

- **Source head against both official heads.** All 31 `mtp.*` tensors of `OpenUncensored/Qwen4-35B-A3B-Uncensored`
  (`0b86787a3396`) are byte-identical to the official head at `849378c8db0d` (before the 2026-12-07 update), and differ
  from the head at `c93e56b88723` (after it); the two official heads differ from each other in all 31. This turns the
  "pre-update MTP" verdict for the source from sampled to Measured. The quantized builds' verdict stays Inferred.
- **Overlay.** The BF16 source for the new-head arms is a directory of symlinks to the source files plus shards 31 to 33
  rewritten with the 31 official tensors (a separate extra shard would leave duplicate keys in the old ones). The
  official shards' and the source shards' sha256 equal the Hub's LFS hashes. In the rewritten shards 31 to 33, all 1,207
  non-`mtp` tensors are byte-identical to the source's, with the same names, shapes and dtypes, so the graft changed
  only the 31 keys. The source files were not modified.

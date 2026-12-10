# Uncensored oQ4h builds: recipe, arms and determinism

Built 2026-12-10 on one M4 Max. Source and MTP provenance are in [`survey.md`](survey.md). Nothing here is a quality
or speed result; it records what was built and what was checked about the builds.

## Recipe

Same as the published oQ4h-hc8 build ([notes](../qwen4-mac/release/notes-oq4h-hc8.md)): oMLX
`quantize_oq_streaming`, level 4, enhanced, Hadamard-rotated experts, MTP kept, `oqe_code_multilingual` 1024 samples of
512 tokens, streamed from the BF16 source. oMLX is upstream `546aa6816acd`, which already carries the hyper-connection
8-bit floor (#6000) and the tokenizer fix (#5930), so no local patch is needed for the main arms. Scripts:
[`scripts/build_oqh.py`](scripts/build_oqh.py), [`scripts/graft_mtp.py`](scripts/graft_mtp.py),
[`scripts/merge_imatrix.py`](scripts/merge_imatrix.py). Resulting config blocks (override counts, oQh format version 1,
120 oQh tensors, 76 MTP tensors) equal the published oQ4h-hc8 build's.

## Arms

| arm | MTP head | hyper-connection | build s | bytes on disk |
|---|---|---|---|---|
| `...-oQ4h-hc8-mtp` (main) | official `c93e56b88723`, grafted into the BF16 source | 8-bit g64 | 1,136 | 35,211,778,910 |
| `...-oQ4h-hc8-mtp-srcmtp` | the source's own (pre-update) head | 8-bit g64 | 2,266 | 35,211,778,805 |
| `...-oQ4h-hc4-mtp` | official `c93e56b88723`, grafted | forced 4-bit g64 | 1,141 | 35,034,198,393 |

Bytes include `BUILD.txt` and exclude `SHA256SUMS`. The three differ by 105 bytes (main and srcmtp, from `BUILD.txt`
text), and hc4 is 177,580,000 bytes smaller (about 0.5%).

## Findings

- **Removing the hc8 floor is a no-op at level 4 (Measured).** With #6000's three lines deleted, the quantization config was
  identical to main's: the byte plan already puts all 242 hyper-connection projections at 8-bit g64. The floor only
  matters at lower levels (the oQ3.5 builds). The ablation therefore forces 4-bit g64 instead
  ([`config/hc-4bit.patch`](config/hc-4bit.patch)).
- **The 4-bit change has one side effect on the plan (Measured, deterministic across two builds).** The bytes freed move
  one bit of expert precision: `layers.27.mlp.switch_mlp.down_proj` goes from 5 to 4 bits and `layers.5...down_proj` from 4
  to 5. Everything else outside the hyper-connection tensors and the MTP head is byte-identical to the 8-bit arm. The hc4
  arm is therefore "HC at 4-bit plus these two expert tensors", not HC alone.
- **MTP-only ablation.** Main against srcmtp: all 2,497 non-MTP, non-hyper-connection tensors and all 807
  hyper-connection tensors are byte-identical (Measured); the 76 `mtp` tensors differ, as intended.
- **Calibration.** The imatrix is shared: backbone statistics from one collection, `mtp.*` statistics from the collection
  run with the new head ([`merge_imatrix.py`](scripts/merge_imatrix.py)). Two independent collections differ in the
  backbone at median relative L1 8.8e-6 (max 6.3e-4, 642 of 1,524 keys bit-identical) and in `mtp.*` at median 0.165
  (max 0.54, 20 of 46 identical). The backbone difference is numerical noise; the `mtp.*` difference is design: the
  collection runs the MTP head, whose inputs depend on its own weights. The two were merged so that backbone tensors come
  out identical across arms.
- **A byte-reproducible build needs an idle machine (Measured; mechanism not established).** Main built while other GPU jobs
  ran differed from srcmtp in 705 of 2,497 non-expert-block tensors and 238 of 807 hyper-connection tensors; main built on
  an idle machine differed in none. The quantizer source holds no wall-clock budget (time is used only for progress
  logging), and its memory-dependent calibration micro-batch is 1 on this machine at any load, so neither explains it.
  The loaded main build is kept outside the model directory for comparison.

## Checks

- Source and the three official shards: sha256 equal to the Hub's LFS hashes. Source `mtp.*` tensors byte-identical to the
  pre-update official head and different from the new one in all 31 (survey).
- Smoke test ([`scripts/smoke.py`](scripts/smoke.py)) on a research oMLX with MTP adaptive depth 2, one request each:
  a chat, a tool call and an image, all passed for the three arms, with MTP drafting recorded in the server log (main and
  hc4 18 of 20 drafted tokens accepted over the three requests; srcmtp 16 of 22). Three requests are not an acceptance
  measurement.
- `BUILD.txt` and `SHA256SUMS` are in each model directory.

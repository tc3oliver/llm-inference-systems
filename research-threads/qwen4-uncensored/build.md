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
text), and hc4 is 177,580,517 bytes smaller (about 0.5%).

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
- **A byte-reproducible build needs an idle machine (Measured; mechanism not established here; see "Donor builds and the micro-batch pin" below, which narrows it to the calibration micro-batch).** Main built while other GPU jobs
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

## oQ4e baseline with the new MTP head

Built for the release comparison and as the base for mixed-precision work: the same BF16 overlay (source `0b86787a3396` with the official `c93e56b88723` head, whose three `mtp.*` shards are byte-identical to those of `e45bb95`, only the README differs), the same quantizer (upstream `546aa681`) and the same merged imatrix as the oQ4h build, with the rotation off.

- **Recipe** ([`scripts/build_oqe.py`](scripts/build_oqe.py)): level 4, enhanced, `preserve_mtp`, `hadamard=False`, imatrix 1,024 x 512 from the merged cache, Hessian code refinement on. The imatrix cache signature holds the source files, the calibration data and the layer walk, and not the rotation, so the oQ4h build's cache is valid; the build reused it (the cache file's modification time did not change).
- **Plan check before the build** ([`scripts/plan_check.py`](scripts/plan_check.py), [`scripts/plan_diff.py`](scripts/plan_diff.py)): the byte plan was computed without quantizing (4 min 44 s) and compared with a published oQ4e from headers and config alone. 766 of 797 planned tensors agree in bits, group and mode; the other 31 are `conv1d` tensors that the plan lists and no build quantizes. The n-gram table (4-bit, group 32) and the MTP tensors are outside that plan; the finished build has 756 entries in its `quantization` block, as the published build does. Measured (headers and config only).
- **MTP tensors**: dsif2012's oQ4e, zviratko's oQ4h and our oQ4h carry the same 76 `mtp.*` tensors with identical names, dtypes, shapes and `quantization` entries (16 tensors at 8-bit group 64, 3 at 8-bit group 128, 3 at the default 4-bit group 64, 10 left bf16; the MTP experts are plain affine 4-bit, not rotated), so those tensors can be exchanged between the checkpoints unchanged. Measured (headers and config).
- **Build**: 1,065 s under the shared GPU lock, 33 GB in 7 shards, shard sizes equal to the published oQ4e's. Phases: plan and load 135 s, plain quantization to 422 s, refine from 422 s to about 1,060 s. The progress counter maps refine to 90.0 through 92.0 only. One unqueued 6-second GPU test run by another worker ended about three minutes before the build began. Whether this build is byte-reproducible has not been tested; a published artifact gets two idle builds compared by hash.
- **Smoke test** on unmodified oMLX v0.8.5 (native kernels built from source): chat, tool call and image request pass, and MTP drafting runs (3 records, 21 of 22 drafted tokens accepted over three requests; not an acceptance measurement).

### Refine and donor builds

Refine (`omlx/oq.py` `_refine_oqe_streamed`, `_OQRefineWriter`) reads the plain-quantized codes back from the output shards, walks the BF16 source layer by layer, forwards each layer's original block output into the next, and refines each tensor against its own layer's input statistics (fixed set of 176 + 64 samples of 512 tokens, independent of the imatrix size). A tensor's refined bytes therefore depend on its own weights, imatrix entry, bits and group and on its layer's original-path inputs, not on other tensors' widths; refining an already refined tensor is not idempotent, so there is no resume from finished shards. A donor build (`scripts/build_donor.py`) computes the byte plan with the override off, then sets every decoder routed-expert projection to another (bits, group); `scripts/donor_check.py` compares all other tensors with the baseline byte for byte, which is the direct test of that independence for expert widths. Cost of a full build: about 19 minutes.

### Calibration size at this quantizer

The imatrix sample count passed to `quantize_oq_streaming` is the step of an adaptive collection, not its size. In `omlx/oq.py` at `546aa681`, `adaptive_max_samples = max(n, min(n * _OQE_MAX_SAMPLE_MULTIPLIER, _OQE_MAX_ADAPTIVE_SAMPLES))` (lines 10333 and 11474), with the multiplier 8 and the cap 1,024 (lines 8612 and 8613); collection continues in rounds of `n` samples until expert coverage is sufficient (lines 10555, 10577, 11826). For this source 12 of 31,488 routed experts never receive a token, coverage is never sufficient, and a request for 128, 512 or 1,024 samples all end at 1,024 processed samples. A published report that requested 128 shows eight rounds of 128 and 1,024 processed samples. Observed (report files of two published builds, source lines). A size comparison at this quantizer therefore needs the cap lowered; upstream `#6294` (stop when a round reaches no new expert) would end this source's collection after four rounds. Not established: whether the smaller sets are prefixes of the larger one (not yet read from `_load_builtin_calibration`).

## Calibration content test (predeclared 2026-12-11, before the collection)

Why: the calibration text shipped with the quantizer holds no Traditional Chinese (characters that exist only in Traditional: 11 in `zh`, 69 in `mixed`, none in `chat`; Simplified-only characters: 7,174, 11,569 and 886), and the full-vocabulary KL of Traditional Chinese text is about 2.5 times that of the other categories (evals). Whether that is a calibration gap or a property of the quantization is not known; this build tests the first.

- **Arm:** the oQ4e baseline recipe (`scripts/build_oqe.py`: upstream `546aa681`, level 4, enhanced, refine on, c93e56b overlay) with the changed calibration of [`scripts/build_oqe_cal.py`](scripts/build_oqe_cal.py), micro-batch pinned to 8. One imatrix collection on the overlay (new cache path; backbone and MTP statistics together), then one build.
- **Mix** ([`data/oqe-cal-mix-v1.json`](data/oqe-cal-mix-v1.json), made by `scripts/make_cal_mix.py` with seed 20261211; positions and source row numbers only): sizes unchanged (1,024 imatrix rows, 240 refine rows); a quarter of each is replaced by rows of the calibration split. Imatrix: 256 rows = 128 Traditional Chinese + 32 each of code, English, reasoning, tool calling, at positions drawn without replacement. Refine: 60 rows = 30 Traditional Chinese + 8 code, 8 English, 7 reasoning, 7 tool calling. The two sets use different source rows. Korean, Japanese, German, French and Spanish stay in the remaining three quarters.
- **Control:** the existing baseline (default calibration, micro-batch chosen by memory). Its difference from a pinned build of the same recipe is rounding noise (D5 check: 2% to 13% of the quantization error in norm); effects of 3% or more are what this test looks for.
- **Score:** `tools.quant_kl score --full-kl` on the selection set, per category, paired bootstrap over sequences against the baseline. **Adopt** if Traditional Chinese KL falls by at least 3% (relative) with an interval excluding zero and no other category rises with an interval excluding zero. A second check on text from a different source than the split's Traditional Chinese (Taiwan Wikipedia in both calibration and selection) is requested from evals, with Japanese, Korean and one European language as regression checks.
- **Also read from the collection report:** whether the 12 never-reached experts stay at zero count.
- **Not established beforehand:** whether a gain on the selection set transfers to text from other sources, and whether calibration changes reorder the mixed-precision plans mixer ranks with the default calibration.

### Donor builds and the micro-batch pin (2026-12-11)

Three uniform expert donors were built on the baseline plan (`scripts/build_donor.py`; byte plan computed first with the override off, then every decoder routed-expert projection at another width). Hash comparison of the 2,900 non-expert tensors, `scripts/donor_check.py` (reading the safetensors files):

| comparison | micro-batch | free memory at start | non-expert tensors that differ |
|---|---|---|---|
| D5 (experts 5-bit g64) against the baseline | memory-chosen, not logged | not logged | 564 (packed codes only; 2% to 13% of the quantization error in norm on three tensors) |
| D4-g32 against D4-g128 | pinned to 8 in both; memory would have chosen 9 and 8 | 31.8 and 30.1 GB available | 0 |
| D4-g32 against the baseline | pinned 8 against memory-chosen (not logged) | n/a | 0 |

Reading. Measured: two builds that differ only in the expert format and that started under different free memory (the memory rule would have chosen micro-batch 9 for one and 8 for the other) have bit-identical non-expert tensors when the micro-batch is pinned, so those tensors do not depend on the expert format and the pin removes the load dependence at this size. The D4-g32 build equals the baseline in all non-expert tensors, which suggests the baseline's own micro-batch was 8; that is Inferred, since the baseline's value was not logged. The 564 differences of the unpinned D5 are consistent with a different micro-batch (the Hessian sums accumulate in another order) and were not isolated further. The earlier statement that a byte-reproducible build needs an idle machine is therefore narrower than written: what the evidence supports is that the micro-batch, chosen from live free memory by `_oqe_calibration_batch_plan` (`omlx/oq.py` lines 4742 to 4757), must be the same. Not established: whether pinned builds also repeat bit for bit across two runs of the same recipe (the release builds are done twice and compared by hash). Candidate upstream improvement: a build option that fixes the micro-batch, so builds repeat regardless of free memory.

### Loading our checkpoints on stock installs

Every Qwen4 checkpoint carries `tokenization_qwen4.py` (sha256 `ce4252e2cbc7...`, byte-identical in Qwen/Qwen4-35B-A3B at `c93e56b88723`, in OpenUncensored's source and in our builds) whose `init_xgrammar` imports `xgrammar` inside the method. Transformers 5.25 collects the imports of a remote-code file by syntax tree and skips only those inside a `try`, so a load without xgrammar stops with "requires the following packages ... xgrammar". The release therefore wraps that one import in try/except ImportError, with the Apache-2.0 change notice in the file and a `LICENSE` file in the directory (`scripts/prepare_release.py`, run on the final build only; it refuses unless the original file's hash matches). Token ids and rendered chat templates are identical to the original's (hash `ce3dfa40fa24b0ee`, five texts and three template settings).

| install | xgrammar | native custom kernels | status |
|---|---|---|---|
| macOS app (DMG) | bundled (`packaging/build.py`, `_install_xgrammar`) | precompiled (README, "official DMG ships the kernels") | read; not run |
| `brew install jundot/omlx/omlx` | no (Formula option `--with-grammar`) | no | read; not run |
| `brew install ... --with-grammar` | yes | no | read; not run |
| `brew install ... --with-custom-kernel` | no | yes (needs full Xcode) | read; not run |
| `pip install -e .` / `omlx` without extras | no (extra `grammar`: xgrammar 0.2.9, apache-tvm-ffi 0.1.11) | no (README: plain pip install skips them) | read; not run |
| throwaway venv, v0.8.5 source, default dependencies, kernels built in tree | no; no torch or torchvision | yes (`native_kernel_status`: attention, lowbit, oqh, quant_matmul, sparse_index available) | **run**: modified tokenizer file loads; chat, tool call, image and MTP depth 2 pass (21 of 22 drafts accepted over three requests) |
| the same venv with a source tree without kernels | no; no torch or torchvision | no (all five unavailable) | **run**: same result; the affine oQ4e needs no oQh kernels |
| the same two venvs with the unmodified tokenizer file | no | yes and no | load fails on the xgrammar import (lead's log of the first attempt; not repeated here) |

No speed is claimed from these runs.

### Calibration content build: output (2026-12-11)

`Qwen4-35B-A3B-Uncensored-oQ4e-calmix` finished with return code 0 after 2,125 s (collection about 15 minutes with a new cache, refine 640 s, micro-batch pinned to 8; the memory rule would have chosen 13 for the collection and 8 for refine). Same 7 shards with the same sizes as the baseline, 76 `mtp.*` tensors in the index, 785 imatrix entries. Coverage after the single round of 1,024 samples: 9 routed experts with zero count, against 12 for the default calibration (Observed, `oq_imatrix_report.json` of both builds); the three extra experts reached are not identified. The refine report gives a Hessian error reduction of 0.0873 against 0.0875 for the baseline. The report still holds the absolute cache path (a test build; a release build is sanitized by `scripts/prepare_release.py`). Scores follow in `data/mixed-kl-calmix.*` and `data/mixed-multi-kl-calmix.*`.

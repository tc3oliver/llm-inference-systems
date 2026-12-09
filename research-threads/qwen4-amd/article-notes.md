# Article notes: Qwen4-35B-A3B on MI300X

Material for a meowcoder.com/study article on this thread. This page is an outline, not the article. It
quotes no number of its own: each point names the findings that carry the number, its evidence label
and its data. Where this page and `FINDINGS.md` disagree, `FINDINGS.md` is correct.

Status, 2026-12-09: the thread is closed (F59). The article is published (2026-12-09) at https://meowcoder.com/study/261209-qwen4-mac-mi300x/, as one article with the Mac track. This outline is kept as written.

## Working title

Where the speed came from: Qwen4 on MI300X. Two switches did almost all of it. Kernel work on the
default path added a few percent, and the bigger kernel wins sat on paths users do not run.

## Arc

1. **Day 0: the model does not run on MI300X.** The dedicated `qwen4` image is gfx950-only, and the
   recipe's `--monokernel` fails on gfx942. The nightly image works once the recipe drops it.
   F1, F32, F34; upstream vllm#72457 (MI300X and MI325X verified).
2. **Two switches are almost the whole gain.** AITER on is about a fifth of decode time (F18). MTP3 adds
   more, but how much depends on the prompts (step 6). Stock to recipe at c=1 is about 1.4x on text,
   not the 2x a random-token benchmark suggests. F53, corrected by F54.
3. **What our kernel work added on the default path.** Each change is 1-3% end to end. Stacked, c=1
   gains 3.8%, below the release gate. F29, F35, F45/F46, F51; aiter#9383 is the one that ships as
   a PR.
4. **The bigger wins were off the default path.**
   - The Triton MoE config gave −9.7%, but only with AITER off; the PR was closed for that reason
     (F36, F49).
   - The QSA prefill kernel gains 1.06-1.65x (F42, F47, F52), but vLLM does not route gfx942 to it
     (F56).
   - Lesson: before tuning, state which default config runs the code.
5. **An isolated kernel bound is not an end-to-end bound.**
   - The shared-expert gate fusion has a ~4.2% graph-replay bound (F57). End to end it is +0.5%,
     because vLLM already overlaps the shared expert on a second stream. Turn that stream off and
     the same patch gains 5.2% (F58).
   - Related: a 4% memset whose removal gains nothing (F31), and a single-launch HC kernel that is
     not faster (F33).
6. **Benchmark hazards found along the way.**
   - Random-token prompts double MTP's apparent gain (F54).
   - Fixed-length runs fake a 3-4x TTFT gain under MTP (F40).
   - AITER's MoE is not repeatable at temperature 0, so MTP acceptance and TPOT swing about 20%
     between runs (F39, F44).
   - `benchmark_moe` understates in-model gains (F41).
   - A gain measured on the image halves on AITER main (F46).
7. **Bytes are not time on gfx942.** The FP8 trunk is slower than BF16 once its quant kernel is
   counted (F14, F25). A c=1 step is 1,160 to 1,394 launches; that it is bound by launch count before
   weight bytes is **Inferred** (F19, `kernel-profile.md`).

## What not to claim

- That launch count is the limit: it is **Inferred** (F19, F53); no control isolated it.
- Any MTP3 ranking between arms: **Not established** (F35, F58).
- That aiter#9383 or vllm#72457 merged: both are open at the time of writing. Check the state
  before publishing.
- The ~2x of F53: it holds for random 1024/1024 only (F54).

## Upstream record to cite (state on 2026-12-08)

- **Open, ready:** vllm#72457 (recipe), aiter#9383 (split-K).
- **Open, draft:**
  - aiter#9384 and #9419 (QSA): their bodies say vLLM does not reach these paths on gfx942.
  - vllm#72424 (benchmark_moe prune).
- **Closed:**
  - vllm#72433 (Triton config, off the default path).
  - vllm#72420 (wvSplitK, too small).

## Links the article must carry

Per the repository rules: this thread's `README.md` and `FINDINGS.md`, `data/README.md` for
provenance, and the portfolio page. The thread README links back to the article (done,
2026-12-09).

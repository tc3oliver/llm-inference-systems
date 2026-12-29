# Article notes: DeepSeek-V4.1-Flash on MI300X

Material for an article on this thread. This page is an outline, not the article. Each point names the findings that carry the number, its
evidence label and its data. Where this page and [FINDINGS.md](FINDINGS.md) disagree, `FINDINGS.md` is correct.

Status, 2026-12-28: not written. One article from this thread is already out, on the serving pause (F5, F10):
https://meowcoder.com/study/261224-vllm-long-prompt-pause/. Link to it instead of telling it again.

## Working title

From 93 to 491 tokens a second: where the speed of DeepSeek-V4.1-Flash on four MI300X came from.

## The numbers to lead with

One TP4 server on four MI300X, natural text, batches that start together, output tok/s (F26, observed, not a matched pair):

| requests | v0.33.0 | stack13 | ratio |
|---:|---:|---:|---:|
| 1 | 93 | 491 | 5.3 |
| 8 | 470 | 1475 | 3.1 |
| 64 | 1612 | 3669 | 2.3 |

First token of a lone request, about 1K / 8K / 32K tokens: 111 / 388 / 1510 ms to 51 / 195 / 776 ms (F26).

## Arc

1. **The model runs, at 93 tok/s.** v0.33.0, no DSpark. Loading is a story of its own: 462 s by default, 29 s with
   `OMP_NUM_THREADS=1` (F1, F2).
2. **Most of the gain is work by others.** For one request: 93, then 102 on a newer nightly, 215 with DSpark, 442 with `--monokernel` and the
   open pull requests. Name them and their authors; the list is under build `A` and `B` in [data/README.md](data/README.md). F1, F3, F26.
3. **Drafting is not free under load.** Five drafts for each request push a step past the 42 rows the monokernel takes, and throughput drops from
   7 to 8 requests. Adaptive verification removes most of the drop (F4, F11).
4. **A benchmark can point the wrong way.** With answers of equal length, DSpark looks slower at 16 to 48 requests. With mixed lengths it wins at every
   level (F20, repeated on stack13 in F25). The real cost was in the steps that take in a prompt, which ran without graphs.
5. **So the best change of the second round was a setting.** Piecewise graphs give 9 to 21% steady throughput, and with the two kernels of F22
   the first token of a 300-token prompt goes from 87 to 45 ms (F22). F24 takes it to 37 ms.
6. **Then kernels, where steps are wide.** The rewritten expert kernel adds 10 to 14% from 32 requests up, nothing below (F22). It was then
   extended to prompt steps (F23) and to 512 rows (F24).
7. **Two bugs found on the way.** Image tokens were routed with the text bias: 56 to 99% of them had a wrong expert, and the scores hardly moved
   (F23). A graph setting silently swapped an activation for one that rounds twice (F24).
8. **What did not work.** Faster steps that made no faster server (F21); an own BF16 GEMM, 2 to 88% slower (F24); all-reduce, at most 2.8% to win
   (F25); skipping drafts (F13); larger all-reduce buffers (F3).
9. **Where it stops.** GPUs are 99% busy and the largest item is the expert layers, 38% (F25).

## Quality, and how to say it

- GSM8K, first 400: 97.0% on the unmodified nightly, stack11 and stack13 (F6, F23, F24). v0.33.0 has no matching run.
- "Long answer without an answer" means: the model used all 6000 tokens in its reasoning, so the reply is empty. About four in five are
  loops. Rates: nightly 6.0%, stack13 6.3%, stack11 5.4 to 5.7% (F24). The unmodified build does it too.
- Say that the release rule was changed after part of the data was in (F24). It is the honest part of the story.

## What not to claim

- That 5.3 times is the effect of our work, or of any one change. Version, DSpark, patches, settings and host all differ (F26).
- The gain of stack13 over stack11 as one number. It is 24 to 33% with requests arriving all the time (`steady.py`) and 2 to 18% with batches that
  start together (`sweep.py`). Name the load, and do not multiply the first by the table above (F23, F24, F26).
- That the image fix improves answers: p = 0.37 (F23).
- That stack13 is as good as stack11 on long answers: a small loss is likely, p = 0.009 (F24).
- That memory bandwidth is the limit for the experts: **Inferred**, no control isolated it.
- Anything about loads over 25 minutes, or two stack13 servers on one host: not tested.

## Check again before publishing

- The state of every pull request named; none of builds `A` and `B` was merged on 2026-12-28. Own: vllm#77345 and
  vllm#78336, both open.
- vllm#78336 is the image-token fix of F23 written again for upstream, on another code path. It makes that path slower, most at low request counts; its numbers are in the pull request
  and not in this thread's data. Do not mix them with F23, where speed did not change.
- The branches `deploy/dsv41-stack6`, `deploy/dsv41-stack11` and `deploy/dsv41-stack13` of `tc3oliver/vllm` are public, and so is
  `deploy/dsv41-v0.1.32` of `tc3oliver/aiter` (v0.1.32 with ROCm/aiter#8454), which the stack images use. The images are not: do not promise readers a
  download.

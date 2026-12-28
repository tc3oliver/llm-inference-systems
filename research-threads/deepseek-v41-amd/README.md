# DeepSeek-V4.1-Flash on AMD MI300X (gfx942)

## Result so far

TP4 on four MI300X, natural text, output tok/s. The first column is the starting point, not a matched control: runtime version,
DSpark, `--monokernel`, the prefill setting and patches all differ (F11, F17). The same holds for stack13 against it, which also ran on a
second host of the same type (F26).

| requests | v0.33.0, no DSpark | build D | final, also takes images | stack13 |
|---:|---:|---:|---:|---:|
| 1 | 93 | 441 | 443 | 491 |
| 8 | 470 | 1381 | 1336 | 1475 |
| 16 | 742 | 1630 | 1791 | 1936 |
| 32 | 1126 | 1986 | 2222 | 2528 |
| 64 | 1612 | 2889 | 2946 | 3669 |

- Means of the starts on 2026-12-24; stack13 is the mean of two starts on 2026-12-25 (8 requests: 1437 and 1513). Single starts of other
  builds were up to 5% faster at 1 to 16 requests (F4).
- Build D (F6) and the final build (F17) passed the accuracy and 25-minute load checks. Long greedy answers can still loop (F15). DSpark off is faster only for requests of equal length (F20).
- stack13 against v0.33.0: 5.3 / 3.1 / 2.6 / 2.2 / 2.3 times at 1 / 8 / 16 / 32 / 64 requests (derived; observed, not a matched pair, F26). TTFT of one
  request of about 1000 tokens 111 → 51 ms, from different clients and prompt lengths. Most of the gain is upstream work (below).
- Newer build stack12, second host, requests arriving all the time: 1571 / 2036 / 2678 / 3872 tok/s at 8 / 16 / 32 / 64 requests, 23 to 33% above
  stack11 on the same host; TTFT of a 300-token prompt 87 to 45 ms. stack13 adds wider steps: 5387 tok/s at 128 requests; 6.3% of long answers fail against 6.0% on the unmodified nightly and 5.7% on stack11 (F24). Most of it at 8 to 24 requests is a graph setting (F22, F23). Not the load of the table above.
- Images: first token of a request with four photos 442 → 263 ms; a single photo is 17 ms slower (F18). On generated circuit
  sheets, values and most net labels were read, wires mostly not (F19).
- Most of the gain is upstream work: DSpark, `--monokernel` and the open pull requests listed in [data/README.md](data/README.md).
  From this thread: the serving-pause fix (F5, F10, F12), small kernel changes (+2% for one request, F3), 48-row steps (F11) and the settings.
- Submitted: [vllm-project/vllm#77345](https://github.com/vllm-project/vllm/pull/77345), the serving pause, and
  [#78336](https://github.com/vllm-project/vllm/pull/78336), the image-token fix; both open on 2026-12-28.
- Article (Traditional Chinese): [why a long prompt pauses every running request](https://meowcoder.com/study/261224-vllm-long-prompt-pause/).

## Plan and setup

- Status: in progress; results in [FINDINGS.md](FINDINGS.md) (F1-F26), data in [data/](data/README.md), article outline in
  [article-notes.md](article-notes.md), measurement
  scripts in `scripts/`, server commands of the baseline and stack13 in
  [config/server-commands.md](config/server-commands.md). Server starts per arm are stated with each result.
- Model ID, immutable revision, license: `deepseek-ai/DeepSeek-V4.1-Flash-1214`, revision `1589ebaa`, MIT.
- Primary sources and date checked: model config and tensor index, the vLLM recipe for
  DeepSeek-V4.1-Flash, vLLM v0.33.0 source, vLLM and AITER pull requests; 2026-12-23.
- Model architecture: 40 layers, hidden size 5120, 384 routed experts (top 6), compressed sparse
  attention with an indexer, two Engram layers, hyper-connections, DSpark draft head (block size 5).
- Precision and memory: MXFP4 experts, MXFP8 dense weights, 510 GB in total. The recipe keeps the
  Engram tables in host memory, reports about 81 GiB per rank at TP4, and reports that TP2 does not
  fit on a 192 GB card.
- Runtime/hardware capability (documented by the recipe; both were later run here, TP4 with the patches in F1): TP4
  without `--monokernel`; TP8 with it.
  At TP4 on 192 GB, `--monokernel` does not fit until vllm-project/vllm#69290 and ROCm/aiter#8454 land.
- Reference baseline: vLLM v0.33.0, TP4, the recipe's MI300X settings, context limited to 262,144.
- Matched control: the same server settings with DSpark off and on. v0.33.0 was run with DSpark off only.
- Workload: cold random prompts at 1K/8K/32K, 128 output tokens, concurrency 1 and 4, three repeats
  after a warmup; natural-text decode at concurrency 1 and 8.
- Correctness gate: arithmetic, 4,096-token forced decode, long natural text, one tool call, and
  retrieval from a long prompt. Speed is not reported for an arm that fails it.
- Hypotheses, in order:
  1. The v0.33.0 baseline passes the correctness gate with this checkpoint, DSpark off and on. Passed with
     DSpark off; DSpark on was not run on v0.33.0.
  2. GEMM lookups miss on 304-CU gfx942. Dropped after reading the source: the dense prefill
     products do not go through the AITER GEMM tables, so new rows would change nothing. Not
     confirmed with a profile.
- Stopping rule: stop a direction when its ceiling in a profile is below 3% of step time.
- Limitations: an earlier V4-Flash stack (TP2, 256 experts, hidden size 4096) does not carry over. Its
  tuning tables and full-file overlays are for other shapes and another runtime version.
- Related upstream work: vllm-project/vllm#60731, #67540, #74922 (merged); #69290 (draft), #70294, #71183,
  #73472, #73474 (open on 2026-12-23); ROCm/aiter#6286 (merged); #8454 (open), #9711 (draft on 2026-12-23).

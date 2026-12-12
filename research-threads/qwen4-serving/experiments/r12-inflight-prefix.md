# R12 / A6: in-flight prefix sharing

Question: when a request's prompt head matches one another request is still prefilling, does the runtime prefill the head twice, and does waiting for the first prefill remove that cost?

## Change (runtime branch `exp/inflight-prefix`, two commits on top of the production-candidate base)

1. A request is stored as soon as its prefill completes, under its own key, not only when the request finishes. Before this a prompt was visible to the cache only after prefill and decode.
2. A waiting request holds (bounded 20 s, falls back to normal prefill on expiry or if the donor leaves prefill) while a request in prefill shares a head of at least 8192 tokens or 30% of the prompt, with equal extra cache keys. The existing freshness wait then takes over.

Base: upstream main plus #5998, the stale-pads fix and #6278 (promote past a deferred head). The control arm is the same stack without the two commits. Tests: 7 new unit tests (defer, release, timeout, no-wait for unrelated/short/mismatched-key, early-store key) pass; 1,200 scheduler/prefix/SSD/padded-row tests pass.

## Measured (scenario `agent-tools`, max_concurrent_requests=4, seed 1, one machine; C = control, T = change)

| arm | runs | uncached agent tokens | turn-0 cached (agents 2,4) | agent TTFT p95 (s) | goodput (tok/s) | wall (s) |
|---|---|---|---|---|---|---|
| C | 2 | 80.5K, 80.6K | 0, 0 | 35.9, 34.4 | 15.5, 18.6 | 84.3, 86.8 |
| T | 2 | 64.2K, 64.1K | 8192, 8192 | 20.2, 21.6 | 21.9, 21.6 | 72.3, 73.9 |

Short-call TTFT p95: C 15.7 / 15.0 s, T 9.2 / 6.9 s. The path engaged: the deferral line is logged and the second agent of each tenant restores 8192 tokens. An earlier version of the change (T1, one run) skipped the wait when the donor had barely started and helped only tenant A.

## Restore point (derived)

The block size is 4096 tokens and a hit lands on a stored block boundary. With 11,975 shared tokens the last boundary is 8,192; with 12,411 shared tokens (second check below) it is 12,288. The "3.7K still prefilled twice" in the table's scenario is the sub-block remainder; reusing it would need a snapshot inside a block, which the store does not take for a prefix whose end the leader does not know.

## Output equality and fallbacks (Measured, one pair each, greedy, 64 tokens)

A 12.4K-token shared head, request A first and request B 3 s later, against B alone on a fresh cache:

- B waited for A, restored 12,288 tokens, TTFT 8.8 s against 10.7 s cold, and its 221-character reply equals the cold reply exactly.
- With a 43K-token head the leader's prefill outlasted the 20 s limit: B logged the deferral, then prefilled normally (cached 0, as without the change). Its reply diverged from the cold run at character 214 of 235. That run did not reuse anything, so the difference comes from batching beside A's decode, not from the change; it is the existing run-to-run noise of concurrent greedy decoding.
- Unit tests (10): donor aborted, donor leaves prefill, wait timeout, no wait for unrelated/short prompts, different image key or key range, donors with `skip_cache_store` or SpecPrefill, early store uses its own future key.

Model, adapter and cache precision are fixed per scheduler (one cache per scheduler); the only per-request cache key is the image key, which is compared.

## No regression on non-matching traffic (one run per arm, C then T)

| scenario | arm | TTFT p50 / p95 (s) | goodput (tok/s) | peak footprint (GB) |
|---|---|---|---|---|
| short-4k:8 | C | 14.4 / 27.8 | 14.3 | 36.8 |
| short-4k:8 | T | 14.3 / 26.8 | 0.0 | 37.4 |
| api-1k:4 | C | wall 6.2 s | 124.1 | 36.5 |
| api-1k:4 | T | wall 6.5 s | 127.3 | 37.2 |

The deferral line never appeared in either T log, so the change did not engage; the difference is run-to-run order. The short-4k goodput of 0.0 is the SLO cut-off (T's first request took 7.5 s, C's 2.9 s) with the other TTFTs equal within a second; it is not a throughput change (aggregate 58.6 against 57.4 tok/s).

## Footprint (derived)

Peak footprint was 0.6 to 0.9 GB higher in T in all three scenarios, including short-4k and api-1k where prompts are under 8192 tokens, so the early store never ran there. The same-sized gap with the code inert means the roughly 1 GB on agent-tools is not shown to come from the early store.

## Three arms on short-4k:8, same seed (Measured)

B = base with the stale-pads fix, P = B plus #6278, S = B plus the change, made self-sufficient: a request waiting on a prefill is promoted past, with the existing promote helper, so it does not hold the queue head and the change no longer depends on #6278 (a test fails without that call).

| arm | runs | first-token TTFT of the earliest request (s) | TTFT p50 (s) | peak footprint (GB) |
|---|---|---|---|---|
| B | 5 | 2.9 in all 5 | 14.4 to 14.6 | 36.85 to 37.04 |
| P | 2 | 2.9, 2.9 | 14.5, 14.6 | 36.84, 36.95 |
| S | 5 | 2.9 in 4, 7.5 in 1 | 14.5 to 15.3 | 36.86 to 37.21 |

Earlier, one T run of the stacked version also showed 7.5 (one more of 8 non-S runs did not). In the two slow runs the first request was prefilled interleaved with two others (three prefills finishing together) instead of first and alone; no deferral line was logged and prompts under 8192 tokens skip both new code paths, so the cause is most likely the arrival timing of the eight clients (Inferred: they send within 2 ms, admission order is a race, the base showed two orders itself, and `_find_prefill_donor` and `_store_prompt_early` return before any work for prompts under 8192 tokens). Not isolated by a control; two of seven change runs against none of eight others does not by itself rule the change out. Peak footprint is equal within 0.2 GB across arms, so the 0.6 to 0.9 GB gap seen earlier was run-to-run spread.

Self-sufficient version on agent-tools (one run): turn-0 cached 0, 8192, 0, 8192; uncached agent tokens 64.2K; goodput 23.9 tok/s; agent TTFT p95 17.9 s.

## Not established

- Two runs per arm on agent-tools, not an ABBA with n at least 3.
- - Other models, multimodal inputs end to end, TurboQuant or affine KV, a live client cancel.

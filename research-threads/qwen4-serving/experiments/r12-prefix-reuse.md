# R12: prefix reuse across agents and turns, and whether #5944 and #6278 change it

Written 2026-12-12. Prefill is compute-bound at about 1.4K tok/s (`r12-prefill-throughput.md`), so the lever is prefilling
fewer tokens. This measures how many a multi-turn coding-agent workload actually re-prefills, and why.

## Setup

Build: base-next (upstream `main` at `5872dbca` plus #5998; `base-next.md`). Arms: A = base-next, B = A plus #5944
(decode-end snapshot), C = A plus #6278 (queue promotion past a cache-freshness-deferred head); both PRs open at the time of
writing and applied cleanly. Model oQ4e with MTP, `max_concurrent_requests` 4, cold SSD cache per server, one fresh server per run,
runner `benchmarks/bench-run.sh`, scenario `agent-tools` (new in `scenarios.yaml`): two tenants of two agents, each tenant
sharing its own prompt head, five turns each with fresh tool-result text appended to the full history (the previous reply is
resent), staggered 4 s apart, plus four short calls. Prompts are generator text, not captured sessions. Prompt sizes are scaled
by the server's own token count (about 1.46 server tokens per generator token here): a first-turn prompt is about 13.5K tokens,
of which the shared head is about 12K, and each turn adds about 1.6K.

## Result 1: reuse rate (Measured, four runs, same prompts)

Counted from server usage (`cached_tokens` over `prompt_tokens`) over the agent classes:

| turn | 0 | 1 | 2 | 3 | 4 | all turns |
|---|---|---|---|---|---|---|
| cached share of prompt | 0.000 | 0.889 | 0.903 | 0.910 | 0.919 | 0.761 |

All four runs gave the same table to three decimals. Reading it:

- **Turn 0 is never reused, including by the second agent of a tenant.** All four first-turn prompts report zero cached
  tokens, although the second agent of each tenant sends the same ~12K-token head as the first. That head is prefilled twice:
  about 24K of the 80.5K uncached agent tokens in a run (30%), roughly 17 s of prefill in an 86 s run (Derived at 1.4K tok/s).
  First-turn prompts are 67% of all uncached agent tokens. **Inferred** cause, not isolated: the second agent arrives 4 s
  after the first, while the first is still prefilling (its 12K head takes about 9 s), and a prefix is only cached when its
  prefill finishes, so nothing can match yet. The server logs showed no freshness-deferral line, so the existing "wait for an
  in-flight store" mechanism did not engage either.
- **Later turns reuse everything the server could have kept.** Cached tokens equal the previous turn's prompt length minus 5,
  so the match ends exactly where the previous prompt ended. What is re-prefilled each turn (about 1.6K) is the new tool-result
  text (about 1.5K) plus the previous reply (about 100 tokens). Nothing indicates a block-granularity, snapshot-point or eviction
  miss in this shape: the cache grew to 3.2 GB of its 100 GB cap and memory stayed near 41 GB.
- A first version of the scenario with six agents and 12K heads gave 0.796 overall and 0.914 on later turns, with swap use of
  22 GB and short-call TTFT of 66 s; it overloaded the machine and was replaced. Its raw file is kept under
  `results/raw/old-agent-tools-v1/`.

## Result 2: #5944 and #6278 do nothing for this shape (Measured, n = 1 to 2 per arm; not an ABBA of n >= 3)

| arm | uncached agent tokens | agent TTFT p50 / p95 (s) | short TTFT p50 (s) | goodput (tok/s) |
|---|---|---|---|---|
| A base-next | 80,511 | 5.00 / 36.5 | 14.4 | 16.1 |
| B +#5944 (run 1 / run 2) | 80,545 / 80,586 | 5.06 / 42.5 and 4.54 / 34.4 | 14.5 / 14.7 | 12.8 / 17.8 |
| C +#6278 | 80,505 | 4.62 / 35.2 | 13.5 | 17.3 |

Cached tokens per turn are identical to the base to within 40 tokens in a run. The timing differences are inside the spread
between B's own two runs (goodput 12.8 against 17.8), so no timing claim is made. Only one ABBA block was partly run (order
A B B C); a second A run was cancelled when the cached-token counts showed nothing to measure. The unit suites touching the
scheduler and caches (1,175 and 1,168 tests) pass on both patched worktrees.

- **#5944 does not engage on chat-completions turns.** Its capture is gated on a request whose generation-prompt marker is
  absent or persists; a chat request renders the assistant marker, so the tail it would save past the marker is never selected
  (read from the diff; **Inferred** as the reason for zero effect). It targets raw-prompt flows where prompt and reply are resent
  verbatim. Its own description tested only a 4B Qwen3.5 model. The gain it could give here is bounded by the reply, about 6%
  of a turn's re-prefilled tokens.
- **#6278 had nothing to promote past.** It changes admission only when the queue head is deferred for cache freshness, which
  did not happen. This run does not test it under the load where it would; **not established** either way.

## Ranked opportunities

1. **Coalesce identical-head requests that arrive during the first one's prefill.** Make the second wait for, or reuse, the
   first's head instead of prefilling it again: about 30% of agent prefill tokens in this shape (more with more agents per
   tenant: with n agents sharing a head, n-1 of n head prefills are duplicate). Neither #5944 nor #6278 does this. It needs
   scheduler and cache-store work (a prefix that is "in progress" and a way to attach to it), so it belongs with the scheduler
   owner; not attempted here.
2. **Re-prefilled reply tokens (about 100 per turn, 6%)**: would need the stored prefix to match what the chat template
   re-renders for the assistant turn; unexplored.
3. Hit-rate on later turns is already 0.89 to 0.92, rising with history; no structural fix found there.

## Not established

That coalescing works as described (it was not built); behavior with real agent traces (shapes are generated); effect at higher
concurrency or longer think times; #6278 under queue pressure; any timing effect of #5944 or #6278 (n too small).

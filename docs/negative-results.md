# Negative results

Four hypotheses I held during EXP-001, acted on, and could not sustain, and two
more from the [Qwen4 Mac thread](../research-threads/qwen4-mac/README.md). Each
is stated as I believed it, then as the evidence left it, and they are
organized by hypothesis rather than by the order in which they broke.

## Always-on SpecPrefill improves agent sessions

False under continuation-heavy workloads that reach the cache cliff.

The hypothesis was reasonable on the microbenchmark: the cold prefill path got
three to four times faster, agent sessions are full of large prompts, so agent
sessions should get faster. What actually happens is that SpecPrefill, an
attention-based sparse prefill mechanism, produces a sparsified suffix that
does not advance the normal reusable dense prefix state, so a session that
uses it stops advancing its reusable checkpoint. In the request-level trace
the checkpoint holds at 28,672 tokens for ten consecutive requests after the
cliff while the uncached suffix grows from 17,060 to 33,979. The per-turn hit
rate in the real session arms falls 88.2% → 63.9% → 51.0% → 40.7% → 27.1%
while the dense arm stays between 75.6% and 98.6%.

The correct scope for the optimization is the disposable request, where there
is no later request to harm.

## Background dense recovery gets both properties back

True in the controlled workload I ran, and false in it too once context
growth outran recovery. Six of the eight cells are single runs.

Serve the request sparse, then quietly recompute it dense while the user is
reading — on the synthetic workload this worked. The prototype that did it was
designed to fail closed and a later review found four gaps in that design;
see [Prototype safety review](../ENGINEERING.md#prototype-safety-review). The
workload result below is separate from that, and is the reason the approach
was set aside. At 15 s of think time the
session goes from 108.7 s to 83.1 s, about 24%, and at 10 s from 108.1 s to
84.5 s, about 22%.

The condition hiding inside that result is idle time. At 5 s the gain is nearly
gone, 108.1 s against 104.4 s. At zero idle the hybrid arm runs 119.7 s against
108.1 s dense, 11% slower, because the recovery work never gets scheduled and
the session pays the sparse penalty with none of the repayment. Recovery
throughput has to exceed the rate at which the context grows, and in a busy
agent session it does not.

## A later dense request repays the debt on its own

Never tested in the trace, and the arithmetic is against it.

If sparse prefill breaks the checkpoint, then a following dense request should
rebuild it and amortize the cost. In the twenty restores I have, that never
happened, and I want to be exact about why: it was never given the chance.
Every request after the cliff carried an uncached suffix above the threshold,
so every one of them ran sparse, and a sparsified suffix does not advance the
normal reusable dense prefix state. The checkpoint sat
at 28,672 from request 11 to request 20 and the stores stopped after 44,032
tokens. Repayment was not refuted by an event; it was never attempted.

What the trace does show is the size of the bill. A dense request that
repaid the debt at request 11 would have had to recompute 17,060 tokens, and
by request 20, 33,979. The sparse requests in between saved at most the
fraction of tokens the selector drops on each of them. That is an arithmetic
argument from the suffix series, not an observation of a repayment failing,
and I did not run an arm that forces a dense request after every sparse one.

## A synthetic interactive workload is enough validation

False. Real workload geometry changed the conclusion.

The synthetic workload was built to model an interactive session, and it did
model one — it even produced the zero-idle warning that the real sessions
later confirmed. What it could not produce was the shape of a real agent's
context: how fast the prompt grows, how often tools fire, how much of the
previous turn survives into the next one. Those are the variables that decide
whether a session reaches the cliff, stays below the SpecPrefill threshold
entirely, or sits between the two.

Three real observations produced three regimes. The synthetic workload produced
one, and it was the one where the optimization looks good.

## Folding the shared expert closes the rest of the oQh decode gap

False with MTP off; unanswered with MTP on.

After the fused routed path for Hadamard-rotated (oQh) experts, oQ4h-hc8 still
decoded about 0.4 ms per step slower than oQ4e. The oQh path ran the shared
expert as its own launches, where oQ4e folds it into the two expert launches, so
the shared expert looked like the obvious remainder. I folded it in a fork build
and ran it as a matched pair against the routed path alone. It decoded 0.6%
faster at 1K, 0.0% at 8K and 1.2% at 32K. In time per step that is 0.050 ms at 1K
and -0.003 ms at 8K, under the 0.14 ms line I had set in advance for "not the main
residual". With MTP on, the one cell that cleared 3% was also the cell where the
oQ4e control moved by more than 3%, so that run does not answer the question
either way. Source: [`oqh-residual-gap.md`](../research-threads/qwen4-mac/oqh-residual-gap.md),
`research-threads/qwen4-mac/data/raw/oqh-shared-fold/`.

About three launches per layer went away for almost no time. That was the useful part: it
says the remaining gap is not mainly launch count in the shared expert. It points at the
kernels that exist only for the oQh format.

## A memory-pressure run shows whether the SSD n-gram table stays cheap

Not shown. The run answered nothing.

With the n-gram table on SSD and tens of GB free, offload cost 4% to 8% of decode.
oMLX assumes the table runs at 0.4 times resident speed under pressure, so I
predeclared a pressure arm. A separate process held memory to make the machine
behave like a 32 or 48 GB Mac, and the rule counted a request only if more than
1 GB was paged in during its decode, which would show the table being read from
SSD. No pressure request reached it: page-ins were 0.01 to 0.16 GB per request.
The pressure was real in other counters, with swap-ins up to 2.1 GB and the
server's sampled memory down from 15 to 23 GB to 1.2 to 4.2 GB. It did not show
up in the counter the rule named. One cell's decode ratio, 0.65, would sit between
the two thresholds, and by the rule it is not a result. Source:
[`ple-memory-pressure.md`](../research-threads/qwen4-mac/ple-memory-pressure.md),
`research-threads/qwen4-mac/data/raw/ple-pressure/`.

The mistake was in the validity check, not the arms. Before a rerun can answer the
question, it needs a new predeclaration that names which counter shows the table
being read.


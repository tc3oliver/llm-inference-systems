# Is oQ4e as good as oQ4h-hc8 on task quality, on the same build?

Written 2026-12-08, **before any request of the run was sent**. Follows [`oqh-vs-oqe-staged-build.md`](oqh-vs-oqe-staged-build.md),
where oQ4e decodes as fast or faster than oQ4h-hc8 on the staged production build (MTP off: 3.9% to 4.3% faster; MTP depth 1: 2.9% faster at 1K, 6.9% at 8K).
Speed therefore favours oQ4e or does not separate the two, so the question that decides which one is served is whether oQ4e gives up
quality. This note asks it on one build, in one session, with both arms matched in time.

## Question

On tools, GSM8K, vision and long-context tool use, is oQ4e **not worse** than oQ4h-hc8 by the gates below?

## Existing data (context only; none of it is graded here)

Earlier scores of the two checkpoints exist but come from different sessions and builds, so they are not a matched pair
([`data/README.md`](data/README.md), `quality/`):

| task | oQ4e | oQ4h-hc8 | build / session |
|---|---:|---:|---|
| tools, n=200 | 0.955 | 0.950 | oQ4e on one oMLX build, oQ4h-hc8 on oMLX 46a31ded, separate sessions |
| GSM8K, n=200 | 0.970 | 0.970 | same |
| vision, n=60 | 0.750 | 0.733 | oQ4e on one build, oQ4h-hc8 on 46a31ded |
| KL, 32,704 positions | 0.03075 | 0.02820 | one cache, separate runs; oQ4h-hc8 is closer to BF16 |

`tools_long` has no oQ4e score on file; the oQ4h-hc8 score from an earlier session is 0.97 (100 scored turns). These rows motivate the
question; the verdict below uses only the new run.

## Arms and run

| | |
|---|---|
| Arms | `Qwen4-35B-A3B-oQ4h-hc8-mtp` (control, as served now) and `Qwen4-35B-A3B-oQ4e-mtp` |
| Server | the staged production build's source, oMLX `9722db09`, from a read-only copy, on its own interpreter and compiled kernels; research port and state, never the production service |
| Settings | the speed pair's: remote code trusted, MTP off, SpecPrefill off, PLE offload off, table resident. Both arms identical. MTP is off so that the arms are scored on the model rather than on drafts (greedy MTP output matches MTP-off) |
| Decoding | greedy, `--no-thinking`, `--seed 0`, 2,048 max tokens (the `evals` default) |
| Tasks | `evals.run --tasks tools --n 200`; `--tasks gsm8k --n 200`; `--tasks vision --n 60`; `--tasks tools_long --n 25 --needle-lengths 32768` (100 scored turns per arm) |
| Session | one GPU job. Order within each task alternates: tools hc8 first, GSM8K oQ4e first, vision hc8 first, tools_long oQ4e first. Each arm is started fresh as many times as that order requires |
| KL | `tools.quant_kl score` of both checkpoints against the cached BF16 reference (32,704 positions), the same cache as the existing rows; reported as measured, **no gate** |
| Records | `record_output` is off; no completion text is kept; unmeasured values are null |

## Gates (graded on the numbers; none changed after they are read)

oQ4e is **not worse** than oQ4h-hc8 on a task if:

1. **tools:** oQ4e's score is at least the lower bound of oQ4h-hc8's Wilson 95% interval for the same task.
2. **GSM8K:** the same rule.
3. **vision:** the same rule.
4. **tools_long:** oQ4e's score is at least oQ4h-hc8's minus 0.05, **and** its share of scored turns with no parsable call is at most
   oQ4h-hc8's plus 0.03. If oQ4h-hc8 scores under 0.70 the gate is uninformative, not passed (the rule used by the earlier long-context gates).

**Verdict:** "oQ4e not worse" if all four pass. Otherwise the verdict names the failed gates and says oQ4e is not shown to be equal there.
A failure of one gate is reported as a quality trade, not hidden by the others.

## Resolution limits

- A pass means oQ4e's score is not below the interval the control's score leaves open; it does **not** show the two are equal.
- Differences under about 5 points at n=200 and about 15 points at vision n=60 cannot be resolved. tools_long has 100 turns from 25 conversations, so one case is four turns.
- One seed, one prompt set per task, greedy decoding, MTP off, a synthetic image task and synthetic tool schemas. The result says nothing about other prompts, thinking mode, MTP-on output, or other builds.
- The KL is a lower bound on full-vocabulary KL (top 64 plus a tail bucket), with no interval; the earlier table study moved 0.0009 between two nominally equivalent builds.
- The two tasks that share a server start are not independent of order or of anything that drifts in time inside it; alternating the order is the control for that.

## Not claimed

That oQ4e should replace oQ4h-hc8 in production, or that it is cheaper to serve: that follows from this note and the speed pair together
with a release decision that is not made here.

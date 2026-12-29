# Qwen4: ideas from mlx.fast, screened offline

Status: closed 2026-12-23. The one extension taken to a model, a head-gated short copy, missed its
kill criterion and is not adopted. [CLASSIFICATION.md](CLASSIFICATION.md) has the decision per technique.

## Question

Is it worth implementing mlx.fast's context-copy extensions (short match,
realign and resume after an edit, repeated omission; MIT) on top of the oMLX
copy rule (Apache-2.0)? Decided with a CPU replay: no GPU, no model inference.

## Predeclaration (written before the first run)

- **Metric:** modeled cycle cost, where a cycle whose copy needs a 16-row
  window costs 1/0.55 of an 8-row one and every other cycle costs 1, at 2.2
  tokens per MTP cycle. Plain cycle counts are reported beside it.
- **Kill criterion:** if the best variant reduces modeled cost by less than 5%
  against the current rule, the extensions are not implemented. The oracle is
  a bound, not a variant.
- **Sensitivity:** 1.8 and 2.8 tokens per MTP cycle.
- **Optimism:** wherever an extension consults the MTP head, the head is
  assumed to know the true next token. Those rows are upper bounds.

## Method

`scripts/copy_replay.py` replays (context, output) pairs under greedy
verification. A copy cycle emits the matching prefix plus one token; an MTP
cycle emits the flag's average. The corpus is a seeded sample of assistant
turns from local coding-agent sessions. It is private: only aggregate counts
leave the machine, so the corpus cannot be reproduced from this repository.
Tool calls are rendered in the model's own XML parameter form; JSON is a
sensitivity row.

| variant | what it adds, and how it is modeled |
| --- | --- |
| `current` | the served oMLX rule, imported unchanged |
| `short_gated` | copy after a 6-token match, 7 tokens, only when the head agrees (perfect head: upper bound) |
| `short_ungated` | the same without the head, paused 16 rounds after 2 misses |
| `realign` | after an edit break, the true next token picks the resume point; the copy then follows that alignment until the next break, with no confirmation wait (upper bound) |
| `omission` | on a verbatim run of 64+, one 2 to 16 token skip inside the draft, placed with knowledge of the output (upper bound) |
| `all` | `short_gated`, `realign` and `omission` |
| `oracle` | copies whenever any earlier occurrence beats an MTP cycle |
| `no_copy` | MTP only |

Not modeled: drafter time saved by a copy cycle, the system prompt and tool
definitions (absent from the transcripts), sampling.

## Result

450 turns from 26 projects, 126,469 output tokens, tool calls as XML
([data](data/README.md)). These are from the rerun after a tokenizer-cache fix in the script; the local
transcripts had grown in between, so the sample differs from the first run. The verdict is unchanged; one
sensitivity cell, `realign` at 1.8, moved from 5.2 to 4.8. Modeled cost saved against `current`, percent:

| variant | 1.8 | 2.2 | 2.8 | 2.2, JSON | copy cycles at 2.2 | accept at 2.2 |
| --- | --- | --- | --- | --- | --- | --- |
| `no_copy` | -17.4 | -15.6 | -12.7 | -13.5 | 0% | - |
| `current` | 0 | 0 | 0 | 0 | 9.1% | 68.6% |
| `short_gated` | 10.9 | 8.8 | 6.8 | 7.5 | 16.7% | 66.2% |
| `short_ungated` | 9.5 | 7.0 | 4.7 | 6.0 | 18.5% | 57.7% |
| `realign` | 4.8 | 3.8 | 2.8 | 2.7 | 13.3% | 62.7% |
| `omission` | 0.0 | 0.0 | 0.0 | 0.0 | 9.1% | 68.7% |
| `all` | 13.6 | 11.1 | 8.4 | 9.3 | 20.0% | 62.9% |
| `oracle` (bound) | 48.9 | 40.7 | 31.7 | 39.0 | 57.0% | 100% |

- **Derived:** `all` saves 11.1% of modeled cost (11.3% of cycles), above the
  5% line. It contains upper bounds.
- **Derived:** the short match carries most of it. `realign` alone is under the
  line at 2.2 even as an upper bound, and `omission` saves nothing to speak of.
- **Against production:** the served runtime's counters showed 99,529 of
  143,888 copy drafts accepted (69.2%) with copy in 2.9% of cycles
  ([data/production-traffic.csv](data/production-traffic.csv)). The replay of
  `current` accepts 68.6%, 0.6 points lower, but copies in 9.1% of cycles, about
  three times as often.
- **Inferred:** production traffic includes output this corpus lacks
  (reasoning text, and whatever else the server was asked to do), which would
  explain the lower copy share. If savings shrink in proportion, `all` would
  save about 3.5% there, under the line. No control here isolates this.
- **Not established:** any speedup on the machine. An MTP cycle is a constant
  average here; on repeated text the head may do better than that average,
  which would shrink every row that adds copy cycles.

## On-model pair: predeclaration (written before the run)

One source tree, `OMLX_MTP_SHORT_COPY` off (a) and on (b), a fresh server per arm in ABBA order, greedy,
24 edit-style requests per arm built from this repository's files (`scripts/pair_client.py`, `scripts/pair.sh`).

- **Correctness:** every request's output hash in b equals a. A request whose two a runs already differ is
  reported and cannot grade b.
- **Kill criterion:** summed MTP stage time of b less than 3% below a, at equal output tokens: not adopted.

## On-model pair: result

`data/short-copy-pair.csv`, 4 arms, 24 requests each, on the production release's model and settings with the
server source replaced by a fork branch holding the change. The branch is not pushed; its whole diff
against the release commit `7850ee55` is [`scripts/short-copy.patch`](scripts/short-copy.patch) (oMLX, Apache-2.0).

| | off (a1, a2) | on (b1, b2) |
| --- | --- | --- |
| output tokens per arm | 14,400 | 14,400 |
| MTP cycles | 5,797 | 5,708 (-1.5%) |
| MTP stage time, s | 89.95, 94.47 | 90.97, 94.53 |
| short copy accepted / drafted | - | 438 / 762 in 110 cycles |

- **Measured:** all 24 outputs are identical across the four arms.
- **Measured:** mean stage time on is 0.6% above off, while the two off arms differ by 5% from each other:
  no difference is resolved, and the 3% reduction the rule asked for did not appear. Not adopted.
- **Derived:** the device wait added for the gate was 82 to 110 ms per arm, about 0.1% of stage time.
- **Inferred:** the replay's 8.8% assumed a constant MTP rate, and the head already drafts most of the text a
  short match would copy. No control isolates this.
- **Not established:** anything about sampled requests, concurrent requests, or an edit-resume rule on a model.

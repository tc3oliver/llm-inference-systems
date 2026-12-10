# Calibration, selection and final evaluation sets

**Status (2026-12-11): built and checked; the selection reference cache is built next, the final reference cache only after the candidate list is committed ([`quality-plan.md`](quality-plan.md)).**

Three non-overlapping sets of text for quantization work. The two references used so far (seed 0 and seed 1) have already been used to compare builds, and the oMLX calibration text is what the shipped imatrix was collected on, so none of them can be the final set. The final set below is new text from public datasets.

| Role | Sequences | Use | Scored with |
|---|---:|---|---|
| `calibration` | 1,000 (200 per category) | building imatrices and calibration-size studies; no reference cache is built from it | n/a |
| `selection` | 400 (80 per category) | ranking mixed-precision and build variants; scored as often as needed | `tools.quant_kl score --full-kl` |
| `final` | 750 (150 per category) | the one comparison that decides publication; scored once per checkpoint | the same, guarded by a ledger |

Every sequence is exactly 512 tokens of the BF16 model's tokenizer. Categories: **code**, **English prose**, **Traditional Chinese** (Taiwan Wikipedia text), **reasoning** (long chains of thought; the first 512 tokens), **tool calling** (function schemas plus a call exchange). Rendering is plain text with the source's own role labels; the chat template is not applied.

## Sources

Fetched at run time through the Hugging Face datasets-server rows API. Nothing is stored in the repository except the manifest ([`data/splits-v1-manifest.json`](data/splits-v1-manifest.json)): dataset id, configuration, revision, licence, the pages used per role, and one SHA-256 of the token ids per sequence, so a rebuild can be verified without any text being published.

| Category | Dataset (configuration) | Revision | Licence on the card |
|---|---|---|---|
| code | `ise-uiuc/Magicoder-OSS-Instruct-75K` | `5f839b1f36` | MIT |
| English | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `87f09149ef` | ODC-By |
| Traditional Chinese | `erhwenkuo/wikipedia-zhtw` (`20231001`) | `95887a7bdc` | CC-BY-SA-3.0 |
| reasoning | `open-thoughts/OpenThoughts-114k` | `bd093c3994` | Apache-2.0 |
| tool calling | `NousResearch/hermes-function-calling-v1` (`func_calling_singleturn`) | `dae3e1d28c` | Apache-2.0 |

Revisions are the dataset repository's head at fetch time (the rows API cannot pin one); the per-sequence hashes are the check that a rebuild read the same rows. A rebuild that fails the hashes is a different set and is a new version, not a repair.

## How disjointness is built and checked

1. **By construction.** A source's 100-row pages are shuffled with a fixed seed and dealt to the roles (page *i* to role *i* mod 3), so no row, and no neighbouring row of the same document run, belongs to two roles.
2. **By filtering.** Roles are built final first, then selection, then calibration. A candidate sequence is dropped if at least half of its 13-token windows occur in the earlier roles, in any earlier reference cache (all nine under `~/.cache/quant-kl`, including the seed 0 and seed 1 references and the training caches), or in any of the three oMLX calibration files (read at run time from the quantizer source, never copied). Dropped counts are in the manifest.
3. **By measurement.** `python -m tools.quant_kl.splits check` recomputes everything from the saved token files: exact duplicate sequences (token-hash), and per-sequence 13-gram containment against the other roles, against every reference cache and against the three oMLX calibration files. Its output is [`data/splits-v1-check.json`](data/splits-v1-check.json); it exits non-zero if any exact duplicate exists or any containment reaches 0.5.

**Result (Observed):** 0 exact duplicate sequences between any two roles, any reference cache or any oMLX calibration file; the maximum containment is 0 against every reference cache, 0.47 against the oMLX calibration (largest of the three files), and 0.49 between roles. **Every sequence with containment of 0.1 or more is a tool-calling sequence** (145 of 750 final sequences against the selection set, 146 against the larger oMLX calibration file); no code, English, Traditional Chinese or reasoning sequence reaches 0.1 against anything. The overlap is the shared tool-definition text that the dataset repeats across rows (the same function schemas), not shared conversations.

**Not established:** that the tool-calling category is free of shared schema text between roles; it is not, up to the threshold, and the threshold (0.5) was chosen before the check, not tuned to it. Disjointness of meaning is not claimed: the sources can contain near paraphrases the n-gram test cannot see, and the oMLX calibration may itself have been drawn from some of the same public web text. The test is exact duplicates and shared 13-token windows.

## Reproducing and using

```
# build (network; tokenizer only; no GPU)
python -m tools.quant_kl.splits build --tokenizer <BF16 dir> --out <dir> \
    --exclude-cache <each earlier reference cache dir> \
    --exclude-omlx-calibration <the calibration JSON files>
python -m tools.quant_kl.splits check --dir <dir> --tokenizer <BF16 dir> --exclude-cache ... --omlx-calibration ...

# the selection reference (streamed BF16; also stores the hidden states that make full-vocabulary KL exact)
python -m tools.quant_kl reference --source <BF16 dir> --tokens <dir>/selection.npz --save-hidden --out <cache dir>

# score a checkpoint
python -m tools.quant_kl score --cache <cache dir> --model <checkpoint dir> --source <BF16 dir> --full-kl \
    --out kl.jsonl --per-seq perseq.npz [--range lo:hi]
python -m tools.quant_kl merge shard1.npz shard2.npz --out perseq.npz --expect 750

# calibration text for an imatrix build, in the oMLX JSON shape (local file only)
python -m tools.quant_kl.splits calibration-json --tokenizer <BF16 dir> --dir <dir> --out calib.json --per-category 200
```

## Enforcement that the final set is scored once

See [`quality-plan.md`](quality-plan.md): the final cache is built only after the candidate list is committed, `score` refuses a `final` cache whose checkpoint and shard are in `data/splits-v1-final-ledger.jsonl`, and the ledger row is written only after a successful score. It is a guard against accident; the procedural half is that no other work line gets the final token file.

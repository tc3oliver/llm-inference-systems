# Release bundle (draft)

Nothing here is published. The card is rendered by the Mac thread's `make_card.py` with this template, so every number
comes from `data/` through that script:

    python3 ../../qwen4-mac/release/make_card.py --template card.md.tmpl --name Qwen4-35B-A3B-Uncensored-oQ4h-hc8-mtp \
      --variant oQ4h-hc8-mtp --model-dir <model dir> --base-model OpenUncensored/Qwen4-35B-A3B-Uncensored \
      --base-rev 0b86787a3396095bc19ab2746ac58040ee53cc01 --omlx-commit 546aa681 --omlx-tested "<commits>" --hadamard \
      --repo-id tc3oliver/Qwen4-35B-A3B-Uncensored-oQ4h-hc8-mtp --compare-name <comparison> --compare-dir <its dir> \
      --audience <hero.md> --notes <refusals-and-mtp.md> --evals ... (tools and vision summaries included) --kl ... --perf ... --out README.md

`--audience` is the short hero paragraph; `--notes` carries the refusal-rate and MTP-speed sections (written from the
results files, not by hand). A missing number renders as "not measured", and `upload.py` refuses a card that contains it.

`upload.py MODEL_DIR --readme README.md [--publish]` checks the model directory against its `SHA256SUMS`, uploads the
directory and the README, then compares the sha256 of every LFS file on the Hub and the blob id of every small file
with the local copy. Without `--publish` it only runs the checks.

## Rendering the uncensored card

    python3 render_card.py MODEL_DIR README.md [--stock-jsonl F.jsonl --stock-analysis F.json]  (names under ../data)

Every number is read from `../data`. Without `--stock-speed` the card carries a `[[SLOT ...]]` line and `upload.py` refuses it.

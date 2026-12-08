# Which of oQ4h-hc8 and oQ4e decodes faster on the staged production build, with MTP on and off?

Written 2026-12-08, before any run of this experiment.

## Question

The production candidate is oQ4h-hc8 (MTP depth 1). oQ4e is the other published 4-bit checkpoint of the same
model. Earlier pairs of the two (`data/raw/pair-oq4h/`, `data/raw/fusion-control/`) ran on other builds. This pair runs
both on one build, the staged production source at `9722db09` (upstream `546aa681` plus #5998), in one session,
with the arm order rotated, so the decode and prefill difference between the checkpoints can be read without a build
change in between. It is a speed pair only: quality (KL against BF16) is in `data/quality/` and is not re-measured.

## Arms and design

`tools.optkit.compare`, baseline oQ4h-hc8, candidate oQ4e. Three rounds; each round runs both arms, each on its own
fresh server start, the arm order rotated left by one each round (hc8, e; e, hc8; hc8, e). Per arm and round: code
prompts of 1,024 and 8,192 tokens, 256 output tokens, cold cache before every request, one uncounted warm-up of the
same prompt, thinking off, greedy. First MTP off, then `mtp_fixed_depth: 1` (one model reload), the order production
uses for depth 1. Table resident (`qwen4_ple_ssd_offload` false), SpecPrefill off, `trust_remote_code` true. The server
is the production release's own interpreter and compiled kernels run from a read-only copy of its source on the research
port, with research state; nothing under the release or its LaunchAgent is touched. MTP acceptance comes from the
server log.

## Metrics and reading rule

Primary: decode tok/s, per cell (MTP off or depth 1, 1K or 8K prompt). For each cell the ratio r is the median of the
three rounds for oQ4e over the median for oQ4h-hc8; the per-round ratios r_i pair the two arms of the same round.

- **oQ4e faster** in a cell if r is at least 1.03 and all three r_i are above 1.
- **oQ4h-hc8 faster** if r is at most 1/1.03 and all three r_i are below 1.
- **No difference at 3%** otherwise.
- **Noisy**: any cell where an arm's three rounds spread more than 3% around their median. A verdict there needs the
  worst round of the faster arm to beat the best round of the other by 3%; otherwise the cell is "not resolved".
- MTP depth 1 depends on draft acceptance, which varies about 20% between runs, so the pairing and the three-of-three
  rule matter most for those cells. Acceptance is reported per arm and round next to the speeds, and a depth-1 verdict
  is read with it: a speed gap that follows a gap in acceptance is reported as that.
- **Production relevance:** the two depth-1 cells are the ones that bear on the choice; the MTP-off cells are context.
  If the two depth-1 cells disagree the result is "mixed" and is reported as such.

Secondary, same rule: prefill speed (prompt tokens over prefill time) and TTFT per cell. Stored bytes are reported.
Peak RSS is not read: for MTP-off rows the sampler read 1.5 to 6 GB on this server (`data/README.md`), a known
artefact.

## Validity

Every row must carry server git sha `9722db09` and the settings above in its record; a row that does not is dropped and
named. A round that fails to complete leaves its cells null, never zero. The run is invalid if the server of either arm
starts with a different source (the sha check) or if a depth-1 cell has no MTP acceptance record for both arms.

## Not established by this run

Quality or long-context behaviour of either checkpoint; anything on a build other than this one; any prompt length
beyond 8K; concurrency; the cause of any difference found (a checkpoint's quantization layout and the fused kernels it
can use are both candidates, and this design does not separate them).

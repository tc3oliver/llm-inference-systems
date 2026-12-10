# DFlash2 on the Qwen4-35B-A3B-Uncensored checkpoints: results

Predeclaration: `dflash-plan.md`. Data: `data/dflash-*` (see `data/README.md`). One Apple M4 Max with 64 GB; oMLX v0.8.6rc1 and upstream main
`a0d4cc78`; draft `RadixArk/Qwen4-35B-A3B-Dflash2` at `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, block 4. Greedy, thinking off.

## Correctness

- **Measured** (our oQ4e, official oQ4e, v0.8.6rc1; our oQ4e again on main): single-request DFlash output is token-identical to autoregressive output on every
  pair tried: 25 prompts per run (code, prose, Traditional Chinese, tool JSON, tool calls with equal calls, stop string, image) and the 8K and 32K prompts, 74
  sequential pairs in total (our oQ4e on rc1: 25 + 2 long; official oQ4e on rc1: 22; our oQ4e on main: 25), with the autoregressive repeat also identical. One pair per prompt shows the divergence rate is not large; it does not bound it.
- Reproducibility: the prompts are reproducible from the seed (`scripts/dflash_run.py check --subset basic --seed 1200`, code kind, 1024-token prompt, 256 new
  tokens). The divergence does not recur on every run: per-run counts for DFlash on hc8 were 5 of 27 (`dflash-check-rc1-oQ4h-hc8.jsonl`) and 4 of 20
  (`dflash-check-rc1-oQ4h-hc8-vs-mtp.jsonl`), code prompts 0, 1, 2 in both, tool JSON 3 and the 32K prompt only in the first, code 3 only in the second.
- **Measured** (our oQ4h-hc8, v0.8.6rc1): DFlash diverged from autoregressive on 5 of 27 prompts in one run (including the 32K prompt) and on 4 of 20 in another
  (the sets differ). MTP depth 1, 2, 3 diverged on 2 of the same 20, at the same positions as DFlash on two code prompts. AR top-2 gaps at the divergences were 0.0 to 0.5
  nats. By the predeclared rule (gap above 0.05) three of them are defect candidates; **Inferred**: the multi-row verify path differs from one-row decode in
  arithmetic on the oQh format, which MTP shares; no control isolated it. It was not seen on either e-format build.
- **Measured** (our oQ4e): batching alone moves autoregressive output (solo against 2- and 4-wide runs, and two repeats of the same 4-wide run, diverge with gaps
  up to 0.5); DFlash divergences under concurrency had gaps up to 0.25, inside that spread. Row-exact verification is armed for one row only (read from source).
  Not established: that DFlash is exact under concurrent requests.
- Not tested: sampling (temperature above 0). The source keeps draft log-probabilities for stochastic acceptance, i.e. a distribution-preserving design.

## Acceptance (accepted over drafted, tokens per step)

Code 0.75 / 2.9 to 3.1, tool JSON 0.85 / 3.0, prose 0.58 / 1.9, Traditional Chinese 0.33 / 1.4. **Measured**: the official oQ4e gives the same figures within one
point on the same prompts (code 0.752 against 0.753, zh-TW 0.332 against 0.335), so the layer 8 to 33 edit costs no acceptance that this check can see. The two
builds also differ in publisher and calibration, so the comparison is not a clean test of the edit alone. Main's narrowed vocabulary scoring changed nothing visible
(zh-TW 0.34 on main against 0.335 on rc1; other commits differ too). **Derived** by running the source's own segmentation on this tokenizer: Qwen4's head splits
into a Latin range (rows 0 to 95,743), a CJK range (95,744 to 148,287, 95% of CJK tokens) and scattered groups; Traditional and Simplified Chinese share the CJK
script, so the narrowing treats them alike.

## Speed screen (16 prompts per cell, screening only)

Geometric-mean decode speed against autoregressive on the same prompt, all four kinds; the interval is a bootstrap over the 16 prompts.

| runtime, build | MTP 1 | MTP 2 | MTP 3 | DFlash2 | DFlash2 over MTP 2 | over MTP 3 |
|---|---|---|---|---|---|---|
| rc1, oQ4e | 1.17 | 1.22 | 1.20 | 1.24 | 1.02 (0.99 to 1.04) | 1.04 (1.01 to 1.07) |
| rc1, oQ4h-hc8 | 1.20 | 1.27 | 1.29 | 1.29 | 1.01 (0.97 to 1.05) | 1.00 (0.98 to 1.02) |
| main, oQ4e | 1.16 | 1.20 | 1.19 | 1.27 | 1.06 (1.03 to 1.10) | 1.07 (1.04 to 1.10) |

- **Measured**: DFlash2 is about as fast as MTP at depth 2 or 3 on these prompts, and 6 to 7% faster on main for the oQ4e; no run shows a large gain. On Traditional
  Chinese every speculative mode is no faster than autoregressive (DFlash 0.90 to 0.92, MTP 2 0.93, MTP 3 0.82 to 0.90, MTP 1 about 1.0); the gain comes from
  code and tool JSON (DFlash 1.5 to 1.66).
- A comparison across versions (rc1 against main, or against the 0.8.5 figure quoted in the release notes) is not a matched pair; the table compares arms only inside
  one runtime. The release note's "44% faster" is a cross-version claim and is not tested here.
- Memory: `footprint` prints whole GB: oQ4e 34 (autoregressive), 35 (MTP 2), 34 to 35 (DFlash); hc8 34, 34, 35. The draft file is 0.79 GB. The screen cannot resolve
  the draft's memory below 1 GB. Draft and verify milliseconds per step are in the summaries; the server's `mtp` timing field is far smaller for DFlash (0.16 ms)
  than for MTP (1 ms), and is not read here as the draft's true cost since the draft work may be launched lazily.
- Not measured: concurrent throughput, long-context decode, sampling, the oQ4h-hc8 on main, a draft tuned to this checkpoint.

## What this means for the card

The draft can be recommended as optional, on e-format builds, for code and tool-calling work, with the note that it is token-identical for single requests there but
not verified under concurrency or on the oQh format, and that it adds nothing for Traditional Chinese. The data does not show DFlash beating MTP depth 2 or 3 by a
margin that would justify tuning the quantization for it.

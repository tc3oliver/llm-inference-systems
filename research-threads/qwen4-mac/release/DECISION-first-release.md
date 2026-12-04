# First Hugging Face release: predeclared decision rule

Written 2026-12-04, before any candidate was built or measured.

## Candidate

Qwen/Qwen4-35B-A3B (revision `849378c8db0d4537b7c6731738147378729d8920`),
quantized with oMLX oQ at commit `46a31ded`, level oQ3.5, MTP preserved,
vision kept. Two arms from the same imatrix and bit plan:

- **oQ3.5e**: affine, loads in oMLX and (once their Qwen4-MoE support lands) mlx-vlm / mlx-lm.
- **oQ3.5h**: Hadamard-rotated routed experts, oMLX only.

Target tiers (Derived in `../../qwen4-mac-hf-release-survey.md`, not yet measured):
32 GB Mac with `qwen4_ple_ssd_offload`, 48 GB Mac with the table resident.

## Comparison set, same prompts, same session

BF16 reference (streamed, `tools/quant_kl`), and
`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`1818a053`) as the incumbent.
`mlx-community/Qwen4-35B-A3B-oQ3e-mtp` if time allows.

## Rule

1. **h vs e.** Ship oQ3.5h only if its mean KL vs BF16 is at least **10% lower**
   than oQ3.5e's on the pooled KL set *and* lower in every text category.
   Otherwise ship oQ3.5e (broader runtime compatibility wins a tie).
2. **Quality floor.** The shipped arm's GSM8K, HumanEval+ and tool-call scores
   (greedy, thinking off, same n) must each fall within the Wilson 95% interval
   of oQ4e's or above it. If not, do not publish; record the result.
3. **Function.** Loads and generates in oMLX at `46a31ded` with MTP on and off,
   with PLE offload on and off; tool call parsed; image input answers.
4. **Memory.** Measured peak memory with offload on is reported on the card; the
   32 GB claim is made only if it is at most 75% of 32 GB at 32K context, and the
   card states the context it was measured at.
5. Numbers on the card come only from the runs recorded under
   `research-threads/qwen4-mac/data/`.

Any change to this rule after measurement starts is recorded below with its
reason, not edited in place.

## Changes

**2026-12-04, before any HC8 arm was built or measured.** The first oQ3.5e
build left 115 of 240 decoder hyper-connection (HC) projections at 3-bit,
because oQ's always-on ladder raises them only while budget remains, and the
fused HC kernels require 4/5/6/8-bit with group 32/64. The server log says the
fused kernels were not used for that model (Observed); the incumbent oQ4e
keeps every HC projection at 8-bit/g64. HC is 0.625% of the checkpoint's
parameters, so an 8-bit/g64 floor costs about +0.2 GB (Derived). Two arms are
added, built from the same imatrix and sensitivity map: **oQ3.5e-hc8** and
**oQ3.5h-hc8**. The rule above applies unchanged across the four arms: e vs h
is decided within each HC setting, and an HC8 arm replaces its non-HC8 twin
only if its mean KL is lower and its task scores are no worse (within the
Wilson 95% interval). Measured so far, before this change: oQ3.5e mean KL
0.0764 vs oQ4e 0.0308 (top-64 + tail bound, same 32,704 positions).

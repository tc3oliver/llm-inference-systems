# Can training-free low-rank error compensation recover what oQ4e loses, at 1% of the bytes?

Written 2026-12-07, before the CPU stage ran. Task T29. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

[`lora-recovery.md`](lora-recovery.md) closed trained adapters on paper. This file asks whether recovery that needs
no training can work: low-rank factors fitted in closed form to the quantization error (EoRA, QERA and similar).
It also checks a zero-byte variant that keeps the format.

## What the checkpoint says first (Observed, `config.json` of the published oQ4e)

In oQ4e every trunk tensor is 8-bit: the GDN projections, attention, shared expert and hyper-connections. `lm_head`
is 6-bit with group 64. The routed experts are 4-bit with group 64, and the PLE table is 4-bit with group 32. The trunk's
quantization error is therefore at the 8-bit level, and the 4-bit error sits in the experts and the table. A
"trunk-only" compensation would correct the smallest errors in the model. So the POC includes the experts (one extra
dense matmul per active expert, rank r) and `lm_head`, and treats the trunk as a control.

## Method (`scripts/error_compensation.py`, CPU, real tensors)

Per tensor W: the BF16 reference minus the dequantized oQ4e tensor gives the error E. Weighting: the oQ imatrix
cache gives each linear input channel's mean squared activation, per expert for the routed experts, and
D = diag(sqrt(mean x²)). The weighted error energy is ||E D||², which is the expected squared output error if input
channels are uncorrelated. `lm_head` has no imatrix entry and is weighted uniformly. Experts with zero calibration count
are excluded and counted.

- **Low-rank arm.** The best rank-r correction under the diagonal weighting is the truncated SVD of E D, mapped back
  through D⁻¹. The captured energy at rank r is the sum of the top r squared singular values. One rank costs
  (out + in) × 2 bytes (fp16 factors).
- **+bits arm (the allocator alternative).** Requantizing a tensor at its current bits plus one costs n/8 bytes for n
  weights. Its gain is the drop in weighted error, measured by round-to-nearest at the higher width against the
  actual oQ4e error. This favours the low-rank arm, because oQ4e's own optimiser would do better than round-to-nearest
  at 5 bits. 8-bit tensors have no +bits option. `lm_head` goes from 6 to 8 bits (n/4 bytes).
- **Allocation.** Both arms share the budget B = 1% of the stored bytes of the sampled tensors. Each is filled
  greedily by gain per byte. This is optimal for the low-rank arm, whose per-tensor curves are concave, and the
  standard knapsack approximation for the +bits arm.
- **Zero-byte arm (format kept).** Keep the oQ4e integer codes, refit each group's scale and bias by weighted least
  squares under D, and round them to bf16. Its gain is the drop in weighted error.

Sample: decoder layers 3 (full attention), 20 (GDN) and 38 (GDN). Each contributes all 256 experts × gate, up and down
plus every quantized trunk linear in the layer. `lm_head` is added.

## Predeclared rule (from the task statement)

- **Kill the low-rank line** if it captures less than 20% of the sample's weighted error energy at 1% of bytes, or if
  the +bits arm at the same bytes removes more.
- The zero-byte arm is positive if it removes at least 5% of the weighted error energy, and closed otherwise.

## Not covered by this design

Full-covariance weighting (EoRA proper, with activation correlations) needs a calibration forward pass to collect
X^T X per layer. This stage uses the diagonal only. Output KL and speed are measured only if an arm survives.

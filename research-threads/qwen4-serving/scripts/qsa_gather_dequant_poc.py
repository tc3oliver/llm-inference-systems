"""Fused gather + affine dequant of K and V rows for batch-one QSA decode (POC)."""
import mlx.core as mx

_SRC = """
    uint w = thread_position_in_grid.x;
    uint s = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    const int PACK = 32 / BITS;
    const int WPG = 64 / PACK;               // uint32 words per quant group
    uint tok = (uint)idx[s];
    uint g = w / WPG;
    uint out_base = ((h * S) + s) * D + w * PACK;
    {
        long wi = (long)h * kw_strides[1] + (long)tok * kw_strides[2] + (long)w * kw_strides[3];
        long gi = (long)h * ks_strides[1] + (long)tok * ks_strides[2] + (long)g * ks_strides[3];
        long bi = (long)h * kb_strides[1] + (long)tok * kb_strides[2] + (long)g * kb_strides[3];
        uint word = kw[wi]; float sc = (float)ks[gi]; float bs = (float)kb[bi];
        for (int j = 0; j < PACK; j++) ko[out_base + j] = (T)(sc * (float)((word >> (j * BITS)) & ((1u << BITS) - 1)) + bs);
    }
    {
        long wi = (long)h * vw_strides[1] + (long)tok * vw_strides[2] + (long)w * vw_strides[3];
        long gi = (long)h * vs_strides[1] + (long)tok * vs_strides[2] + (long)g * vs_strides[3];
        long bi = (long)h * vb_strides[1] + (long)tok * vb_strides[2] + (long)g * vb_strides[3];
        uint word = vw[wi]; float sc = (float)vs[gi]; float bs = (float)vb[bi];
        for (int j = 0; j < PACK; j++) vo[out_base + j] = (T)(sc * (float)((word >> (j * BITS)) & ((1u << BITS) - 1)) + bs);
    }
"""
_K = mx.fast.metal_kernel(name="qsa_gather_dequant_kv",
    input_names=["kw", "ks", "kb", "vw", "vs", "vb", "idx"], output_names=["ko", "vo"],
    source=_SRC, ensure_row_contiguous=False)


def gather_dequant_kv(keys, values, tokens, bits, dtype, D=256):
    """keys/values: (w, scales, biases) of shape (1,H,N,*); tokens: (1,S) int32 -> two (1,H,S,D) arrays."""
    H = keys[0].shape[1]; S = tokens.shape[-1]; pack = 32 // bits
    ko, vo = _K(inputs=[*keys, *values, tokens.reshape(-1).astype(mx.int32)],
        template=[("BITS", bits), ("D", D), ("S", S), ("T", dtype)],
        grid=(D // pack, S, H), threadgroup=(D // pack, 1, 1) if D // pack <= 256 else (256, 1, 1),
        output_shapes=[(1, H, S, D)] * 2, output_dtypes=[dtype] * 2)
    return ko, vo

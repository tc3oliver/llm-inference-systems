"""Tiny randomly initialised Qwen4 model with the real layer types, for fast tests.

Same structure as Qwen4-35B-A3B (GDN and QSA layers in a 3:1 pattern, HC with 4
streams, one PLE layer, MoE with shared expert, optional MTP head), small
dimensions, 8-bit group-size-32 affine quantization of linears and experts so
the quantized fused paths have something to be eligible for. Weights are random:
nothing about output quality or real-model speed follows from this model.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def build(layers: int = 4, hidden: int = 128, with_mtp: bool = False, quantize: bool = True,
          budget: int = 64, seed: int = 0):
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.models.qwen4_exp.language import LanguageModel, Qwen4ExpMTPModule

    mx.random.seed(seed)
    types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(layers)]
    head = 32
    text = qwen4_exp.TextConfig(
        model_type="qwen4_moe_text", hidden_size=hidden, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=head,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4, num_experts=8,
        num_experts_per_tok=2, shared_expert_intermediate_size=32, moe_intermediate_size=32,
        rms_norm_eps=1e-6, vocab_size=256, max_position_embeddings=8192, hc_count=4,
        hc_lowrank=64, layer_types=types, ple_layer_ids=[2], ple_embed_dim=hidden,
        ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101,
        make_ngram_vocab_size_divisible_by=4, split_ngram_parts=4, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=budget,
        indexer_compress_ratio=4, eos_token_id=1,
        rope_parameters={"type": "default", "mrope_section": [4, 6, 6], "rope_theta": 10000,
                         "partial_rotary_factor": 0.5},
        mtp={"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1,
             "rope_theta": 10000},
    )
    vision = qwen4_exp.VisionConfig(
        model_type="qwen4_exp", depth=1, hidden_size=32, intermediate_size=64,
        out_hidden_size=hidden, num_heads=4, patch_size=14, in_channels=3,
        spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16,
        deepstack_visual_indexes=[])
    cfg = qwen4_exp.ModelConfig(
        text_config=text, vision_config=vision, model_type="qwen4_moe", image_token_id=60,
        video_token_id=61, vision_start_token_id=58, vision_end_token_id=59, vocab_size=256)
    lm = LanguageModel(cfg.text_config, cfg)
    if with_mtp:
        lm.mtp = Qwen4ExpMTPModule(cfg.text_config)
    if quantize:
        # Router stays BF16 like the real checkpoint. nn.quantize does not reach the
        # MTP head through the language model, so quantize it on its own.
        def pred(p, m):
            return (hasattr(m, "to_quantized") and getattr(m, "weight", None) is not None
                    and m.weight.shape[-1] % 32 == 0 and not p.endswith("mlp.gate"))

        for root in (lm, getattr(lm, "mtp", None)):
            if root is not None:
                nn.quantize(root, group_size=32, bits=8, class_predicate=pred)
    # BF16 like the checkpoint: the fused HC kernels require scales in the norm dtype.
    lm.apply(lambda a: a.astype(mx.bfloat16) if mx.issubdtype(a.dtype, mx.floating) else a)
    mx.eval(lm.parameters())
    return lm, cfg

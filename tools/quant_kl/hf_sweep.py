"""One-component fake-quantization sweep on the transformers model, exact full-vocab KL.

Runs inside the vLLM ROCm image with transformers >= 5.26 on PYTHONPATH (transformers
brings its own qwen4_moe; vLLM's C++ extensions are not used). The FP8 checkpoint is
loaded dequantized to BF16; that model is the reference. Each arm replaces the weights
of one component with a fake-quantized copy, scores the same token ids, and restores
the original. KL(ref || arm) is over the whole vocabulary, per position, so there is no
top-k approximation. Token ids come from a reference.npz written by `vllm-reference`.

    python -m tools.quant_kl.hf_sweep --model DIR --cache DIR --out DIR --arms a,b --tag gpu0
"""

import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import fakequant as fq
from . import kl

BLOCK, CHAN = fq.block_fp8, fq.channel_fp8
GDN = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
QSA = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj")
SHARED = ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj")
HC = ("attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.input_mix_weight_up",
      "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up")
EXPERTS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
PLE = ("ple.ple_embedding.ngram_embedding.weight",)
LM = ("lm_head",)

# arm -> (component, [(suffix tuple, function)], option text, bits per parameter written, bits of the base)
ARMS = {
    "identity": ("none", [], "unchanged (determinism control)", None, None),
    "noise-gdn": ("gdn", [(GDN, fq.rel_noise)], "control: relative noise 2^-9 on the GDN projections", None, None),
    "noise-gdn-2^-12": ("gdn", [(GDN, functools.partial(fq.rel_noise, rel=2.0**-12))], "control: relative noise 2^-12 on the GDN projections", None, None),
    "noise-gdn-2^-16": ("gdn", [(GDN, functools.partial(fq.rel_noise, rel=2.0**-16))], "control: relative noise 2^-16 on the GDN projections", None, None),
    "noise-qsa": ("attention", [(QSA, fq.rel_noise)], "control: relative noise 2^-9 on q/k/v/o + indexer", None, None),
    "noise-experts": ("routed_experts", [(EXPERTS, fq.rel_noise)], "control: relative noise 2^-9 on the routed experts", None, None),
    "gdn-block-fp8": ("gdn", [(GDN, BLOCK)], "block-FP8 128x128", 8.0 + 32 / 16384, 16.0),
    "gdn-chan-fp8": ("gdn", [(GDN, CHAN)], "per-channel FP8", 8.0, 16.0),
    "qsa-block-fp8": ("attention", [(QSA, BLOCK)], "block-FP8 128x128 (q/k/v/o + indexer)", 8.0 + 32 / 16384, 16.0),
    "qsa-chan-fp8": ("attention", [(QSA, CHAN)], "per-channel FP8 (q/k/v/o + indexer)", 8.0, 16.0),
    "shared-block-fp8": ("shared_expert", [(SHARED, BLOCK)], "block-FP8 128x128", 8.0 + 32 / 16384, 16.0),
    "shared-chan-fp8": ("shared_expert", [(SHARED, CHAN)], "per-channel FP8", 8.0, 16.0),
    "hc-block-fp8": ("hc", [(HC, BLOCK)], "block-FP8 128x128 (input-mix projections)", 8.0 + 32 / 16384, 16.0),
    "lmhead-block-fp8": ("lm_head", [(LM, BLOCK)], "block-FP8 128x128", 8.0 + 32 / 16384, 16.0),
    "lmhead-chan-fp8": ("lm_head", [(LM, CHAN)], "per-channel FP8", 8.0, 16.0),
    "trunkA-block-fp8": ("trunkA", [(GDN + QSA + SHARED, BLOCK)], "GDN + QSA + shared expert block-FP8", 8.0 + 32 / 16384, 16.0),
    "trunkA-chan-fp8": ("trunkA", [(GDN + QSA + SHARED, CHAN)], "GDN + QSA + shared expert per-channel FP8", 8.0, 16.0),
    "trunkB-block-fp8": ("trunkB", [(GDN + QSA + SHARED + LM, BLOCK)], "trunkA set + lm_head block-FP8", 8.0 + 32 / 16384, 16.0),
    "experts-int4-g32": ("routed_experts", [(EXPERTS, fq.int4_group)], "INT4 g32 RTN asymmetric", 5.0, 8.0),
    "experts-mxfp4": ("routed_experts", [(EXPERTS, fq.mxfp4)], "MXFP4 emulated (E2M1, E8M0 scale per 32)", 4.25, 8.0),
    "ple-int4-g32": ("ple", [(PLE, fq.int4_group)], "table INT4 g32 RTN asymmetric", 5.0, 8.0),
    "ple-fp8-row": ("ple", [(PLE, CHAN)], "table FP8 with one scale per 128-wide row", 8.0 + 0.25, 8.0),
}


def targets(model, suffixes):
    for name, p in model.named_parameters():
        base = name.removesuffix(".weight")
        if any(base.endswith(s) or name.endswith(s) for s in suffixes):
            yield name, p


@torch.no_grad()
def apply_arm(model, spec):
    saved = {}
    for suffixes, fn in spec:
        for name, p in targets(model, suffixes):
            saved[name] = p.detach().to("cpu", copy=True)
            if p.dim() == 2 and p.shape[0] > 8_000_000:  # PLE table: quantize in row chunks
                for i in range(0, p.shape[0], 4_000_000):
                    p[i : i + 4_000_000] = fn(p[i : i + 4_000_000])
            elif p.dim() == 3:  # fused experts [E, N, K]: one expert slab at a time
                for e in range(p.shape[0]):
                    p[e] = fn(p[e])
            else:
                p.copy_(fn(p))
    return saved


@torch.no_grad()
def restore(model, saved):
    params = dict(model.named_parameters())
    for name, t in saved.items():
        params[name].copy_(t.to(params[name].device))


@torch.no_grad()
def logp(model, ids):
    return torch.log_softmax(model(input_ids=ids[None]).logits[0, :-1].float(), dim=-1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True, help="dir with reference.npz (token ids and categories)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", required=True, help="comma list of: " + ", ".join(ARMS))
    ap.add_argument("--tag", default="run")
    ap.add_argument("--n-seq", type=int, default=64)
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, FineGrainedFP8Config

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, use_kernels=False, device_map={"": 0},
        quantization_config=FineGrainedFP8Config(dequantize=True)).eval()
    ref = np.load(Path(a.cache) / "reference.npz")
    toks = torch.tensor(ref["tokens"][: a.n_seq], dtype=torch.long)
    cats = ref["cats"][: a.n_seq]
    n, t = toks.shape[0], toks.shape[1] - 1
    vocab = model.config.get_text_config().vocab_size
    ref_lp = torch.empty((n, t, vocab), dtype=torch.float32)  # host RAM, about 32 GB at 64 x 511
    ref_arg = np.empty((n, t), np.int64)
    for j in range(n):
        lp = logp(model, toks[j].cuda())
        ref_lp[j] = lp.cpu()
        ref_arg[j] = lp.argmax(-1).cpu().numpy()
    ref_tgt = np.stack([ref_lp[j, torch.arange(t), toks[j, 1:]].numpy() for j in range(n)])
    print(f"reference done {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for arm in a.arms.split(","):
        comp, spec, option, bits, base_bits = ARMS[arm]
        t1 = time.time()
        saved = apply_arm(model, spec)
        params = {name: p.numel() for name, p in model.named_parameters() if name in saved}
        kls, match, nll = [], [], []
        for j in range(n):
            lq = logp(model, toks[j].cuda())
            lr = ref_lp[j].cuda()
            kls.append((lr.exp() * (lr - lq)).sum(-1).clamp_min(0).cpu().numpy())
            match.append(lq.argmax(-1).cpu().numpy() == ref_arg[j])
            nll.append(-lq[torch.arange(t), toks[j, 1:].cuda()].cpu().numpy())
        restore(model, saved)
        del saved

        def row(sel, kls=kls, match=match, nll=nll):
            return kl.summarize(np.concatenate([kls[i] for i in sel]), np.concatenate([match[i] for i in sel]),
                                -np.concatenate([ref_tgt[i] for i in sel]), np.concatenate([nll[i] for i in sel]))

        rows = [{"model": arm, "category": "all", **row(range(n))}]
        rows += [{"model": arm, "category": c, **row(np.flatnonzero(cats == c))} for c in sorted(set(cats))]
        nparams = sum(params.values())
        meta = {"component": comp, "option": option, "params_changed": nparams, "bits_per_param": bits,
                "base_bits_per_param": base_bits, "kl": "full-vocab exact, reference = FP8 checkpoint dequantized to BF16",
                "seconds": time.time() - t1}
        with open(out / f"{arm}.jsonl", "w") as f:
            f.writelines(json.dumps({**r, **meta}) + "\n" for r in rows)
        print(arm, f"KL {rows[0]['kl_mean']:.6f} p99 {rows[0]['kl_p99']:.4f} top1 {rows[0]['top1_agreement']:.4f} "
              f"{time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()

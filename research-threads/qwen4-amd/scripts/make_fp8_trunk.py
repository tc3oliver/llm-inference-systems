"""Quantize the BF16 decoder trunk of Qwen/Qwen4-35B-A3B-FP8 to the experts' block-FP8 scheme.

The official FP8 checkpoint stores routed experts, the PLE n-gram table and the MTP experts as
float8_e4m3fn with a float32 ``<name>_scale_inv`` of shape [ceil(N/128), ceil(K/128)] per
[N, K] weight (``weight_block_size [128, 128]``, dequant = q * scale_inv, scale_inv = block
amax / 448). Every other linear is BF16 and listed in ``modules_to_not_convert``.

This script writes a new checkpoint in which these BF16 linears of the main decoder use the same
scheme, computed from their BF16 values with round-to-nearest and no calibration:

- GDN ``linear_attn.in_proj_qkv``, ``in_proj_z`` and ``out_proj``. ``in_proj_a``/``in_proj_b``
  ([32, 2048] each) stay BF16. They are too small to matter, their N is not a multiple of 128,
  and vLLM's ``in_proj_ba`` does not take block FP8.
- QSA ``self_attn.q_proj``/``k_proj``/``v_proj``/``o_proj`` and ``self_attn.indexer.index_qk_proj``.
- ``mlp.shared_expert.gate_proj``/``up_proj``/``down_proj``.
- Variant B only: ``lm_head``.

Unchanged: router ``mlp.gate``, ``shared_expert_gate``, ``conv1d``, hyper-connection tensors,
``embed_tokens``, the PLE block, norms, vision, and the whole MTP head. MTP is kept as it was so that
the main model's output distribution (which KL measures) changes only through the main trunk.
MTP trunk quantization would move only draft acceptance, which needs its own arm.

Shards without a target tensor are copied byte-for-byte and compared afterwards. Shards with
targets are rewritten with the same tensor names plus the new ``*_scale_inv`` tensors. The
index, ``config.json`` (``modules_to_not_convert``) and every other file are copied; the source
directory is opened read-only.

Needs torch and safetensors on CPU. The ROCm vLLM image has both:

    docker run --rm --network none -v <src>:/src:ro -v <dst-parent>:/dst \\
      -v <repo>/research-threads/qwen4-amd/scripts:/scripts:ro \\
      --entrypoint python3 vllm/vllm-openai-rocm:qwen4 \\
      /scripts/make_fp8_trunk.py --src /src --dst /dst/Qwen4-35B-A3B-FP8-trunkA --variant A
"""

from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK = 128
FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448.0

TRUNK_PATTERNS = [
    r"model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)",
    r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    r"model\.language_model\.layers\.\d+\.self_attn\.indexer\.index_qk_proj",
    r"model\.language_model\.layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)",
]
LM_HEAD_PATTERN = r"lm_head"


def target_modules(weight_names: list[str], variant: str) -> list[str]:
    pats = TRUNK_PATTERNS + ([LM_HEAD_PATTERN] if variant == "B" else [])
    rx = re.compile(r"^(?:" + "|".join(pats) + r")\.weight$")
    return sorted(n[: -len(".weight")] for n in weight_names if rx.match(n))


def quantize_block_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (fp8 weight, float32 scale_inv [N/128, K/128], error stats) for a BF16 [N, K]."""
    n, k = w.shape
    if n % BLOCK or k % BLOCK:
        raise ValueError(f"shape {tuple(w.shape)} is not a multiple of {BLOCK}")
    wf = w.float()
    blocks = wf.view(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=(1, 3))
    scale_inv = (amax / FP8_MAX).clamp(min=torch.finfo(torch.float32).tiny)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    deq = (q.float() * scale_inv[:, None, :, None]).view(n, k)
    err = deq - wf
    stats = {
        "rel_rmse": (err.pow(2).mean().sqrt() / wf.pow(2).mean().sqrt().clamp(min=1e-30)).item(),
        "max_abs_err": err.abs().max().item(),
    }
    return q.view(n, k).contiguous(), scale_inv.contiguous(), stats


def update_not_convert(cfg: dict, quantized: list[str]) -> tuple[dict, list[str]]:
    qc = cfg["quantization_config"]
    before = list(qc["modules_to_not_convert"])
    qset = set(quantized)
    qc["modules_to_not_convert"] = [m for m in before if m not in qset]
    removed = [m for m in before if m in qset]
    return cfg, removed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--variant", choices=["A", "B"], required=True)
    ap.add_argument("--dry-run", action="store_true", help="list targets and byte deltas only")
    args = ap.parse_args()

    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst:
        raise SystemExit("--dst must differ from --src")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    wmap: dict[str, str] = index["weight_map"]
    targets = target_modules(list(wmap), args.variant)
    cfg = json.loads((src / "config.json").read_text())
    not_convert = set(cfg["quantization_config"]["modules_to_not_convert"])
    missing = [t for t in targets if t not in not_convert]
    if missing:
        raise SystemExit(f"targets not listed as BF16 in the source config: {missing[:5]}")
    by_shard: dict[str, list[str]] = {}
    for t in targets:
        by_shard.setdefault(wmap[t + ".weight"], []).append(t)
    print(f"variant {args.variant}: {len(targets)} linears in {len(by_shard)} of "
          f"{len(set(wmap.values()))} shards", flush=True)
    if args.dry_run:
        for t in targets:
            print(" ", t)
        return 0

    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} exists and is not empty")
    dst.mkdir(parents=True, exist_ok=True)
    manifest = {"source": src.name, "variant": args.variant, "block": [BLOCK, BLOCK],
                "dtype": "float8_e4m3fn", "scale": "weight_scale_inv = block amax / 448",
                "tensors": [], "copied_shards": [], "rewritten_shards": []}
    new_wmap = dict(wmap)

    for shard in sorted(set(wmap.values())):
        t0 = time.time()
        if shard not in by_shard:
            shutil.copyfile(src / shard, dst / shard)
            if not filecmp.cmp(src / shard, dst / shard, shallow=False):
                raise SystemExit(f"copy of {shard} differs from source")
            manifest["copied_shards"].append(shard)
            print(f"copied   {shard} ({time.time() - t0:.0f}s)", flush=True)
            continue
        out: dict[str, torch.Tensor] = {}
        with safe_open(src / shard, "pt") as f:
            meta = f.metadata()
            todo = set(by_shard[shard])
            for name in f.keys():
                mod = name[: -len(".weight")] if name.endswith(".weight") else None
                t = f.get_tensor(name)
                if mod in todo:
                    if t.dtype != torch.bfloat16:
                        raise SystemExit(f"{name} is {t.dtype}, expected bfloat16")
                    q, s, st = quantize_block_fp8(t)
                    out[name] = q
                    out[name + "_scale_inv"] = s
                    new_wmap[name + "_scale_inv"] = shard
                    manifest["tensors"].append({
                        "name": name, "shape": list(t.shape),
                        "bytes_before": t.numel() * 2,
                        "bytes_after": q.numel() + s.numel() * 4, **st})
                else:
                    out[name] = t
        save_file(out, dst / shard, metadata=meta)
        manifest["rewritten_shards"].append(shard)
        print(f"rewrote  {shard}: {len(by_shard[shard])} linears ({time.time() - t0:.0f}s)",
              flush=True)

    total = sum((dst / s).stat().st_size for s in set(new_wmap.values()))
    index_out = {"metadata": dict(index.get("metadata", {})), "weight_map": new_wmap}
    index_out["metadata"]["total_size"] = total
    (dst / "model.safetensors.index.json").write_text(json.dumps(index_out, indent=2) + "\n")

    cfg, removed = update_not_convert(cfg, targets)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    manifest["modules_removed_from_not_convert"] = len(removed)

    skip = set(wmap.values()) | {"model.safetensors.index.json", "config.json"}
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_dir() or str(rel) in skip or rel.parts[0].startswith("."):
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst / rel)

    b0 = sum(x["bytes_before"] for x in manifest["tensors"])
    b1 = sum(x["bytes_after"] for x in manifest["tensors"])
    manifest["bytes_before"], manifest["bytes_after"] = b0, b1
    manifest["shard_bytes_total"] = total
    (dst / "fp8_trunk_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    worst = max(manifest["tensors"], key=lambda x: x["rel_rmse"])
    print(f"done: {len(manifest['tensors'])} tensors, {b0 / 1e9:.3f} GB -> {b1 / 1e9:.3f} GB, "
          f"shards total {total / 1e9:.3f} GB; worst rel_rmse {worst['rel_rmse']:.4f} "
          f"({worst['name']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

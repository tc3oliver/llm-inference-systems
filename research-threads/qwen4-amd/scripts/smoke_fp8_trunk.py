"""Smoke-load a Qwen4 FP8-trunk checkpoint in vLLM on one GPU and report how each linear was built.

Runs inside the ROCm vLLM image. Prints one JSON line per check, prefixed ``SMOKE``:

- ``device``: visible device count, name and PCI bus id (must be exactly one device);
- ``modules``: per module-name pattern (layer index replaced by N), the module class, its
  ``quant_method`` class, the weight dtype and whether a block scale is present, with counts;
- ``generation``: a few greedy completions.

Usage (inside the container):

    VLLM_ALLOW_INSECURE_SERIALIZATION=1 python3 smoke_fp8_trunk.py --model /model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time


def describe(model):
    """Runs in the worker: summarize every module that carries a quant_method."""
    import collections

    import torch

    rows = collections.OrderedDict()
    for name, mod in model.named_modules():
        qm = getattr(mod, "quant_method", None)
        if qm is None:
            continue
        w = getattr(mod, "weight", None)
        scale = None
        for attr in ("weight_scale_inv", "weight_scale"):
            s = getattr(mod, attr, None)
            if isinstance(s, torch.Tensor):
                scale = f"{attr}{list(s.shape)}:{s.dtype}"
                break
        key = (
            re.sub(r"\.\d+\.", ".N.", name),
            type(mod).__name__,
            type(qm).__name__,
            str(getattr(w, "dtype", None)),
            scale.split("[")[0] + ":" + scale.split(":")[-1] if scale else None,
        )
        if key not in rows:
            rows[key] = {"pattern": key[0], "module": key[1], "quant_method": key[2],
                         "weight_dtype": key[3], "scale": key[4], "count": 0,
                         "example": name,
                         "example_weight_shape": list(w.shape) if w is not None else None,
                         "example_scale": scale}
        rows[key]["count"] += 1
    return list(rows.values())


PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is the capital of Australia, and what is its population roughly?",
    "列出三個台灣的夜市，並各用一句話介紹。",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--ple-cpu-offload", action="store_true",
                    help="keep the PLE table in pinned host memory (vLLM default); default here: on GPU")
    ap.add_argument("--quantization-config", default=None,
                    help="JSON passed as LLM(quantization_config=...), e.g. online lm_head targets")
    ap.add_argument("--eager", action="store_true", help="enforce_eager (default: graphs on)")
    args = ap.parse_args()

    import torch

    n = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0)
    print("SMOKE", json.dumps({"device": {"count": n, "name": props.name,
                                          "arch": getattr(props, "gcnArchName", None),
                                          "pci_bus_id": getattr(props, "pci_bus_id", None),
                                          "pci_device_id": getattr(props, "pci_device_id", None)}}),
          flush=True)
    if n != 1:
        raise SystemExit(f"expected exactly one visible GPU, saw {n}")

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=args.model, trust_remote_code=True, tensor_parallel_size=1,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.85,
              enforce_eager=args.eager, max_num_batched_tokens=args.max_num_batched_tokens, limit_mm_per_prompt={"image": 0, "video": 0},
              engram_config={"cpu_offload": args.ple_cpu_offload},
              **({"quantization_config": json.loads(args.quantization_config)}
                 if args.quantization_config else {}))
    print("SMOKE", json.dumps({"load_seconds": round(time.time() - t0, 1)}), flush=True)

    rows = llm.apply_model(describe)[0]
    print("SMOKE", json.dumps({"modules": rows}), flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    msgs = [[{"role": "user", "content": p}] for p in PROMPTS]
    outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
    # DATA_POLICY: keep no completion text in run records; length and a short hash only.
    gens = [{"prompt_id": i, "completion_chars": len(o.outputs[0].text),
             "completion_sha256_12": hashlib.sha256(o.outputs[0].text.encode()).hexdigest()[:12],
             "tokens": len(o.outputs[0].token_ids)} for i, o in enumerate(outs)]
    print("SMOKE", json.dumps({"generation": gens}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""AITER gfx942 QSA sparse prefill: route-model calibration sweep on this GPU.

AITER picks its prefill plan (union tiles vs direct rows, K/V packing) from a per-GPU
calibration, `PLATFORMS[("gfx942", 80)]` in `sparse_prefill_common.py`, fitted on the
80-CU MI308X; other gfx942 parts reuse it with a warning. Every field can be overridden
through `AITER_QSA_PLATFORM` ("name=value,..."). This script times `qsa_sparse_prefill`
on packed BF16 K/V in Qwen4's shapes (as `prefill_bench.py`) under several overrides in
one process, switching between them by clearing AITER's cached calibration and plans
(as AITER's own op test does), with the configurations rotated each round so all are
matched in time. Each configuration's output is compared with the default's (bitwise)
and with an fp32 reference on sampled rows.

Writes JSON lines to /out: kind=env, kind=timing (one per case and configuration).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prefill_bench as pb  # noqa: E402

CONFIGS = {
    "default": "",
    "force_direct": "union_min_rows=1000000000",
    "force_union": "union_min_rows=0,union_min_rows_per_head=0,union_ratio=1000,route_margin=0.99",
    "union_ratio_1.2": "union_ratio=1.2",
    "union_ratio_2.5": "union_ratio=2.5",
    "union_min_rows_192": "union_min_rows=192,union_min_rows_per_head=32",
    "union_min_rows_768": "union_min_rows=768,union_min_rows_per_head=128",
    "wide_tiles_0.5": "wide_tiles_per_cu=0.5",
    "wide_tiles_2": "wide_tiles_per_cu=2.0",
    "raw_direct": "max_packed_kv_bytes=0,pack_tokens_per_row=0",
    "pack_256m": "max_packed_kv_bytes=268435456",
    "route_margin_0": "route_margin=0.0",
    "route_margin_0.2": "route_margin=0.2",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out/platform.jsonl")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--ctx", type=int, nargs="+", default=[8192, 32768, 65536, 131072])
    ap.add_argument("--modes", nargs="+", default=["chunk2048", "chunk16384"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--extra", nargs="*", default=[],
                    help="additional name=OVERRIDE configurations (OVERRIDE uses ';' for ',')")
    a = ap.parse_args()
    import importlib.metadata as md

    import aiter.ops.flydsl.qsa_sparse_prefill as fp
    from aiter.ops.qsa import qsa_sparse_prefill
    from aiter.jit.utils.chip_info import get_cu_num

    configs = {k: CONFIGS[k] for k in a.configs}
    for item in a.extra:
        name, _, spec = item.partition("=")
        configs[name] = spec.replace(";", ",")

    def use(spec):
        if spec:
            os.environ["AITER_QSA_PLATFORM"] = spec
        else:
            os.environ.pop("AITER_QSA_PLATFORM", None)
        fp.platform.cache_clear()
        for key in [k for k, v in fp._workspaces.items() if not getattr(v, "captured", False)]:
            del fp._workspaces[key]

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(0)
    with open(a.out, "a") as f:
        pb.emit(f, {"kind": "env", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "arch": props.gcnArchName, "name": props.name, "cu": get_cu_num(),
                    "device_count": torch.cuda.device_count(), "torch": torch.__version__,
                    "aiter": md.version("amd-aiter"), "flydsl": md.version("flydsl"),
                    "configs": configs})
        assert torch.cuda.device_count() == 1
        for ctx in a.ctx:
            for mode in a.modes:
                rows = min(ctx, int(mode.removeprefix("chunk")))
                c = pb.make_case(ctx, rows, device, seed=ctx + rows)
                kp, vp = pb.gather_kv(c)
                ql, pl = (rows,), (c["prefix"],)
                outs = {}
                for name, spec in configs.items():  # compile, warm, keep one output each
                    use(spec)
                    o = torch.empty_like(c["q"])
                    for _ in range(2):
                        qsa_sparse_prefill(c["q"], kp, vp, c["idx"], query_lens=ql,
                                           prefix_lens=pl, softmax_scale=pb.SCALE, out=o)
                    torch.cuda.synchronize()
                    outs[name] = o
                g = torch.Generator().manual_seed(7)
                sample = sorted({0, rows - 1, *torch.randint(0, rows, (62,), generator=g).tolist()})
                ref = pb.reference(c, sample, kp, vp)
                samples = {k: [] for k in configs}
                names = list(configs)
                for rnd in range(a.rounds):
                    order = names[rnd % len(names):] + names[:rnd % len(names)]
                    for name in order:
                        use(configs[name])
                        o = outs[name]
                        qsa_sparse_prefill(c["q"], kp, vp, c["idx"], query_lens=ql,
                                           prefix_lens=pl, softmax_scale=pb.SCALE, out=o)
                        for _ in range(a.iters):
                            torch.cuda.synchronize()
                            st, en = (torch.cuda.Event(enable_timing=True),
                                      torch.cuda.Event(enable_timing=True))
                            st.record()
                            qsa_sparse_prefill(c["q"], kp, vp, c["idx"], query_lens=ql,
                                               prefix_lens=pl, softmax_scale=pb.SCALE, out=o)
                            en.record()
                            en.synchronize()
                            samples[name].append(st.elapsed_time(en) * 1000)
                base = statistics.median(samples["default"]) if "default" in samples else None
                for name, v in samples.items():
                    v = sorted(v)
                    med = statistics.median(v)
                    o = outs[name]
                    pb.emit(f, {"kind": "timing", "ctx": ctx, "mode": mode, "rows": rows,
                                "prefix": c["prefix"], "config": name, "override": configs[name],
                                "us_median": med, "us_p10": v[len(v) // 10],
                                "us_p90": v[(9 * len(v)) // 10], "samples": len(v),
                                "speedup_vs_default": (base / med) if base else None,
                                "vs_ref_max_abs": (o[sample].float() - ref).abs().max().item(),
                                "bitwise_equal_default": (bool(torch.equal(o, outs["default"]))
                                                          if "default" in outs else None),
                                "finite": bool(torch.isfinite(o).all().item())})
                del c, kp, vp, outs
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

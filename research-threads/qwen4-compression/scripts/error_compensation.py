"""T29 CPU POC: how much of oQ4e's activation-weighted quantization error does a closed-form low-rank correction capture at
1% of bytes, against spending the same bytes on +1 bit, and what does a zero-byte per-group scale/bias refit remove?

Usage: error_compensation.py BF16_DIR OQ4E_DIR IMATRIX_NPZ OUT_DIR [--layers 3 20 38] [--budget 0.01]
Writes OUT_DIR/tensors.jsonl (one row per tensor) and OUT_DIR/summary.json. See ../error-compensation.md.
"""
import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)
CAPTURE_RANKS = (1, 2, 4, 8, 16, 32, 64, 128)


class Ckpt:
    def __init__(self, root):
        self.root = Path(root)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def get(self, key):
        f = self.map[key]
        if f not in self.files:
            self.files = {f: mx.load(str(self.root / f))}  # one shard resident at a time
        return self.files[f][key]


def f32(a):
    return np.array(a.astype(mx.float32))


def stored_bytes(n, groups, bits):
    return n * bits / 8 + groups * 4  # bf16 scale + bias per group


def quant_info(w, s, in_dim):
    bits = w.shape[-1] * 32 // in_dim
    group = in_dim // s.shape[-1]
    return bits, group


def analyse(name, W, Wq, s_q, b_q, bits, group, d, kind):
    """W, Wq: [out, in] float32; s_q, b_q: [out, in/group]; d: [in] weights or None (uniform)."""
    out, inn = W.shape
    if d is None:
        d = np.ones(inn, np.float32)
    E = W - Wq
    Ew = E * d[None, :]
    total = float((Ew.astype(np.float64) ** 2).sum())
    G = Ew.T @ Ew if inn <= out else Ew @ Ew.T
    sv2 = np.clip(np.linalg.eigvalsh(G.astype(np.float64))[::-1], 0, None)
    # +bits arm: round-to-nearest at the next width the runtime offers
    nb = {4: 5, 5: 6, 6: 8}.get(bits)
    gain_bits = cost_bits = None
    if nb is not None:
        Wm = mx.array(W)
        qq = mx.quantize(Wm, group_size=group, bits=nb)
        Wr = f32(mx.dequantize(*qq, group_size=group, bits=nb))
        gain_bits = total - float((((W - Wr) * d[None, :]).astype(np.float64) ** 2).sum())
        cost_bits = W.size * (nb - bits) / 8
    # zero-byte arm: weighted least-squares refit of each group's scale and bias with the integer codes fixed
    g = inn // group
    Wg, Wqg = W.reshape(out, g, group), Wq.reshape(out, g, group)
    sg, bg = s_q[:, :, None], b_q[:, :, None]
    qcode = np.where(sg != 0, np.rint((Wqg - bg) / np.where(sg != 0, sg, 1)), 0)
    w2 = np.broadcast_to((d ** 2).reshape(1, g, group), Wg.shape)
    Sw, Sq, Sqq = w2.sum(-1), (w2 * qcode).sum(-1), (w2 * qcode * qcode).sum(-1)
    Sy, Sqy = (w2 * Wg).sum(-1), (w2 * qcode * Wg).sum(-1)
    det = Sw * Sqq - Sq * Sq
    ok = np.abs(det) > 1e-12 * np.maximum(Sw * Sqq, 1e-30)
    a = np.where(ok, (Sw * Sqy - Sq * Sy) / np.where(ok, det, 1), s_q)
    b = np.where(ok, (Sqq * Sy - Sq * Sqy) / np.where(ok, det, 1), b_q)
    a = f32(mx.array(a.astype(np.float32)).astype(mx.bfloat16))
    b = f32(mx.array(b.astype(np.float32)).astype(mx.bfloat16))
    Wfit = (a[:, :, None] * qcode + b[:, :, None]).reshape(out, inn)
    refit_err = float((((W - Wfit) * d[None, :]).astype(np.float64) ** 2).sum())
    # self-check: the codes reproduce the stored tensor
    assert np.allclose((sg * qcode + bg).reshape(out, inn), Wq, atol=1e-2 * float(np.abs(Wq).max()) + 1e-6), name
    rank_cost = (out + inn) * 2
    cum = np.cumsum(sv2)
    row = {
        "tensor": name, "kind": kind, "out": out, "in": inn, "bits": bits, "group": group,
        "stored_bytes": stored_bytes(W.size, out * g, bits), "weighted": kind != "lm_head",
        "rel_err": total / float(((W * d[None, :]).astype(np.float64) ** 2).sum()),
        "err_energy": total, "rank_cost_bytes": rank_cost,
        "capture": {str(r): (float(cum[r - 1]) / total if total > 0 else None) for r in CAPTURE_RANKS if r <= len(cum)},
        "bits_next": nb, "bits_gain": gain_bits, "bits_cost_bytes": cost_bits,
        "refit_gain": total - refit_err,
    }
    return row, sv2


def imatrix_weight(z, key, expert=None):
    k2, kc = key + ".in_sum2", key + ".counts"
    if k2 not in z:
        return None, None
    s2, c = z[k2], z[kc]
    if expert is not None:
        s2, c = s2[expert], c[expert]
    c = int(np.asarray(c).reshape(-1)[0])
    if c == 0:
        return None, 0
    return np.sqrt(np.maximum(s2 / c, 0)).astype(np.float32), c


def bf16_name(prefix):
    if prefix == "language_model.lm_head":
        return "lm_head.weight"
    return "model.language_model." + prefix[len("language_model.model."):] + ".weight"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bf16")
    ap.add_argument("oq")
    ap.add_argument("imatrix")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 20, 38])
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--max-experts", type=int, default=None, help="smoke test only")
    ap.add_argument("--no-lm-head", action="store_true", help="smoke test only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B, Q = Ckpt(a.bf16), Ckpt(a.oq)
    z = np.load(a.imatrix)
    rows, curves = [], []
    skipped_experts = 0
    fh = open(out / "tensors.jsonl", "w")

    def emit(row, sv2):
        rows.append(row)
        curves.append(sv2)
        fh.write(json.dumps(row) + "\n")
        fh.flush()

    for L in a.layers:
        p = f"language_model.model.layers.{L}."
        trunk = sorted({k[: -len(".scales")] for k in Q.map if k.startswith(p) and k.endswith(".scales")
                        and "switch_mlp" not in k and ".ple." not in k})
        for pre in trunk:
            w, s, b = Q.get(pre + ".weight"), Q.get(pre + ".scales"), Q.get(pre + ".biases")
            W = f32(B.get(bf16_name(pre)))
            bits, group = quant_info(w, s, W.shape[-1])
            Wq = f32(mx.dequantize(w, s, b, group_size=group, bits=bits))
            d, _ = imatrix_weight(z, pre)
            emit(*analyse(pre, W, Wq, f32(s), f32(b), bits, group, d, "trunk"))
        gate_up = B.get(f"model.language_model.layers.{L}.mlp.experts.gate_up_proj")
        down = B.get(f"model.language_model.layers.{L}.mlp.experts.down_proj")
        inter = gate_up.shape[1] // 2
        bf = {"gate_proj": gate_up[:, :inter], "up_proj": gate_up[:, inter:], "down_proj": down}
        for proj, Wall in bf.items():
            pre = p + "mlp.switch_mlp." + proj
            w, s, b = Q.get(pre + ".weight"), Q.get(pre + ".scales"), Q.get(pre + ".biases")
            bits, group = quant_info(w, s, Wall.shape[-1])
            Wq_all = mx.dequantize(w, s, b, group_size=group, bits=bits)
            s_all, b_all = f32(s), f32(b)
            for e in range(Wall.shape[0] if a.max_experts is None else a.max_experts):
                W, Wq = f32(Wall[e]), f32(Wq_all[e])
                if e == 0 and proj == "gate_proj":  # self-check: gate/up halves are not swapped
                    other = f32(gate_up[0, inter:])
                    assert ((W - Wq) ** 2).sum() < ((other - Wq) ** 2).sum(), "gate/up split mismatch"
                d, c = imatrix_weight(z, pre, e)
                if d is None:
                    skipped_experts += 1
                    continue
                emit(*analyse(f"{pre}[{e}]", W, Wq, s_all[e], b_all[e], bits, group, d, "expert"))
    if a.no_lm_head:
        fh.close(); return
    w, s, b = Q.get("language_model.lm_head.weight"), Q.get("language_model.lm_head.scales"), Q.get("language_model.lm_head.biases")
    W = f32(B.get("lm_head.weight"))
    bits, group = quant_info(w, s, W.shape[-1])
    emit(*analyse("language_model.lm_head", W, f32(mx.dequantize(w, s, b, group_size=group, bits=bits)),
                  f32(s), f32(b), bits, group, None, "lm_head"))
    fh.close()

    def allocate(sel):
        idx = [i for i, r in enumerate(rows) if sel(r)]
        total = sum(rows[i]["err_energy"] for i in idx)
        budget = a.budget * sum(rows[i]["stored_bytes"] for i in idx)
        # low-rank: global greedy over (tensor, singular value), gain per byte
        gains = np.concatenate([curves[i] for i in idx])
        costs = np.concatenate([np.full(len(curves[i]), rows[i]["rank_cost_bytes"], float) for i in idx])
        order = np.argsort(-gains / costs)
        cc = np.cumsum(costs[order])
        k = int(np.searchsorted(cc, budget, side="right"))
        lr = float(gains[order[:k]].sum())
        # +bits: greedy knapsack by gain per byte
        items = sorted((rows[i]["bits_gain"] / rows[i]["bits_cost_bytes"], rows[i]["bits_gain"], rows[i]["bits_cost_bytes"])
                       for i in idx if rows[i]["bits_gain"] is not None and rows[i]["bits_gain"] > 0)[::-1]
        spent = gb = 0.0
        for _, g, c in items:
            if spent + c <= budget:
                spent, gb = spent + c, gb + g
        refit = sum(rows[i]["refit_gain"] for i in idx)
        return {"tensors": len(idx), "err_energy": total, "budget_bytes": budget,
                "lowrank_captured": lr / total if total else None, "lowrank_ranks": k,
                "bits_captured": gb / total if total else None, "bits_spent_bytes": spent,
                "refit_captured": refit / total if total else None}

    summary = {
        "layers": a.layers, "budget_fraction": a.budget, "experts_skipped_zero_count": skipped_experts,
        "all_weighted": allocate(lambda r: r["weighted"]),
        "experts": allocate(lambda r: r["kind"] == "expert"),
        "trunk": allocate(lambda r: r["kind"] == "trunk"),
        "lm_head": allocate(lambda r: r["kind"] == "lm_head"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

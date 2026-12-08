"""realw_analyze.py OUT_DIR OUT_JSONL -- per (layer, src, M, trial): error vs fp32 reference for each arm/round,
within-process rep diff, cross-round diff (same arm), and branch-vs-main diff (split vs non-split at M=2..8)."""
import json
import sys

import torch

d, outp = sys.argv[1], sys.argv[2]
O = {f"{a}-r{r}": torch.load(f"{d}/realw-{a}-r{r}.pt") for a in ("branch", "main") for r in (0, 1)}
ks = {"main": {1: 8, 2: 4, 4: 2, 8: 2, 16: 0}, "branch": {1: 8, 2: 0, 4: 0, 8: 0, 16: 0}}
rows = []
for key in O["branch-r0"]:
    L, src, M, t = key
    ref = O["branch-r0"][key][1].float()
    for k2 in O: assert torch.equal(O[k2][key][1], O["branch-r0"][key][1]) or (O[k2][key][1] - ref).abs().max() < 1e-4
    n = ref.norm()
    def err(y, ref=ref, n=n): return (y.float() - ref).abs().max().item(), ((y.float() - ref).norm() / n).item()
    def diff(a, b, n=n): return (a.float() - b.float()).abs().max().item(), ((a.float() - b.float()).norm() / n).item()
    r = {"layer": L, "src": src, "M": M, "trial": t, "ksplit_main": ks["main"][M], "ksplit_branch": ks["branch"][M],
         "ref_rms": ref.pow(2).mean().sqrt().item()}
    for k2 in O:
        ys = O[k2][key][0]
        r[f"{k2}_max_abs"], r[f"{k2}_rel_l2"] = err(ys[0])
        r[f"{k2}_rep_max_abs"] = max(diff(ys[i], ys[0])[0] for i in range(1, ys.shape[0]))
    for a in ("branch", "main"):
        r[f"{a}_r0_vs_r1_max_abs"], r[f"{a}_r0_vs_r1_rel_l2"] = diff(O[f"{a}-r0"][key][0][0], O[f"{a}-r1"][key][0][0])
    r["branch_vs_main_max_abs"], r["branch_vs_main_rel_l2"] = diff(O["branch-r0"][key][0][0], O["main-r0"][key][0][0])
    rows.append(r)
with open(outp, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
import statistics as st

print("layer src M | rel_l2 branch/main (median over trials x rounds) | max_abs branch/main (max) | main self-diff max | branch self-diff max | b-vs-m max")
for L in (0, 20, 39):
    for src in ("decode", "prefill"):
        for M in (1, 2, 4, 8, 16):
            S = [r for r in rows if r["layer"] == L and r["src"] == src and r["M"] == M]
            rb = st.median([r[f"branch-r{i}_rel_l2"] for r in S for i in (0, 1)]); rm = st.median([r[f"main-r{i}_rel_l2"] for r in S for i in (0, 1)])
            mb = max(r[f"branch-r{i}_max_abs"] for r in S for i in (0, 1)); mm = max(r[f"main-r{i}_max_abs"] for r in S for i in (0, 1))
            sm = max(max(r["main_r0_vs_r1_max_abs"], r["main-r0_rep_max_abs"], r["main-r1_rep_max_abs"]) for r in S)
            sb = max(max(r["branch_r0_vs_r1_max_abs"], r["branch-r0_rep_max_abs"], r["branch-r1_rep_max_abs"]) for r in S)
            bm = max(r["branch_vs_main_max_abs"] for r in S)
            print(L, src, M, f"{rb:.5f}/{rm:.5f}", f"{mb:.4g}/{mm:.4g}", f"{sm:.3g}", f"{sb:.3g}", f"{bm:.3g}", f"refrms {st.median(r['ref_rms'] for r in S):.3g}")

"""Grade topk-reduction.md: median decode tok/s per cell, mean KL, and the same-trade rule.

    python grade_topk.py DATA_DIR      # data/raw/topk-reduction
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

P = "Qwen4-35B-A3B-"
CONTROL = P + "oQ3.5h-hc8-mtp-k8"
BAR = 0.03


def load(path):
    return [json.loads(x) for x in open(path)]


def main(d):
    d = Path(d)
    kl = {}
    for f in glob.glob(str(d / "kl-*.jsonl")):
        a = [r for r in load(f) if r["category"] == "all"][-1]
        kl[Path(f).name[3:-6]] = a["kl_mean"]
    speed = {}
    for f in glob.glob(str(d / "speed-*.jsonl")):
        arm = Path(f).name[6:-6]
        cells = {}
        for r in load(f):
            if r.get("run_id", "").endswith("/summary") or r.get("decode_tps") is None:
                continue
            cells.setdefault(r["cell"], []).append(r["decode_tps"])
        speed[arm] = {c: (st.median(v), len(v)) for c, v in cells.items()}
    cells = sorted({c for s in speed.values() for c in s})
    print("arm", "KL", *cells, sep="\t")
    for arm in sorted(speed):
        print(arm.replace(P, ""), round(kl.get(arm, float("nan")), 4),
              *[f"{speed[arm][c][0]:.1f}(n={speed[arm][c][1]})" if c in speed[arm] else "-" for c in cells], sep="\t")
    print("\nrule vs control", CONTROL.replace(P, ""))
    for arm in sorted(speed):
        if arm == CONTROL or arm.endswith("-k8") or arm.endswith("nofuse") or arm not in kl:
            continue
        out = []
        for c in cells:
            if c not in speed[arm] or c not in speed.get(CONTROL, {}):
                continue
            s = speed[arm][c][0] / speed[CONTROL][c][0] - 1  # speed vs control
            k = kl[arm] / kl[CONTROL] - 1  # KL vs control (negative is better)
            better_s, better_k = s > BAR, k < -BAR
            match_s, match_k = abs(s) <= BAR, abs(k) <= BAR
            ok = (better_s and better_k) or (match_s and better_k) or (match_k and better_s)
            out.append(f"{c}:{'COUNTS' if ok else 'no'}(speed {s:+.1%}, KL {k:+.1%})")
        print(arm.replace(P, ""), *out, sep="\n  ")


if __name__ == "__main__":
    main(sys.argv[1])

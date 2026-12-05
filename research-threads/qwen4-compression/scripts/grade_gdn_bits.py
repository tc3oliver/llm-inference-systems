"""Grade gdn-bits.md against its predeclared rule.

    python grade_gdn_bits.py RAW_DIR KL_DIR     # data/raw/gdn-bits  data/quality

Speed: median decode tok/s over the rounds per arm and cell, ratio to the base, and the
validity check (a cell is noisy if any arm's rounds spread more than 3% around their median;
a pass there needs the worst arm round over the best base round to stay at or above 1.05).
KL: same-session mean KL ("all"), ratio to the base and to the gdn8rtn rounding control.
"""
import json
import statistics as st
import sys
from pathlib import Path

P = "Qwen4-35B-A3B-"
BASE = "oQ4h-hc8"
ARMS = ["oQ4h-hc8-gdn5", "oQ4h-hc8-gdn4", "oQ4h-hc8-head4", "oQ3.5h-hc8"]
GRADED = ARMS[:3]
SPEED, KL_MAX, SPREAD = 1.05, 1.10, 0.03


def rows(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def kl_all(kl_dir, arm):
    return next(r for r in rows(kl_dir / f"kl-gdnbits-{arm}.jsonl") if r["category"] == "all")


def speeds(raw_dir, arm):
    cells = {}
    for r in rows(raw_dir / f"raw-{P}{arm}-mtp.jsonl"):
        if r.get("decode_tps") is not None and not r["run_id"].endswith("/summary"):
            cells.setdefault(r["cell"], []).append(r["decode_tps"])
    return cells


def spread(v):
    m = st.median(v)
    return max(abs(x - m) for x in v) / m


def main(raw_dir, kl_dir):
    raw_dir, kl_dir = Path(raw_dir), Path(kl_dir)
    kl = {a: kl_all(kl_dir, a) for a in [BASE, *ARMS, "oQ4h-hc8-gdn8rtn"]}
    base_kl, rtn_kl = kl[BASE]["kl_mean"], kl["oQ4h-hc8-gdn8rtn"]["kl_mean"]
    print("arm\tKL\ttop1\tKL/base\tKL/gdn8rtn")
    for a, r in kl.items():
        print(f"{a}\t{r['kl_mean']:.5f}\t{r['top1_agreement']:.4f}\t{r['kl_mean'] / base_kl:.3f}\t"
              f"{r['kl_mean'] / rtn_kl:.3f}")
    print(f"rounding control: gdn8rtn KL is {rtn_kl / base_kl - 1:+.1%} vs base "
          f"({'above' if rtn_kl / base_kl > 1.03 else 'within'} the 3% line)")

    sp = {a: speeds(raw_dir, a) for a in [BASE, *ARMS]}
    cells = sorted(sp[BASE])
    noisy = {c: any(spread(sp[a][c]) > SPREAD for a in sp) for c in cells}
    print("\narm\t" + "\t".join(cells))
    for a in sp:
        print(a + "\t" + "\t".join(f"{st.median(sp[a][c]):.1f} (n={len(sp[a][c])}, ±{spread(sp[a][c]):.1%})"
                                   for c in cells))
    print("noisy cells:", [c for c in cells if noisy[c]] or "none")

    print("\nratio arm/base (median; worst arm round / best base round)")
    for a in ARMS:
        line = []
        for c in cells:
            ratio = st.median(sp[a][c]) / st.median(sp[BASE][c])
            edge = min(sp[a][c]) / max(sp[BASE][c])
            line.append(f"{c} {ratio:.3f} ({edge:.3f})")
        print(a, "; ".join(line))

    print("\nverdicts")
    for a in GRADED:
        kl_ok = kl[a]["kl_mean"] <= KL_MAX * base_kl
        per = {}
        for mtp in ("mtp0", "mtp1"):
            ok = True
            for c in (x for x in cells if x.startswith(mtp + "/")):
                ratio = st.median(sp[a][c]) / st.median(sp[BASE][c])
                edge = min(sp[a][c]) / max(sp[BASE][c])
                ok &= ratio >= SPEED and (not noisy[c] or edge >= SPEED)
            per[mtp] = ok
        speed_txt = ", ".join(f"{m} speed {'pass' if v else 'fail'}" for m, v in per.items())
        verdict = "positive" if kl_ok and all(per.values()) else (
            "negative" if not kl_ok or not any(per.values()) else
            "positive with " + ("MTP off" if per["mtp0"] else "MTP on") + " only")
        print(f"{a}: KL {'pass' if kl_ok else 'fail'} ({kl[a]['kl_mean'] / base_kl:.3f}x); {speed_txt} -> {verdict}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

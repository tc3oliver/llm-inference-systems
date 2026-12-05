"""Allocate a byte-saving budget over components from measured one-component arms.

    python -m tools.optkit.bit_alloc options SPEC.json OUT.jsonl
    python -m tools.optkit.bit_alloc allocate --adapter ADAPTER.json --options OPTIONS.jsonl --save-bytes N

An option is one measured arm that changes one component of a base checkpoint: its bytes delta
(negative saves) and its mean-KL delta against the base, each from a data file. `allocate` picks
at most one option per component so the total saving reaches the target at the least summed KL
delta (a multiple-choice knapsack, exact, over a MB grid, rounding each option's saving down).

The summed KL delta is a PREDICTION. Additivity of per-component KL deltas is an assumption
(Inferred), not a measurement; every allocation must be built and scored as its own arm with
tools/optkit/compare.py before it is quoted. Options that do not change stored bytes (for
example the top-k arms) cannot be expressed here.
"""

import argparse
import json
import sys
from pathlib import Path

UNIT = 1_000_000


def kl_all(path):
    """Mean KL of the `all` row (last one if the file was appended to) of a quant_kl score file."""
    rows = [json.loads(x) for x in open(path) if x.strip()]
    return [r for r in rows if r["category"] == "all"][-1]["kl_mean"]


def make_options(spec, root="."):
    """Spec rows -> option rows. Each row names `kl_file`, and `bytes_delta` with `bytes_basis` (a string
    saying where it came from) or `checkpoint` and `base_checkpoint`, whose adapter totals are differenced."""
    base_kl = kl_all(Path(root) / spec["base_kl_file"])
    out = []
    for r in spec["rows"]:
        if "bytes_delta" in r:
            delta, basis = int(r["bytes_delta"]), r["bytes_basis"]
        else:
            from tools.optkit.adapter import breakdown

            delta = breakdown(r["checkpoint"])["total_bytes"] - breakdown(r["base_checkpoint"])["total_bytes"]
            basis = "adapter stored bytes"
        out.append({"component": r["component"], "option": r["option"], "bytes_delta": delta,
                    "bytes_basis": basis, "kl_delta": kl_all(Path(root) / r["kl_file"]) - base_kl,
                    "kl_file": r["kl_file"]})
    return out


def frontier(options, unit=UNIT):
    """Pareto points (saved_bytes, summed kl_delta, [chosen options]) over at most one option per component."""
    by = {}
    for o in options:
        by.setdefault(o["component"], []).append(o)
    states = {0: (0.0, [])}  # saved units -> (kl, choice)
    for comp in sorted(by):
        nxt = dict(states)
        for u, (kl, ch) in states.items():
            for o in by[comp]:
                k = u + int(-o["bytes_delta"] // unit)  # floor: a saving is never rounded up
                cand = (kl + o["kl_delta"], ch + [o])
                if k not in nxt or cand[0] < nxt[k][0]:
                    nxt[k] = cand
        states = nxt
    pts, best = [], float("inf")
    for u in sorted(states, reverse=True):  # keep points no other point beats on both axes
        kl, ch = states[u]
        if kl < best:
            best = kl
            pts.append((sum(-o["bytes_delta"] for o in ch), kl, ch))
    return sorted(pts, key=lambda p: p[0])


def allocate(options, save_bytes):
    """Least predicted KL whose exact saving reaches `save_bytes`; None if unreachable."""
    ok = [p for p in frontier(options) if p[0] >= save_bytes]
    return min(ok, key=lambda p: p[1]) if ok else None


def main(argv=None):
    p = argparse.ArgumentParser(prog="bit_alloc")
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("options")
    o.add_argument("spec")
    o.add_argument("out")
    o.add_argument("--root", default=".")
    a_ = sub.add_parser("allocate")
    a_.add_argument("--adapter", required=True)
    a_.add_argument("--options", required=True)
    a_.add_argument("--save-bytes", type=int, required=True)
    a = p.parse_args(argv)
    if a.cmd == "options":
        rows = make_options(json.load(open(a.spec)), a.root)
        Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return 0
    adapter = json.load(open(a.adapter))
    options = [json.loads(x) for x in open(a.options) if x.strip()]
    unknown = {o["component"] for o in options} - set(adapter["components"])
    if unknown:
        sys.exit(f"options name components the adapter does not report: {sorted(unknown)}")
    pick = allocate(options, a.save_bytes)
    if pick is None:
        sys.exit("no combination of the options reaches the target saving")
    saved, kl, chosen = pick
    print(json.dumps({"status": "PREDICTION, additivity of KL deltas is Inferred; confirm with tools/optkit/compare.py",
                      "base_total_bytes": adapter["total_bytes"], "saved_bytes": saved,
                      "predicted_total_bytes": adapter["total_bytes"] - saved, "predicted_kl_delta": kl,
                      "chosen": [{k: o[k] for k in ("component", "option", "bytes_delta", "kl_delta", "kl_file")} for o in chosen]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tabulate the concurrency matrix (mc_final.sh): per arm and scenario, median over rounds with min..max."""
import glob, json, pathlib, re, statistics, sys

RAW = pathlib.Path(__file__).resolve().parent.parent / "results" / "raw"


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def rounds():
    out = {}  # (scenario, mc) -> [metrics per round]
    for f in sorted(glob.glob(str(RAW / "mcf-mc*-r*.jsonl"))):
        mc = int(re.search(r"mcf-mc(\d+)-r", f).group(1))
        R = [json.loads(line) for line in open(f)]
        for s in (r for r in R if r.get("record_type") == "summary"):
            q = [r for r in R if r.get("record_type") == "request" and r["run_id"] == s["run_id"]]
            a, m, g = s.get("activity") or {}, s.get("mlx_memory") or {}, s.get("guard_events") or {}
            out.setdefault((s["scenario"], mc), []).append({
                "n": s["n_requests"], "failed": s["n_failed"], "slo": s["slo_attainment"], "good": s["goodput_tok_s"],
                "agg": s["aggregate_output_tok_s"], "wall": s["wall_s"],
                "ttft50": pct([r["ttft_s"] for r in q], 50), "ttft95": pct([r["ttft_s"] for r in q], 95),
                "tpot50": pct([r["tpot_s"] for r in q], 50), "tpot95": pct([r["tpot_s"] for r in q], 95),
                "decode": pct([r["server_decode_tps"] for r in q], 50),
                "wait50": (a.get("queue_wait_s") or {}).get("p50"), "wait95": (a.get("queue_wait_s") or {}).get("p95"),
                "batch": a.get("active_batch_mean"), "batch_max": a.get("active_batch_max"),
                "mlx": m.get("active_peak_gb"), "foot": s["peak_footprint_gb"], "free": s["min_free_pct"],
                "swapin": s.get("swapin_mb_s"), "swapout": s.get("swapout_mb_s"), "pressure": s.get("max_pressure_level"),
                "guard_lines": sum(g.values()), "guard_kinds": {k: v for k, v in g.items() if v},
                "not_ok_polls": sum(v for k, v in (a.get("guard_level_polls") or {}).items() if k not in ("ok", "None")),
            })
    return out


KEYS = ["slo", "good", "agg", "wall", "ttft50", "ttft95", "tpot50", "tpot95", "decode", "wait50", "wait95", "batch",
        "batch_max", "mlx", "foot", "free", "swapin", "swapout", "pressure", "guard_lines", "not_ok_polls", "failed"]

def by_class():
    out = {}  # (scenario, class, mc) -> [(n, slo_met, ttft p50, ttft p95) per round]
    for f in sorted(glob.glob(str(RAW / "mcf-mc*-r*.jsonl"))):
        mc = int(re.search(r"mcf-mc(\d+)-r", f).group(1))
        q = [r for r in map(json.loads, open(f)) if r.get("record_type") == "request"]
        for sc, cls in {(r["scenario"], r["cls"]) for r in q}:
            x = [r for r in q if r["scenario"] == sc and r["cls"] == cls]
            out.setdefault((sc, cls, mc), []).append(
                (len(x), sum(r["slo_met"] for r in x), pct([r["ttft_s"] for r in x], 50), pct([r["ttft_s"] for r in x], 95)))
    return out


if __name__ == "__main__":
    data = rounds()
    spread = "--spread" in sys.argv
    for sc in sorted({k[0] for k in data}):
        print(f"\n## {sc}")
        print("mc | rounds | " + " | ".join(KEYS))
        for mc in sorted({k[1] for k in data if k[0] == sc}):
            rs = data[(sc, mc)]
            cells = []
            for k in KEYS:
                xs = [r[k] for r in rs if r[k] is not None]
                if not xs:
                    cells.append("-")
                    continue
                med = statistics.median(xs)
                fmt = (lambda v: f"{v:.3f}") if k.startswith("tpot") else (lambda v: f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
                cells.append(fmt(med) + (f" [{fmt(min(xs))}..{fmt(max(xs))}]" if spread else ""))
            print(f"{mc} | {len(rs)} | " + " | ".join(cells))
        kinds = {}
        for (s, mc), rs in data.items():
            if s == sc:
                for r in rs:
                    for k, v in r["guard_kinds"].items():
                        kinds.setdefault((mc, k), 0)
                        kinds[(mc, k)] += v
        if kinds:
            print("guard log lines:", ", ".join(f"mc{m} {k}={v}" for (m, k), v in sorted(kinds.items())))
    print("\n## by class: n and slo_met summed over rounds, TTFT median of rounds")
    print("scenario | class | mc | n | slo_met | ttft50 | ttft95")
    for k, v in sorted(by_class().items()):
        print(*k, sum(a[0] for a in v), sum(a[1] for a in v), *(f"{statistics.median(a[i] for a in v):.1f}" for i in (2, 3)), sep=" | ")

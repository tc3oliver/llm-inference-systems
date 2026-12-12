"""Per-run swap activity from `sample` records. A run is swap-affected when swap use moved by >= THRESH_GB
(either direction) or, where the cumulative vm_stat swapins/swapouts counters were sampled (runs after 2026-12-12),
when either counter advanced by >= THRESH_GB. Older records carry only swap_used_gb, so only the first test applies.
Swap use can move for reasons outside the server (other jobs); the flag marks the run as not clean, not as caused by it."""
import json, collections

THRESH_GB = 0.5


def by_run(path):
    """-> {run_id: {"swap_used_delta_gb", "swapins_gb", "swapouts_gb", "swap_affected"}}"""
    s = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if r.get("record_type") == "sample":
            s[r["run_id"]].append(r)
    out = {}
    for rid, rows in s.items():
        def span(k):
            v = [x[k] for x in rows if x.get(k) is not None]
            return v[-1] - v[0] if len(v) > 1 else None
        used, ins, outs = span("swap_used_gb"), span("swapins_gb"), span("swapouts_gb")
        flag = any(x is not None and abs(x) >= THRESH_GB for x in (used, ins, outs))
        out[rid] = {"swap_used_delta_gb": used, "swapins_gb": ins, "swapouts_gb": outs, "swap_affected": flag}
    return out

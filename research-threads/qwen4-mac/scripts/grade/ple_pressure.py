"""Grade the memory-pressure run of ple-memory-pressure.md. Implements its reading rule and nothing else.

    python ple_pressure.py <dir with pressure-<arm>-<model>.jsonl and vmstat.jsonl>

Per model and prompt length (cell): ratio = median decode_tps of pressure requests over median decode_tps of free
requests. A pressure request counts only if page-ins during its decode exceed 1 GB; a cell with none is invalid.
Ratio >= 0.85: offload stays cheap. Ratio <= 0.5: oMLX's 0.4 factor stands. Between: report both numbers.

Page-ins come from the system-wide `Pageins` counter of the 1 s vmstat samples. The row's timestamp is the start of
its request, floored to the second, so the true start lies in [ts, ts + 1). The decode window is taken as
[start + ttft_s, start + e2e_s]; validity uses the narrowest window and only samples inside it, so it can fail to
see page-ins in a short decode but never invents them. `pagein_gb_widest` is the widest bracket, for diagnosis.
"""
import calendar
import glob
import json
import os
import statistics
import sys
import time

MIN_PAGEIN_GB = 1.0
CHEAP_RATIO = 0.85
FACTOR_STANDS_RATIO = 0.5


def epoch(ts):
    return calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ"))


def pagein_gb(samples, lo, hi, inner):
    """Pageins delta in GB between samples. inner: samples inside [lo, hi]; else the samples bracketing it."""
    if inner:
        pick = [s for s in samples if lo <= s["t"] <= hi]
        if len(pick) < 2:
            return None  # no two samples inside the window: unmeasured, not zero
        a, b = pick[0], pick[-1]
    else:
        before = [s for s in samples if s["t"] <= lo]
        after = [s for s in samples if s["t"] >= hi]
        if not before or not after:
            return None
        a, b = before[-1], after[0]
    return (b["pageins"] - a["pageins"]) * a["page_size"] / 1e9


def request_pageins(row, samples):
    ts = epoch(row["timestamp"])
    narrow = pagein_gb(samples, ts + 1 + row["ttft_s"], ts + row["e2e_s"], True)
    wide = pagein_gb(samples, ts + row["ttft_s"], ts + 1 + row["e2e_s"], False)
    return narrow, wide


def verdict(ratio):
    if ratio >= CHEAP_RATIO:
        return "offload stays cheap under pressure"
    if ratio <= FACTOR_STANDS_RATIO:
        return "oMLX factor stands"
    return "between: report both numbers"


def grade(rows_by_arm, samples):
    """rows_by_arm: {(model, arm): [rows]}. Returns one dict per (model, cell). A request with a null decode_tps
    (no output token count) is left out; null is not zero."""
    rows_by_arm = {k: [r for r in v if r["decode_tps"] is not None] for k, v in rows_by_arm.items()}
    out = []
    cells = sorted({(m, r["cell"]) for (m, _), rows in rows_by_arm.items() for r in rows})
    for model, cell in cells:
        free = [r for r in rows_by_arm.get((model, "free"), []) if r["cell"] == cell]
        press = [r for r in rows_by_arm.get((model, "pressure"), []) if r["cell"] == cell]
        scored = []
        for r in press:
            narrow, wide = request_pageins(r, samples)
            scored.append((r, narrow, wide))
        valid = [r for r, narrow, _ in scored if narrow is not None and narrow > MIN_PAGEIN_GB]
        res = {"model": model, "cell": cell, "n_free": len(free), "n_pressure": len(press),
               "n_pressure_valid": len(valid),
               "pagein_gb": [round(n, 2) if n is not None else None for _, n, _ in scored],
               "pagein_gb_widest": [round(w, 2) if w is not None else None for _, _, w in scored]}
        if free:
            res["free_decode_tps"] = statistics.median(r["decode_tps"] for r in free)
        if not free or not press:
            res["verdict"] = "invalid: missing arm"
        elif not valid:
            res["verdict"] = "invalid: pressure was not real"
        else:
            res["pressure_decode_tps"] = statistics.median(r["decode_tps"] for r in valid)
            res["ratio"] = res["pressure_decode_tps"] / res["free_decode_tps"]
            res["verdict"] = verdict(res["ratio"])
        out.append(res)
    return out


def load(directory):
    samples = [json.loads(l) for l in open(os.path.join(directory, "vmstat.jsonl"))]
    samples.sort(key=lambda s: s["t"])
    rows = {}
    for path in glob.glob(os.path.join(directory, "pressure-*.jsonl")):
        name = os.path.basename(path)[len("pressure-"):-len(".jsonl")]
        arm, model = name.split("-", 1)
        rows[(model, arm)] = [json.loads(l) for l in open(path)]
    return rows, samples


if __name__ == "__main__":
    print(json.dumps(grade(*load(sys.argv[1])), indent=1))

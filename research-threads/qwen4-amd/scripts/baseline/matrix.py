#!/usr/bin/env python3
"""Run the baseline perf matrix against one running server and append JSONL rows.
usage: matrix.py PORT TAG OUT.jsonl [--cells isl:conc,...] [--seeds 0,1,2] [--osl 256] [--meta k=v ...]"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
B = "$WORK"
ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("tag"); ap.add_argument("out")
ap.add_argument("--cells", default="1024:1,1024:8,1024:32,8192:1,8192:8,8192:32")
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--osl", type=int, default=256)
ap.add_argument("--meta", nargs="*", default=[])
a = ap.parse_args()
meta = dict(m.split("=", 1) for m in a.meta)
NP = {1: 16, 8: 48, 32: 128}
def metrics():
    txt = urllib.request.urlopen(f"http://localhost:{a.port}/metrics", timeout=10).read().decode()
    out = {}
    for line in txt.splitlines():
        m = re.match(r'(vllm:spec_decode_\w+?)(?:_total)?(\{[^}]*\})?\s+([0-9.e+]+)$', line)
        if m:
            key = m.group(1) + (re.sub(r'.*position="(\d+)".*', r'@\1', m.group(2)) if m.group(2) and "position" in m.group(2) else "")
            out[key] = out.get(key, 0) + float(m.group(3))
    return out
for cell in a.cells.split(","):
    isl, conc = map(int, cell.split(":"))
    for seed in map(int, a.seeds.split(",")):
        m0 = metrics()
        t0 = time.time()
        r = subprocess.run([f"{B}/scripts/bench.sh", a.port, a.tag, str(isl), str(a.osl), str(conc), str(NP[conc]), str(seed)], capture_output=True, text=True)
        m1 = metrics()
        f = f"{B}/results/bench-{a.tag}-{isl}-{a.osl}-c{conc}-s{seed}.json"
        row = {"cell": {"isl": isl, "osl": a.osl, "concurrency": conc, "seed": seed, "num_prompts": NP[conc]}, "config": a.tag, **meta}
        if r.returncode != 0 or not os.path.exists(f):
            row["status"] = "failed"; row["error_tail"] = (r.stdout + r.stderr)[-400:]
            print("FAILED", cell, seed, row["error_tail"][-200:], flush=True)
        else:
            d = json.load(open(f))
            g = lambda k: d.get(k)
            row["status"] = "ok"
            row["metrics"] = {k: g(k) for k in ["duration", "completed", "failed", "total_input_tokens", "total_output_tokens", "request_throughput", "output_throughput", "total_token_throughput",
                "mean_ttft_ms", "median_ttft_ms", "p90_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms", "p90_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "median_itl_ms", "p90_itl_ms", "p99_itl_ms", "mean_e2el_ms", "median_e2el_ms", "p99_e2el_ms"]}
            dm = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
            drafts = dm.get("vllm:spec_decode_num_drafts"); dt = dm.get("vllm:spec_decode_num_draft_tokens"); ac = dm.get("vllm:spec_decode_num_accepted_tokens")
            row["spec"] = None if not drafts else {"num_drafts": drafts, "num_draft_tokens": dt, "num_accepted_tokens": ac,
                "acceptance_rate": (ac / dt) if dt else None, "mean_acceptance_length": (1 + ac / drafts),
                "accepted_per_position": {k.split("@")[1]: v / drafts for k, v in dm.items() if "@" in k}}
            print("ok", cell, seed, row["metrics"]["output_throughput"], row["metrics"]["median_tpot_ms"], row["metrics"]["median_ttft_ms"], row["spec"] and row["spec"]["mean_acceptance_length"], flush=True)
        row["wall_clock_s"] = time.time() - t0
        open(a.out, "a").write(json.dumps(row) + "\n")

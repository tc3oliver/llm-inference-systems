"""Flag speed cells that overlapped foreign host load.

    python flag_cells.py HOST_LOAD.jsonl SPEED.jsonl [SPEED.jsonl ...] [--cpu 100] [--pad 10]

A cell is flagged when a process other than the server, the window server and the always-on node process was above --cpu
percent of one core in a host_load.sh sample within the cell's run window (+-pad seconds). Names only; no command lines.
"""
import argparse, collections, datetime, json

IGNORE = {"node", "omlx-server", "WindowServer", "python", "claude"}
p = argparse.ArgumentParser(); p.add_argument("load"); p.add_argument("speed", nargs="+")
p.add_argument("--cpu", type=float, default=100); p.add_argument("--pad", type=float, default=10)
a = p.parse_args()
H = [json.loads(l) for l in open(a.load)]
for f in a.speed:
    for line in open(f):
        r = json.loads(line)
        te = datetime.datetime.strptime(r["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
        hit = collections.Counter()
        for s in H:
            if te - (r["e2e_s"] or 0) - a.pad <= s["t"] <= te + a.pad:
                for x in s["top"].split(","):
                    n, _, v = x.rpartition(":")
                    if n not in IGNORE and float(v) > a.cpu:
                        hit[n] = max(hit[n], float(v))
        if hit:
            print(json.dumps({"file": f, "cell": r["cell"], "decode_tps": r["decode_tps"], "foreign_cpu_pct": dict(hit)}))

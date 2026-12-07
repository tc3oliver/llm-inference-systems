#!/usr/bin/env python3
"""Ordered kernel list of one steady decode step (the 3rd of the 8 profiled steps) for a scenario. usage: chain.py PROFILE_DIR SCENARIO OUT.csv"""
import csv, sys, json, importlib.util
spec = importlib.util.spec_from_file_location("ap", "$WORK/scripts/analyze_profile.py")
d, scen, out = sys.argv[1:4]
sys.argv = ["x", d]  # reuse segmentation via exec of the module top-level
import io, contextlib
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open(spec.origin).read(), ns)
names = [s["scenario"] for s in json.load(open(f"{d}/scenarios.json"))]
s = ns["seg"][names.index(scen)]; steps = ns["steps"][scen]
per = len(s) // steps
step = s[2 * per:3 * per]
w = csv.writer(open(out, "w", newline="")); w.writerow(["idx", "op", "dur_us", "kernel"])
for i, r in enumerate(step): w.writerow([i, ns["op_of"](r["Kernel_Name"]), round((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3, 2), r["Kernel_Name"][:120]])
print(len(step), "kernels in step; steps*per == len:", per * steps == len(s))

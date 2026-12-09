"""Collect the Triton fused-MoE kernel microbenchmark (benchmark_moe.py without --tune) into JSONL.

usage: python collect_micro.py EXPDIR TP OUT_JSONL
Reads micro/tp<TP>/r<rep>-<arm>.log and order.log under EXPDIR. One row per (rep, arm, M).
Isolation comes from order.log; config is the one benchmark_moe reported using.
"""
import ast, glob, json, os, re, sys

exp, tp, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = os.path.join(exp, "micro", f"tp{tp}")
iso = {}
for line in open(os.path.join(d, "order.log")):
    m = re.match(r"\[micro\] (\S+) end tp\d+ rep (\d+) arm (\S+) (CLEAN|CONTAMINATED)", line)
    if m:
        iso[(int(m[2]), m[3])] = (m[1], m[4])
rows = []
for f in sorted(glob.glob(os.path.join(d, "r*-*.log"))):
    m = re.match(r"r(\d+)-(default|tuned)\.log$", os.path.basename(f))
    if not m:
        continue
    rep, arm = int(m[1]), m[2]
    bs = cfg = None
    for line in open(f, errors="replace"):
        mb = re.match(r"Batch size: (\d+), config: (\{.*\})", line)
        if mb:
            bs, cfg = int(mb[1]), ast.literal_eval(mb[2])
        mk = re.match(r"Kernel time: ([\d.]+) us", line)
        if mk and bs is not None:
            end, isol = iso.get((rep, arm), (None, None))
            rows.append({"kind": "moe_kernel", "tp": int(tp), "rep": rep, "arm": arm, "M": bs,
                         "kernel_us": float(mk[1]), "config": cfg, "rep_end": end, "isolation": isol,
                         "image_id": "ef02453dcb40", "vllm": "0.35.0.dev0+g683f0b06219e",
                         "aiter": False, "dtype": "fp8_w8a8", "block_shape": [128, 128],
                         "E": 256, "topk": 8, "hidden": 2048, "shard_intermediate": 1024})
            bs = None
with open(out, "w") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")
print(out, len(rows), "rows")

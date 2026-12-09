"""gsm8k_collect.py OUT_DIR OUT_JSONL -- task #46. From gsm8k_ksplit_ab.sh's lm_eval sample logs, keep per item and run
only doc_id, the strict/flexible exact-match flags and a 12-character hash of the response (no text); plus one summary
row per run and paired comparisons (within-arm and cross-arm disagreement, exact McNemar p)."""
import glob
import hashlib
import json
import math
import os
import sys

d, outp = sys.argv[1], sys.argv[2]
runs = {}
for p in sorted(glob.glob(os.path.join(d, "gsm8k-*-*", "*", "samples_gsm8k_*.jsonl"))):
    i, arm = os.path.basename(os.path.dirname(os.path.dirname(p))).split("-")[1:3]
    items = {}
    with open(p) as f:
        for line in f:
            s = json.loads(line)
            resp = s["resps"][0][0] if s.get("resps") else ""
            items.setdefault(s["doc_id"], {})[s["filter"]] = (float(s["exact_match"]), hashlib.sha256(str(resp).encode()).hexdigest()[:12])
    runs[(int(i), arm)] = items


def mcnemar(a, b):
    n01 = sum(1 for k in a if a[k] == 1 and b[k] == 0); n10 = sum(1 for k in a if a[k] == 0 and b[k] == 1)
    n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


rows = []
for (i, arm), items in sorted(runs.items()):
    for doc, v in sorted(items.items()):
        rows.append({"kind": "item", "run": i, "arm": arm, "doc_id": doc, "strict": v["strict-match"][0],
                     "flexible": v["flexible-extract"][0], "resp_sha12": v["strict-match"][1]})
    rows.append({"kind": "run", "run": i, "arm": arm, "n": len(items),
                 "strict": sum(v["strict-match"][0] for v in items.values()) / len(items),
                 "flexible": sum(v["flexible-extract"][0] for v in items.values()) / len(items)})
keys = sorted(runs)
for x in range(len(keys)):
    for y in range(x + 1, len(keys)):
        A, B = runs[keys[x]], runs[keys[y]]
        for flt in ("strict-match", "flexible-extract"):
            a = {k: A[k][flt][0] for k in A}; b = {k: B[k][flt][0] for k in A}
            n01, n10, p = mcnemar(a, b)
            rows.append({"kind": "pair", "a": f"{keys[x][0]}-{keys[x][1]}", "b": f"{keys[y][0]}-{keys[y][1]}", "filter": flt,
                         "a_only": n01, "b_only": n10, "mcnemar_p": p,
                         "same_response": sum(A[k][flt][1] == B[k][flt][1] for k in A)})
with open(outp, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
for r in rows:
    if r["kind"] != "item":
        print(r)

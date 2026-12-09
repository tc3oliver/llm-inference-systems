"""Rank the num_warps=1, BM*BN>=128*256 family among all configs a TP1 journal timed.
usage: family_rank.py BENCHMARK_MOE_PY TRITON_DIR  (the unpruned file: the journal indexes its space)"""
import ast, json, sys
from itertools import product
src = open(sys.argv[1]).read(); tree = ast.parse(src)
want = {"get_rocm_tuning_space", "prune_rocm_search_space", "prune_rocm_configs", "need_split_k", "merge_unique_dicts"}
ns = {"on_cdna": lambda: True, "on_rdna": lambda: False, "WMMA_TILE": 16}
exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want], []), "f", "exec"), ns)
sp = ns["get_rocm_tuning_space"](False); keys, vals = zip(*sp.items())
cs = [dict(zip(keys, v)) for v in product(*vals)]
cs = [c for c in cs if (c["BLOCK_SIZE_N"] % 128 == 0 or 128 % c["BLOCK_SIZE_N"] == 0) and (c["BLOCK_SIZE_K"] % 128 == 0 or 128 % c["BLOCK_SIZE_K"] == 0)]
fam = lambda c: c["BLOCK_SIZE_M"] * c["BLOCK_SIZE_N"] >= 128 * 256 and c["num_warps"] == 1
out = {}
for bs in [16, 128, 1024, 4096]:
    space = ns["prune_rocm_search_space"](bs, 1024, 2048, cs, False, 8)
    t = {}
    for l in open(f"{sys.argv[2]}/tp1-bs{bs}.journal.jsonl"):
        r = json.loads(l)
        if r["state"] == "ok": t[r["idx"]] = r["t"]
    order = sorted(t, key=t.get); rank = {i: k for k, i in enumerate(order)}
    fi = [i for i in t if fam(space[i])]
    best = t[order[0]]
    out[bs] = {"space": len(space), "timed": len(t), "family_in_space": sum(fam(c) for c in space),
               "family_timed": len(fi),
               "family_best_pct_rank": round(100 * min(rank[i] for i in fi) / len(t), 1) if fi else None,
               "family_slowdown_vs_best": [round(min(t[i] for i in fi) / best, 1), round(max(t[i] for i in fi) / best, 1)] if fi else None}
print(json.dumps(out))

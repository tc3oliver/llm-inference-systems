"""Check the pruning rule on the PR file (main + change) without importing vLLM.
usage: verify_prune.py PR_BENCHMARK_MOE_PY TRITON_DIR OUT_JSON"""
import ast, glob, json, os, sys
from itertools import product
src = open(sys.argv[1]).read(); tree = ast.parse(src)
want = {"get_rocm_tuning_space", "prune_rocm_search_space", "prune_rocm_configs", "need_split_k", "merge_unique_dicts"}
ns = {"on_cdna": lambda: True, "on_rdna": lambda: False, "WMMA_TILE": 16}
exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want], []), "pr", "exec"), ns)
pr = ns["get_rocm_tuning_space"](False); keys, vals = zip(*pr.items())
cs = [dict(zip(keys, v)) for v in product(*vals)]
cs = [c for c in cs if (c["BLOCK_SIZE_N"] % 128 == 0 or 128 % c["BLOCK_SIZE_N"] == 0) and (c["BLOCK_SIZE_K"] % 128 == 0 or 128 % c["BLOCK_SIZE_K"] == 0)]
T = sys.argv[2]
crashed = []
for j in glob.glob(f"{T}/tp1-bs*.journal.jsonl"):
    for l in open(j):
        r = json.loads(l)
        if r["state"] == "crashed" and r["config"] not in crashed:
            crashed.append(r["config"])
repro_crash = [  # standalone repro matrix, configs that aborted
    {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1, "num_warps": 1, "num_stages": 2, "waves_per_eu": 0},
    {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1, "num_warps": 1, "num_stages": 2, "waves_per_eu": 1},
    {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 1, "num_stages": 2, "waves_per_eu": 0}]
best = {}
for f in glob.glob(f"{T}/tp1-bs*/*.json") + glob.glob(f"{T}/tp1/*.json"):
    for k, v in json.load(open(f)).items():
        if k != "triton_version":
            best[int(k)] = v
# A journal "crashed" mark means a config started and never finished: an LLVM abort,
# or the container being stopped mid-config (relaunch/requeue). Only the first is a
# compiler crash; the LLVM-abort family is the one the abort log names.
fam = lambda c: c["BLOCK_SIZE_M"] * c["BLOCK_SIZE_N"] >= 128 * 256 and c["num_warps"] == 1
other = [c for c in crashed if not fam(c)]
crashed = [c for c in crashed if fam(c)]
norm0 = lambda c: json.dumps(c, sort_keys=True)
crashed = list({norm0(c): c for c in crashed + repro_crash}.values())  # dedupe by full config
out = {"crash_configs": len(crashed), "other_unfinished": len(other), "per_bs": {}}
for bs in [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]:
    sp = ns["prune_rocm_search_space"](bs, 1024, 2048, cs, False, 8)
    norm = lambda c: {k: c[k] for k in keys}
    spn = [norm(c) for c in sp]
    out["per_bs"][bs] = {"space": len(sp),
                         "crash_configs_in_space": sum(norm(c) in spn for c in crashed),
                         "other_unfinished_in_space": sum(norm(c) in spn for c in other),
                         "tuned_best_in_space": (norm(best[bs]) in spn) if bs in best else None}
json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps(out))

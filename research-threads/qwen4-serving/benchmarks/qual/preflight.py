"""Pre-flight for the final P/N/B/I comparison: fail when the arms differ in anything but what they intentionally differ in.

  python preflight.py --arms P N B I [--expect-i-sha SHA]     (env as in final-ab.sh, from local.env)
Intended differences: P -> N is the upstream version (omlx source) only; N -> B is the settings in BSET only
(scheduler.max_concurrent_requests, cache.hot_cache_max_size); B -> I is the source tree only, plus any declared
BENCH_I_SET / BENCH_I_MODEL_SET. Everything else must match: model files (same directory, same index and config
hash), every settings.json and model_settings.json key not listed above, the MLX/mlx-lm/mlx-vlm package versions,
the loadgen and scenario files, and the seeds (set by final-ab.sh per round, the same for all arms).
Builds settings with prep_base.py into throwaway directories; starts no server and touches no GPU.
"""
import argparse, hashlib, json, os, pathlib, shlex, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
BENCH = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="+", default=["P", "N", "B", "I"])
ap.add_argument("--expect-i-sha")
a = ap.parse_args()
E = os.environ
prod = pathlib.Path(E["BENCH_PROD_ROOT"])
rel = prod / os.readlink(prod / "current")
model = pathlib.Path(E["BENCH_MODEL_PATH"])
BSET = "scheduler.max_concurrent_requests=8 cache.hot_cache_max_size=4GB"
TREES = {"P": rel, "N": pathlib.Path(E["BENCH_WT_NEXT"]), "B": pathlib.Path(E["BENCH_WT_NEXT"]), "F": pathlib.Path(E.get("BENCH_WT_F", "")),
         "I": pathlib.Path(E.get("BENCH_WT_I", ""))}
SETS = {"P": "", "N": "", "B": BSET, "F": BSET, "I": (BSET + " " + E.get("BENCH_I_SET", "")).strip()}
MSETS = {"I": E.get("BENCH_I_MODEL_SET", "")}


def py(t):
    return t / ".venv/bin/python"


def sh(*c):
    return subprocess.run(c, capture_output=True, text=True).stdout.strip()


def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, p + k + ".")
        else:
            yield p + k, v


info = {}
for arm in a.arms:
    t = TREES[arm]
    if not (py(t).exists() or arm == "P"):
        sys.exit(f"arm {arm}: no venv at {t}")
    tmp = tempfile.mkdtemp(prefix="preflight-", dir=E["BENCH_SCRATCH"])
    cmd = [str(py(rel)), str(BENCH / "prep_base.py"), tmp, "--release-dir", str(rel), "--model-path", str(model)]
    for kv in SETS[arm].split():
        cmd += ["--set", kv]
    for kv in MSETS.get(arm, "").split():
        cmd += ["--model-set", kv]
    subprocess.run(cmd, check=True, capture_output=True)
    s = dict(flat(json.load(open(tmp + "/settings.json"))))
    ms = dict(flat(json.load(open(tmp + "/model_settings.json"))))
    for k in list(s):  # per-run paths and credentials are not configuration
        if any(w in k for w in ("dir", "api_key", "secret", "token", "model_dirs", "aliases")):
            s.pop(k)
    ver = json.loads(sh(str(py(t if arm != "P" else rel)), "-c",
                        "import json,importlib.metadata as m;print(json.dumps({p:m.version(p) for p in ('mlx','mlx-metal','mlx-lm','mlx-vlm','transformers','numpy')}))"))
    src = t / "src" if arm == "P" else t
    info[arm] = {"settings": s, "model_settings": ms, "versions": ver, "sha": sh("git", "-C", str(src), "rev-parse", "HEAD"),
                 "head": sh("git", "-C", str(src), "log", "-1", "--format=%h %s")[:70]}
    subprocess.run(["rm", "-rf", tmp])

fails = []
chk = lambda ok, msg: (None if ok else fails.append(msg))


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


model_files = {f: sha(model / f) for f in ("model.safetensors.index.json", "config.json", "tokenizer_config.json") if (model / f).exists()}
rev = [l for l in open(model / "REVISION-HPCP16.txt") if l.startswith("REVISION")] if (model / "REVISION-HPCP16.txt").exists() else []
tools = {f: sha(BENCH / f) for f in ("loadgen.py", "scenarios.yaml")}


def declared(arm):  # keys an arm may differ in, relative to its predecessor
    return {"P>N": set(), "N>B": {"scheduler.max_concurrent_requests", "cache.hot_cache_max_size"},
            "B>I": {kv.split("=")[0] for kv in SETS["I"].split()} - {"scheduler.max_concurrent_requests", "cache.hot_cache_max_size"},
            "N>F": {"scheduler.max_concurrent_requests", "cache.hot_cache_max_size"}, "B>F": set()}


order = [x for x in ["P", "N", "B", "F", "I"] if x in a.arms]
for prev, cur in zip(order, order[1:]):
    allowed = declared(cur).get(f"{prev}>{cur}", set())
    ps, cs = info[prev]["settings"], info[cur]["settings"]
    for k in sorted(set(ps) | set(cs)):
        if ps.get(k) != cs.get(k) and k not in allowed:
            fails.append(f"{prev}->{cur}: setting {k} differs unintentionally ({ps.get(k)!r} vs {cs.get(k)!r})")
    pm, cm = info[prev]["model_settings"], info[cur]["model_settings"]
    allow_m = {kv.split("=")[0] for kv in MSETS.get(cur, "").split()}
    for k in sorted(set(pm) | set(cm)):
        if pm.get(k) != cm.get(k) and k not in allow_m:
            fails.append(f"{prev}->{cur}: model setting {k} differs unintentionally ({pm.get(k)!r} vs {cm.get(k)!r})")
    if info[prev]["versions"] != info[cur]["versions"]:
        fails.append(f"{prev}->{cur}: dependency versions differ {info[prev]['versions']} vs {info[cur]['versions']}")
chk(info.get("N") is None or info["N"]["sha"] != info["P"]["sha"], "N and P are the same source (no upstream change)")
if "B" in info and "N" in info:
    chk(info["B"]["sha"] == info["N"]["sha"], "B must be the N source tree (settings-only)")
if "I" in info:
    chk(info["I"]["sha"] != info.get("B", info["N"])["sha"], "I equals B: no code difference")
    chk(not a.expect_i_sha or info["I"]["sha"].startswith(a.expect_i_sha), f"I is {info['I']['sha'][:8]}, expected {a.expect_i_sha}")
    dirty = sh("git", "-C", str(TREES["I"]), "status", "--porcelain")
    chk(not dirty, f"I tree has uncommitted changes: {dirty[:80]!r}")
print(json.dumps({"arms": {k: {"sha": v["sha"][:8], "head": v["head"], "mc": v["settings"].get("scheduler.max_concurrent_requests"),
                              "hot_cache": v["settings"].get("cache.hot_cache_max_size"), "mlx": v["versions"]["mlx"]} for k, v in info.items()},
                  "model_files": model_files, "model_revision": rev[0].split(":")[1].strip() if rev else None, "tools": tools,
                  "same_seed_all_arms": "BENCH_SEED set per round by final-ab.sh", "fails": fails}, indent=1))
sys.exit(1 if fails else 0)

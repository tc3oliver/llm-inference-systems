"""Per-layer gathered QSA decode: bf16 vs affine8/affine4 K/V. Interleaved arms. Usage: decode_bench.py N_TOKENS"""
import sys, time, json, statistics, importlib
import mlx.core as mx
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
compat.apply_mlx_vlm_qwen4_exp_compat_patch()
q = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
N = int(sys.argv[1]); iters = 200; layers = 10
mx.random.seed(0)
dt = mx.bfloat16
K = mx.random.normal((1, 2, N, 256)).astype(dt); V = mx.random.normal((1, 2, N, 256)).astype(dt)
pool = mx.random.normal((1, N // 4, 128)).astype(dt)
iq = mx.random.normal((1, 1, 4, 128)).astype(dt)
Q = mx.random.normal((1, 16, 1, 256)).astype(dt)
sys.path.insert(0, ".")
from gather_dequant import gather_dequant_kv
_orig = q._gather_qsa_kv
_stash = {}
def _fused(kv, indices, quantized_kv, group_size, bits, dtype):
    if not quantized_kv or FUSED[0] is False: return _orig(kv, indices, quantized_kv, group_size, bits, dtype)
    if "k" not in _stash:   # first call is K; fetch V from the arm's table
        _stash["k"] = True
        ko, vo = gather_dequant_kv(kv, ARM_V[0], indices, bits, dtype); _stash["v"] = vo; return ko
    del _stash["k"]; return _stash.pop("v")
q._gather_qsa_kv = _fused
FUSED = [False]; ARM_V = [None]
def qz(x, bits): return mx.quantize(x, group_size=64, bits=bits)
arms = {"bf16": (K, V, {}), "affine8": (qz(K, 8), qz(V, 8), dict(kv_group_size=64, kv_bits=8)),
        "affine4": (qz(K, 4), qz(V, 4), dict(kv_group_size=64, kv_bits=4))}
arms["fused8"] = (*arms["affine8"][:2], arms["affine8"][2]); arms["fused4"] = (*arms["affine4"][:2], arms["affine4"][2])
def run(arm):
    k, v, kw = arms[arm]
    FUSED[0] = arm.startswith("fused"); ARM_V[0] = v; _stash.clear()
    outs = [q.contiguous_causal_gathered_qsa_decode(Q, k, v, iq, pool, num_query_heads=16, num_key_value_heads=2,
        head_dim=256, indexer_head_dim=128, compress_ratio=4, token_budget=2048, **kw) for _ in range(layers)]
    mx.eval(outs); return outs
for a in arms: run(a); run(a)
t = {a: [] for a in arms}
for _ in range(iters):
    for a in arms:
        s = time.perf_counter(); run(a); t[a].append((time.perf_counter() - s) * 1e3)
ref = run("bf16")[0].astype(mx.float32)
res = {"tokens": N, "layers_per_call": layers}
for a in arms:
    o = run(a)[0].astype(mx.float32)
    res[a] = {"median_ms_10layers": round(statistics.median(t[a]), 3), "p10": round(sorted(t[a])[iters // 10], 3),
              "rel_err": round(float(mx.linalg.norm(o - ref) / mx.linalg.norm(ref)), 5)}
print(json.dumps(res))

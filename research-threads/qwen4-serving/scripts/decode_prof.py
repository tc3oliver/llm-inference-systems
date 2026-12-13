"""In-process batched decode profile (no HTTP, prefill outside the timed window), real BatchGenerator + MTP loop.
usage: decode_prof.py <model_dir> <out.jsonl> <mode: plain|ops|ablate=NAME> <B> <ctx> <depth> <tokens_per_row> [<B> <ctx> <depth> <ntok> ...]
plain: wall time of decode only. ops: sync (mx.eval) before/after each module -> per-module seconds (adds bubbles).
ablate=moe|gdn|qsa_attn|ple: module returns zeros (differences vs plain). depth 0 = MTP off."""
import sys, json, time, glob, collections, os
import mlx.core as mx
model_dir, out_path, mode = sys.argv[1:4]
cells = [tuple(int(x) for x in sys.argv[i:i + 4]) for i in range(4, len(sys.argv), 4)]
maxdepth = max(c[2] for c in cells)
from omlx.model_settings import ModelSettings
from omlx.utils.model_loading import maybe_apply_pre_load_patches
from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load, VLMModelAdapter
from pathlib import Path
# MTP-off cells and MTP cells need different loads (flag is captured at load); one process = one depth class.
mtp_on = maxdepth > 0
ms = ModelSettings(); ms.mtp_enabled = mtp_on; ms.qwen4_ple_ssd_offload = False
if mtp_on: ms.mtp_fixed_depth = maxdepth
maybe_apply_pre_load_patches(model_dir, model_settings=ms, for_vlm=True)
from mlx_vlm.utils import load as vlm_load
with _force_qwen4_exp_sanitize_on_load(Path(model_dir)):
    model, proc = vlm_load(model_dir, lazy=False)
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
adapter = VLMModelAdapter(model)
lm = model.language_model
bb = lm.model

# prompt text: public repo markdown, distinct slice per row
root = os.environ["CORPUS_ROOT"]
text = "\n\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(root + "/**/*.md", recursive=True)))
ids_all = tok.encode(text)
print("corpus tokens", len(ids_all), flush=True)

acc = collections.defaultdict(float); cnt = collections.defaultdict(int)
evals = {"n": 0}
def wrap(cls, name):
    orig = cls.__call__
    def call(self, *a, **k):
        ins = [x for x in list(a) + list(k.values()) if isinstance(x, mx.array)]
        if ins: mx.eval(*ins)
        t = time.perf_counter()
        out = orig(self, *a, **k)
        flat = [x for x in (out if isinstance(out, (tuple, list)) else [out]) if isinstance(x, mx.array)]
        if flat: mx.eval(*flat)
        acc[name] += time.perf_counter() - t; cnt[name] += 1
        return out
    cls.__call__ = call
def stub(cls):
    def call(self, x, *a, **k): return mx.zeros_like(x)
    cls.__call__ = call
layer0 = bb.layers[0]
print("layer0 keys", list(layer0.keys()), flush=True)
done = set()
def instrument(layer, attr, name, fn):
    if attr in layer:
        c = type(layer[attr]); 
        if c in done: return
        done.add(c); fn(c, name) if fn is wrap else fn(c)
if mode == "ops":
    for layer in bb.layers:
        for attr, name in (("ple", "ple"), ("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_mlp"),
                           ("linear_attn", "gdn"), ("self_attn", "qsa_attn"), ("mlp", "moe")):
            instrument(layer, attr, name, wrap)
    for attr, name in (("mtp", "mtp_head"),):
        m = getattr(lm, attr, None) or getattr(model, attr, None)
        if m is not None and type(m) not in done: done.add(type(m)); wrap(type(m), name)
elif mode.startswith("ablate="):
    for t in mode.split("=")[1].split(","):
        attr = {"ple": "ple", "moe": "mlp", "gdn": "linear_attn", "qsa_attn": "self_attn"}[t]
        for layer in bb.layers: instrument(layer, attr, t, lambda c, n=None: stub(c))
elif mode == "union":
    UN = collections.defaultdict(list)   # layer -> list of (B,k) index arrays per call
    for li, layer in enumerate(bb.layers):
        m = layer["mlp"]
        def mk(li):
            def call(self, x, *a, **k):
                out = type(self).__mro__[1].__call__(self, x, *a, **k)
                g = mx.softmax(self.gate(x), axis=-1, precise=True); kk = self.top_k
                ind = mx.argpartition(g, kth=-kk, axis=-1)[..., -kk:]
                UN[li].append(ind.reshape(-1, kk)); return out
            return call
        m.__class__ = type(type(m).__name__ + "_U", (type(m),), {"__call__": mk(li)})
_ev, _ae = mx.eval, mx.async_eval
def ev(*a, **k): evals["n"] += 1; return _ev(*a, **k)
def aev(*a, **k): evals["n"] += 1; return _ae(*a, **k)
if mode == "plain": mx.eval, mx.async_eval = ev, aev

from mlx_lm.generate import BatchGenerator
stage = collections.defaultdict(float); stagen = collections.defaultdict(int)
if depth_on := (maxdepth > 0 and mode in ("plain", "ablate=none")):
    import omlx.patches.mlx_lm_mtp.batch_generator as bgm
    def timed(name):
        orig = getattr(bgm, name)
        def f(*a, **k):
            t = time.perf_counter(); r = orig(*a, **k); stage[name] += time.perf_counter() - t; stagen[name] += 1; return r
        setattr(bgm, name, f)
    for n in ("_run_verify_cycle_batched", "_run_verify_cycle_chain", "_call_backbone", "_call_backbone_captured",
              "_chain_next_drafts", "_chain_rollback", "_rollback_after_reject", "_verify_stochastic", "_greedy_targets"):
        if hasattr(bgm, n): timed(n)
import subprocess, re
def swap():
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    g = lambda k: int(re.search(k + r":\s+(\d+)", o).group(1))
    return g("Swapins"), g("Swapouts")
def run(B, ctx, depth, ntok):
    prompts = [ids_all[(i * 20011) % max(1, len(ids_all) - ctx - 1):][:ctx] for i in range(B)]
    assert all(len(p) == ctx for p in prompts), "corpus too short"
    bg = BatchGenerator(model=adapter, max_tokens=ntok * 4 + 64, stop_tokens=None, completion_batch_size=B,
                        prefill_batch_size=B, prefill_step_size=2048, sampler=lambda x: mx.argmax(x, axis=-1))
    uids = bg.insert(prompts)
    got = collections.Counter()
    def step():
        _, gen = bg.next(); 
        for r in gen: got[r.uid] += 1
        return len(gen)
    t_pre = time.perf_counter()
    while any(got[u] == 0 for u in uids): step()
    t_pre = time.perf_counter() - t_pre
    warm = 24
    while min(got[u] for u in uids) < warm: step()
    base = {u: got[u] for u in uids}
    acc.clear(); cnt.clear(); evals["n"] = 0; stage.clear(); stagen.clear(); UN.clear() if mode == 'union' else None
    mx.reset_peak_memory(); sw0 = swap()
    calls = 0; toks = 0; per = []
    t0 = time.perf_counter()
    while min(got[u] - base[u] for u in uids) < ntok:
        s = time.perf_counter(); n = step(); per.append((time.perf_counter() - s, n)); toks += n; calls += 1
    dt = time.perf_counter() - t0
    sw1 = swap(); mem = dict(active_gb=round(mx.get_active_memory() / 2**30, 2), peak_gb=round(mx.get_peak_memory() / 2**30, 2), cache_gb=round(mx.get_cache_memory() / 2**30, 2))
    bg.close(); mx.clear_cache()
    r = dict(mode=mode, B=B, ctx=ctx, depth=depth, tokens=toks, calls=calls, seconds=round(dt, 4),
             agg_tok_s=round(toks / dt, 2), tpot_ms=round(1000 * dt / (toks / B), 3), tok_per_call=round(toks / calls, 2),
             evals_per_call=round(evals["n"] / calls, 2), prefill_s=round(t_pre, 1), cell_mem=mem, swapin_pages=sw1[0] - sw0[0], swapout_pages=sw1[1] - sw0[1])
    if mode == "ops":
        r["ops_ms_per_token_row"] = {k: round(1000 * v / (toks / B), 3) for k, v in acc.items()}
        r["modcalls"] = dict(cnt)
        r["other_ms_per_token_row"] = round(1000 * (dt - sum(acc.values())) / (toks / B), 3)
    if stage: r["stage_ms_per_token_row"] = {k: round(1000 * v / (toks / B), 3) for k, v in stage.items()}; r["stage_calls"] = dict(stagen)
    if mode == "union":
        import numpy as np, random
        rng = random.Random(0); out = {}
        per_layer = []
        for li, L in UN.items():
            arr = [np.array(x) for x in L]          # each (rows,k); rows == B for T=1 steps
            arr = [a for a in arr if a.shape[0] == B]
            per_layer.append(arr)
        res = {}
        for n in range(1, B + 1):
            tot = 0; cntl = 0
            for arr in per_layer:
                for a in arr[:: max(1, len(arr) // 40)]:
                    for _ in range(4):
                        rows = rng.sample(range(B), n); tot += len(set(a[rows].ravel().tolist())); cntl += 1
            res[n] = round(tot / cntl, 2)
        r["unique_experts_per_layer_by_rows"] = res
    return r
res = []
for B, ctx, depth, ntok in cells:
    r = run(B, ctx, depth, ntok); print(json.dumps(r), flush=True)
    with open(out_path, "a") as f: f.write(json.dumps(r) + "\n")

# The stale-pads check inside real forwards of a qwen4_exp model built to the
# production dimensions (40 layers, 10 attention, head_dim 256, indexer budget
# 2048). Random weights, 8 experts instead of 256, vocab 4096: not the real model.
import json, random, statistics, sys, time, types
import mlx.core as mx
from mlx.utils import tree_flatten
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from omlx.patches import qwen35_padded_row_attention as mod
mod.apply_qwen35_padded_row_attention_patch()
import mlx_vlm.models.qwen4_exp as Q
import mlx_vlm.models.qwen4_exp.language as L

CONFIG, MODE = sys.argv[1], sys.argv[2]
raw = json.load(open(CONFIG)); d = dict(raw.get("text_config", raw))
d.update(num_experts=8, vocab_size=4096, ple_layer_ids=[])
t = Q.TextConfig.from_dict(d)
root = types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2),
    image_token_id=4000, video_token_id=4001, vision_start_token_id=3998)
mx.random.seed(0)
model = L.LanguageModel(t, root); model.set_dtype(mx.bfloat16)
gib = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 2**30
assert gib < 9, f"model too large: {gib:.1f} GiB"
mx.eval(model.parameters())
fa = [i for i, l in enumerate(model.layers) if not l.is_linear]

rng = random.Random(3)
tok = lambda r, n: mx.array([[rng.randrange(2, 3900) for _ in range(n)] for _ in range(r)])
def fill(n):
    c = model.make_cache()
    for i in range(0, n, 1024):
        out = model(tok(1, min(1024, n - i)), cache=c); mx.eval(out.logits, [x.state for x in c])
    return c
def batch_of(lengths):
    return [type(layer[0]).merge(list(layer)) for layer in zip(*[fill(n) for n in lengths])]
def held(batch):
    return sum(getattr(batch[i], "_qwen3_5_decode_left_padding", None) is not None for i in fa)
def run(batch, block, **kw):
    out = model(block, cache=batch, **kw); mx.eval(out.logits); return out
def rollback_then_decode(batch):
    rows = int(batch[fa[0]].left_padding.shape[0])
    out = run(batch, tok(rows, 3), return_hidden=True)
    model.rollback_speculative_cache(batch, out.gdn_states, [2, 0, 1, 2, 0, 1, 2, 0][:rows], 3)
    step = tok(rows, 1); run(batch, step); return step

def noop(cache): pass
def memo(cache):  # the version at 0d2a4379
    pads = getattr(cache, "_qwen3_5_decode_left_padding", None)
    if pads is None: return
    left = getattr(cache, "left_padding", None)
    if isinstance(left, mx.array):
        if cache.__dict__.get("_bench_checked") is left: return
        if list(pads) == left.tolist():
            cache.__dict__["_bench_checked"] = left; return
    delattr(cache, "_qwen3_5_decode_left_padding")
current = mod._drop_stale_decode_pads

calls = []
def timed(fn):
    def check(cache):
        had = getattr(cache, "_qwen3_5_decode_left_padding", None) is not None
        t0 = time.perf_counter(); fn(cache); calls.append((had, (time.perf_counter() - t0) * 1e6))
    return check

def pipelined(batch, step, steps):
    """Build each decode step while the previous one is still on the GPU."""
    prev = model(step, cache=batch).logits; mx.async_eval(prev)
    for _ in range(steps):
        nxt = model(step, cache=batch).logits; mx.async_eval(nxt); mx.eval(prev); prev = nxt
    mx.eval(prev)

def summary(label):
    with_pads = sorted(us for had, us in calls if had)
    if not with_pads:
        print(f"{label:44s} check calls={len(calls)}  with stored pads=0"); return
    q = lambda p: with_pads[min(len(with_pads) - 1, int(p * len(with_pads)))]
    print(f"{label:44s} with stored pads={len(with_pads):4d}  median {q(.5):6.1f} us  p99 {q(.99):7.1f} us  max {with_pads[-1]:9.1f} us")

print(f"params {gib:.1f} GiB, attention layers {len(fa)}")
if MODE == "sync":
    mod._drop_stale_decode_pads = timed(current)
    for label, lengths in (("short (padded width <= 1.5K)", (200, 300, 500, 700, 900, 1100, 1300, 1500)),
                           ("long (6K-12K)", (6000, 6500, 7000, 8000, 9000, 10000, 11000, 12000))):
        batch = batch_of(lengths); step = rollback_then_decode(batch)
        print(f"-- {label}: layers holding pads after rollback+decode: {held(batch)}/{len(fa)}")
        calls.clear(); pipelined(batch, step, 32); summary("decode x32, previous step in flight")
        calls.clear(); out = run(batch, tok(8, 3), return_hidden=True); summary("verify window")
        model.rollback_speculative_cache(batch, out.gdn_states, [1] * 8, 3)
    batch = batch_of((200, 300, 500)); step = rollback_then_decode(batch)
    extra = batch_of((400,))
    for a, b in zip(batch, extra): a.extend(b)
    calls.clear(); pipelined(batch, tok(4, 1), 8); summary("first decodes after a join")
else:
    ARMS = {"main (no check)": noop, "PR with memo": memo, "PR without memo": current}
    def measure(fn):
        mx.random.seed(1); rng.seed(3)
        batch = batch_of((200, 300, 500, 700, 900, 1000, 1100, 1200)); step = rollback_then_decode(batch)
        assert held(batch) == len(fa), held(batch)
        mod._drop_stale_decode_pads = fn
        pipelined(batch, step, 5)
        t0 = time.perf_counter(); pipelined(batch, step, 100); dt = time.perf_counter() - t0
        mod._drop_stale_decode_pads = current
        return 101 / dt
    names = list(ARMS); measure(current); res = {n: [] for n in names}
    for r in range(6):
        for n in names[r % 3:] + names[:r % 3]:
            res[n].append(measure(ARMS[n]))
    for n in names:
        diff = [(1000 / a - 1000 / b) for a, b in zip(res[n], res[names[0]])]
        print(f"{n:18s} median {statistics.median(res[n]):6.1f} steps/s  range {min(res[n]):.1f}-{max(res[n]):.1f}  paired vs main {statistics.median(diff):+.3f} ms/step")
print(f"peak memory {mx.get_peak_memory() / 2**30:.1f} GiB")

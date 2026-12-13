# Decode steps/s of a left-padded qwen4_exp batch whose attention layers all hold
# decode pads. Arms differ only in the stale-pads check (same process, same build).
import random, statistics, sys, time
import mlx.core as mx
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from omlx.patches import qwen35_padded_row_attention as mod
mod.apply_qwen35_padded_row_attention_patch()
import mlx_vlm.models.qwen4_exp.language as L
from test_mlx_vlm_qwen4_exp_compat import _tiny_config

LAYERS, ROWS, STEPS, ROUNDS = 40, 8, 200, 9
cfg = _tiny_config("qwen_sparse_attention"); t = cfg.text_config
t.num_hidden_layers = LAYERS
t.layer_types = ["qwen_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(LAYERS)]
t.ple_layer_ids = []; t.indexer_budget = 4096; t.max_position_embeddings = 4096
mx.random.seed(0)
model = L.LanguageModel(t, cfg); mx.eval(model.parameters())
fa = [i for i, l in enumerate(model.layers) if not l.is_linear]

def state():
    rng = random.Random(3)
    tok = lambda r, n: mx.array([[rng.randrange(2, 64) for _ in range(n)] for _ in range(r)])
    rows = []
    for n in (20, 30, 40, 50, 60, 70, 80, 90):
        c = model.make_cache(); mx.eval(model(tok(1, n), cache=c).logits); rows.append(c)
    batch = [type(layer[0]).merge(list(layer)) for layer in zip(*rows)]
    out = model(tok(ROWS, 3), cache=batch, return_hidden=True); mx.eval(out.logits)
    model.rollback_speculative_cache(batch, out.gdn_states, [2, 0, 1, 2, 0, 1, 2, 0], 3)
    step = tok(ROWS, 1); mx.eval(model(step, cache=batch).logits)
    held = sum(getattr(batch[i], "_qwen3_5_decode_left_padding", None) is not None for i in fa)
    assert held == len(fa), (held, len(fa))
    return batch, step

def no_memo(cache):
    pads = getattr(cache, mod._PADS_ATTR, None)
    if pads is not None and list(pads) != cache.left_padding.tolist():
        delattr(cache, mod._PADS_ATTR)

original = mod._drop_stale_decode_pads
ARMS = {"main (no check)": lambda cache: None, "PR": original, "PR without memo": no_memo}
def measure(fn):
    mod._drop_stale_decode_pads = fn
    batch, step = state()
    for _ in range(20):
        mx.eval(model(step, cache=batch).logits)
    t0 = time.perf_counter()
    for _ in range(STEPS):
        out = model(step, cache=batch); mx.eval(out.logits)
    dt = time.perf_counter() - t0
    return STEPS / dt, out.logits

names = list(ARMS)
measure(original)
res = {n: [] for n in names}; logits = {}
for r in range(ROUNDS):
    for n in names[r % 3:] + names[:r % 3]:
        sps, logits[n] = measure(ARMS[n]); res[n].append(sps)
print(f"layers={LAYERS} full_attention={len(fa)} rows={ROWS} steps={STEPS} rounds={ROUNDS}")
base = res["main (no check)"]
for n in names:
    med = statistics.median(res[n])
    paired = [(1e6 / a) - (1e6 / b) for a, b in zip(res[n], base)]
    print(f"{n:18s} median {med:7.1f} steps/s  range {min(res[n]):.1f}-{max(res[n]):.1f}  "
          f"paired extra vs main {statistics.median(paired):+7.1f} us/step  "
          f"same logits: {mx.array_equal(logits[n], logits['main (no check)']).item()}")

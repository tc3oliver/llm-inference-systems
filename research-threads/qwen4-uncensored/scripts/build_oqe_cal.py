"""oQ4e build with the calibration mix of data/oqe-cal-mix-v1.json (imatrix and refine), micro-batch pinned.

Usage: build_oqe_cal.py SOURCE_DIR OUTPUT_DIR NEW_IMATRIX_NPZ CALIBRATION_NPZ [MICRO_BATCH]

Everything is as in build_oqe.py (level 4, enhanced, MTP kept, 1,024 x 512 imatrix, refine on) except: the imatrix cache path must not exist (one
collection runs on the overlay, backbone and MTP statistics together); a quarter of the imatrix rows and of the refine rows are replaced by rows of the
calibration split at the recorded positions; the micro-batch is pinned (default 8) and the memory-chosen value is printed. The cache sidecar records
the shipped calibration file's hash because the loader is patched below it; the mix manifest is the record of what was used.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import omlx
import omlx.oq as oq
from omlx.oq import quantize_oq_streaming

src, out, cache, cal_npz = sys.argv[1:5]
micro = int(sys.argv[5]) if len(sys.argv) > 5 else 8
if Path(cache).exists():
    sys.exit("imatrix cache path exists; refusing to reuse statistics from another calibration")
mix = json.loads((Path(__file__).resolve().parent.parent / "data/oqe-cal-mix-v1.json").read_text())
cal = np.load(cal_npz)
tokens, cats = cal["tokens"], cal["cats"].tolist()
ROWS = {}
for c in sorted(set(cats)):
    ROWS[c] = [i for i, x in enumerate(cats) if x == c]


def replace(base, part):
    rows = np.array(base)
    for p, s in zip(part["positions"], part["source"]):
        rows[p] = tokens[s["row"]]
    return mx.array(rows)


orig_load = oq._load_calibration_data
state = {"in_refine": False}


def load(tokenizer, dataset=None, num_samples=None, seq_length=512, **k):
    if dataset == oq._OQE_REFINE_CALIB_DATASET:
        state["in_refine"] = True
        try:
            base = orig_load(tokenizer, dataset=dataset, num_samples=num_samples, seq_length=seq_length, **k)
        finally:
            state["in_refine"] = False
        assert base.shape[0] == 240, base.shape
        return replace(base, mix["refine"])
    base = orig_load(tokenizer, dataset=dataset, num_samples=num_samples, seq_length=seq_length, **k)
    if dataset == oq._OQE_CALIB_DATASET and not state["in_refine"]:
        if base.shape[0] == 1024:
            return replace(base, mix["imatrix"])
    return base


orig_batch = oq._oqe_calibration_batch_plan


def batch_plan(*a, **k):
    p = orig_batch(*a, **k)
    print(f"batch plan: live_available={p['live_available_bytes']} chosen_by_memory={p['micro_batch_size']} pinned={micro}", flush=True)
    return {**p, "micro_batch_size": min(micro, int(k.get("requested_samples", micro)))}


oq._load_calibration_data, oq._oqe_calibration_batch_plan = load, batch_plan
t0 = time.time()
print("omlx", omlx.__file__, "calibration mix", mix["counts"], flush=True)


def progress(phase, pct):
    print(f"{time.time() - t0:8.0f}s {phase} {pct:.1f}", flush=True)


quantize_oq_streaming(
    src, out, 4, progress_callback=progress, preserve_mtp=True, trust_remote_code=True, enhanced=True,
    hadamard=False, imatrix_cache_path=cache, imatrix_reuse_cache=True, imatrix_num_samples=1024, imatrix_seq_length=512,
)
print(f"done in {time.time() - t0:.0f}s", flush=True)

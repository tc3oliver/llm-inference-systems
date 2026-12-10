"""oQ4e build with every routed-expert projection of the 40 decoder layers at another (bits, group), everything else pinned.

Usage: build_donor.py SOURCE_DIR OUTPUT_DIR IMATRIX_NPZ BITS GROUP [MICRO_BATCH]

MICRO_BATCH (default 8) pins the calibration/refine micro-batch, which the quantizer otherwise picks from the live free memory when a
calibration pass starts (oq._oqe_calibration_batch_plan); the plan actually computed and the value used are printed at each call.

Same call as build_oqe.py (level 4, enhanced, MTP kept, 1,024 x 512 imatrix). The byte plan is computed first, exactly as in the baseline
(the override is off while it runs), so no other tensor's bits move; afterwards every routed-expert gate/up/down projection of the decoder
layers is quantized, and refined, at BITS and GROUP. MTP experts are left alone. donor_check.py then compares every non-expert tensor with the
baseline byte for byte.
"""
import re, sys, time
import omlx
import omlx.oq as oq
from omlx.oq import quantize_oq_streaming

src, out, cache, bits, group = sys.argv[1:6]
bits, group = int(bits), int(group)
micro = int(sys.argv[6]) if len(sys.argv) > 6 else 8
EXPERT = re.compile(r"(^|\.)layers\.\d+\.mlp\.switch_mlp\.(gate|up|down)_proj(\.weight)?$")
active = [False]
orig_bits, orig_plan = oq._get_predicate_bits, oq._build_quant_plan


def predicate(name, config, level, gs):
    if active[0] and not name.startswith("mtp.") and EXPERT.search(name):
        return bits, group, "affine"
    return orig_bits(name, config, level, gs)


def plan(*a, **k):
    result = orig_plan(*a, **k)
    active[0] = True
    return result


orig_batch = oq._oqe_calibration_batch_plan


def batch_plan(*a, **k):
    p = orig_batch(*a, **k)
    print(f"batch plan: live_available={p['live_available_bytes']} chosen_by_memory={p['micro_batch_size']} pinned={micro}", flush=True)
    return {**p, "micro_batch_size": min(micro, int(k.get("requested_samples", micro)))}


oq._get_predicate_bits, oq._build_quant_plan, oq._oqe_calibration_batch_plan = predicate, plan, batch_plan
t0 = time.time()
print("omlx", omlx.__file__, "experts", bits, group, flush=True)


def progress(phase, pct):
    print(f"{time.time() - t0:8.0f}s {phase} {pct:.1f}", flush=True)


quantize_oq_streaming(
    src, out, 4, progress_callback=progress, preserve_mtp=True, trust_remote_code=True, enhanced=True,
    hadamard=False, imatrix_cache_path=cache, imatrix_reuse_cache=True, imatrix_num_samples=1024, imatrix_seq_length=512,
)
print(f"done in {time.time() - t0:.0f}s", flush=True)

"""oQ4e build of the uncensored BF16 source (affine experts, enhanced), same overlay, quantizer and imatrix as the oQ4h build.

Usage: build_oqe.py SOURCE_DIR OUTPUT_DIR IMATRIX_NPZ

oMLX quantize_oq_streaming: level 4, enhanced (imatrix, least-squares refit, rounding refinement), no Hadamard rotation,
MTP kept, calibration oqe_code_multilingual with 1024 samples of 512 tokens. The imatrix cache signature holds the source
files, calibration data and walk, not the rotation, so the oQ4h build's merged imatrix is valid here (scripts/plan_check.py
loaded it without recollecting). Streams from BF16; never requantizes a quantized model.

Run it on an otherwise idle machine (see build_oqh.py for why).
"""
import sys, time
import omlx
from omlx.oq import quantize_oq_streaming

src, out, cache = sys.argv[1:4]
t0 = time.time()
print("omlx", omlx.__file__, flush=True)

def progress(phase, pct):
    print(f"{time.time() - t0:8.0f}s {phase} {pct:.1f}", flush=True)

quantize_oq_streaming(
    src, out, 4, progress_callback=progress, preserve_mtp=True, trust_remote_code=True, enhanced=True,
    hadamard=False, imatrix_cache_path=cache, imatrix_reuse_cache=True, imatrix_num_samples=1024, imatrix_seq_length=512,
)
print(f"done in {time.time() - t0:.0f}s", flush=True)

"""oQ4h build of the uncensored BF16 source, same recipe as the published oQ4h-hc8 build.

Usage: build_oqh.py SOURCE_DIR OUTPUT_DIR IMATRIX_NPZ

oMLX quantize_oq_streaming: level 4, enhanced (imatrix, least-squares refit, rounding refinement), Hadamard-rotated
experts, MTP kept, calibration oqe_code_multilingual with 1024 samples of 512 tokens. The hyper-connection 8-bit
floor comes from the oMLX tree itself (upstream #6000); the no-floor arm runs a tree with config/hc-no-floor.patch.
Streams from BF16; never requantizes a quantized model.

Run it on an otherwise idle machine. Measured on this source with one fixed imatrix: a build with other GPU jobs running
differed from an idle build in 705 of 2,497 non-expert tensors and 238 of 807 hyper-connection tensors, while the idle
build was byte-identical to an earlier idle build of the same source on every non-MTP tensor. Why load changes the
bytes is not established: the quantizer source holds no wall-clock budget, and its memory-dependent calibration
micro-batch is 1 on this machine at any load. Progress lines go to stdout with a wall-clock timestamp.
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
    hadamard=True, imatrix_cache_path=cache, imatrix_reuse_cache=True, imatrix_num_samples=1024, imatrix_seq_length=512,
)
print(f"done in {time.time() - t0:.0f}s", flush=True)

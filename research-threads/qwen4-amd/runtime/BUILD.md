# Building the gfx942 native extensions

**Observed.** The stock `vllm/vllm-openai-rocm:qwen4` image ships vLLM's native
extensions (`_C`, `_C_stable_libtorch`, `_moe_C_stable_libtorch`, `_rocm_C`
`.abi3.so`) with `gpu_arch: gfx950` in its provenance record, and the offload
bundles inside them contain only `hipv4-amdgcn-amd-amdhsa--gfx950` code objects
(11 to 31 bundles per file, no gfx942). On MI300X (gfx942) the first MoE forward
fails with `hipLaunchKernel: Returned hipErrorInvalidImage` and the runtime message
"No compatible code objects found ... Rebuild the application with
option --offload-arch=gfx942". The same failure reproduces outside the server by
calling vLLM's `fused_experts` with FP8 block weights, with and without
`VLLM_ROCM_USE_AITER=1`. Triton kernels, AITER JIT modules and plain torch ops
are unaffected.

## What was built

- Source: upstream vLLM `5aea30579ad672c3c35be43112b7a1f7b293a09e` (the base
  commit named in the image's provenance), `csrc/` and the CMake/setup files only.
  The Qwen4 fork the image's Python comes from is not public, so its csrc is not
  used. **Deviation:** the native code is upstream's, the Python is the image's.
- Arch list: `PYTORCH_ROCM_ARCH=gfx942` only. The built files contain gfx942 code
  objects and no gfx950 ones, so the overlay is for MI300X and does not replace the
  stock files on gfx950.
- Toolchain: the image's own (torch 2.13.0+rocm10.0.0, HIP 7.15, triton 3.8.0,
  Python 3.14, hipcc from the bundled ROCm SDK). No GPU is needed to build.
- Time: about two minutes with `MAX_JOBS=64` on a 144-core host.

## Command

Extract the sources without a checkout (paths from the upstream tree at the commit):

    git archive 5aea30579a csrc cmake CMakeLists.txt setup.py pyproject.toml \
        requirements rust rust-toolchain.toml vllm tools MANIFEST.in README.md LICENSE \
        | tar -x -C <build>/src

then, in the image with `<build>` mounted at `/build`:

    cd /build/src
    VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=64 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0.dev0 \
        python setup.py build_ext --inplace

The `.so` files land in `vllm/`; `Dockerfile.gfx942` copies them over the stock ones.

## Registry diff against the stock files

**Observed** (every `torch.ops._C|_moe_C|_rocm_C|...` name the image's Python
references, 294 names, checked against the stock files and against the overlay):
179 names are absent from the stock files and 175 from the overlay.

- The overlay *adds* six Octave KV-cache ops that the stock `_C` does not register:
  `octave_cache_store`, `octave_decode`, `octave_decode_sparse`, `octave_prefill`,
  `octave_rotate`, `octave_window_store` (used by `models/qwen4_exp/amd/qsa.py`).
  That the stock files lack them is odd for an image whose Python calls them, and
  is not explained here. Whether they run correctly on gfx942 was not tested.
- The stock `_C` has two Kimi-K3 KDA ops the overlay lacks, `fused_kda_chunk` and
  `fused_kda_prologue`; this model does not call them.
- The remaining absent names are CPU, XPU, CUTLASS, Marlin or NVIDIA-only, or sit
  behind an `is_cuda()` guard (for example `cooperative_topk`), so ROCm does not
  reach them on this model.

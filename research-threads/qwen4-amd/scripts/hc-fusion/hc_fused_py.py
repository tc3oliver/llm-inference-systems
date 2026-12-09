import ctypes, os, torch
_lib = ctypes.CDLL(os.environ.get("HC_FUSED_SO", "/w/libhc_fused.so"))
_lib.hc_fused_launch.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p]*7 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
_state = {}
def _scratch(dev):
    s = _state.get(dev)
    if s is None:
        s = (torch.zeros(128 * 8, dtype=torch.int32, device=dev), None)
        _state[dev] = s
    return s
def hc_fused(residual, block_output, injection, norm_weight, w_down_folded, w_up, eps):
    M = residual.shape[0]
    assert 1 <= M <= 4 and residual.shape[1] == 8192 and w_down_folded.shape == (272, 8192) and w_up.shape == (8192, 256)
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.numel() == 2048
    dev = residual.device
    cnt, _ = _scratch(dev)
    r2 = torch.empty_like(residual)
    bi = torch.empty((M, 2048), dtype=residual.dtype, device=dev)
    packed = torch.empty((M, 272), dtype=residual.dtype, device=dev)
    inj_stride = injection.stride(0) if M > 1 else 4
    st = torch.cuda.current_stream(dev).cuda_stream
    rc = _lib.hc_fused_launch(residual.data_ptr(), block_output.data_ptr(), injection.data_ptr(), inj_stride,
        norm_weight.data_ptr(), w_down_folded.data_ptr(), w_up.data_ptr(), r2.data_ptr(), bi.data_ptr(),
        packed.data_ptr(), cnt.data_ptr(), M, float(eps), st)
    assert rc == 0, rc
    return r2, bi, packed[:, 256:260]

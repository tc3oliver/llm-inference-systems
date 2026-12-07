// Experimental launcher: wvSplitK (vLLM csrc/rocm/skinny_gemms.cuh kernels, unchanged) with the token
// count N and the tile (YTILE, UNRL) chosen at run time, for sweeping N 1..16 on gfx942. bf16 only.
#include <stdexcept>
#include <string>
#include <torch/extension.h>
#include "skinny_gemms.cuh"

template <int N, int YT, int UN>
static void launch(const at::Tensor& in_a, const at::Tensor& in_b, at::Tensor& out_c, int64_t CuCount,
                   int64_t variant) {
  using fptype = typename scalar<c10::BFloat16>::type;
  constexpr int THRDS = 64, WVPRGRP = 16, AC = 8;
  const int M_in = in_a.size(0), K_in = in_a.size(1);
  const int Kap_in = in_a.stride(0), Kbp_in = in_b.stride(0);
  const int Bx_in = 1, By_in = 1;
  const int max_lds_len = get_lds_size() / 2;
  dim3 grid(CuCount), block(THRDS, WVPRGRP);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
  auto bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
  const fptype* biasf4 = nullptr;
  auto c = reinterpret_cast<fptype*>(out_c.data_ptr());
  int wv = mindiv(M_in, CuCount * YT, WVPRGRP);
  // variant 0 = the launcher's own choice; 1 = force sml_; 2 = force hf_; 3 = force big_
  int v = variant;
  if (v == 0) v = ((Kbp_in * N <= max_lds_len) && (M_in % YT == 0)) ? 1 : (Kbp_in * N <= max_lds_len * 1.2 ? 2 : 3);
  if (v == 1 && !((Kbp_in * N <= max_lds_len) && (M_in % YT == 0))) throw std::runtime_error("sml_ not valid here");
  if (v == 1)
    wvSplitK_hf_sml_<fptype, THRDS, YT, WVPRGRP, AC, UN, N><<<grid, block, 0, stream>>>(
        K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c, wv, CuCount);
  else if (v == 2)
    wvSplitK_hf_<fptype, THRDS, YT, WVPRGRP, AC, UN, N><<<grid, block, 0, stream>>>(
        K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c, wv, CuCount);
  else
    wvSplitK_hf_big_<fptype, THRDS, YT, WVPRGRP, AC, UN, N><<<grid, block, 0, stream>>>(
        K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c, wv, CuCount);
}

template <int N>
static void by_tile(const at::Tensor& a, const at::Tensor& b, at::Tensor& c, int64_t cu, int64_t yt, int64_t un,
                    int64_t var) {
  if (yt == 1 && un == 1) return launch<N, 1, 1>(a, b, c, cu, var);
  if (yt == 1 && un == 2) return launch<N, 1, 2>(a, b, c, cu, var);
  if (yt == 1 && un == 4) return launch<N, 1, 4>(a, b, c, cu, var);
  if (yt == 2 && un == 1) return launch<N, 2, 1>(a, b, c, cu, var);
  if (yt == 2 && un == 2) return launch<N, 2, 2>(a, b, c, cu, var);
  if (yt == 4 && un == 1) return launch<N, 4, 1>(a, b, c, cu, var);
  throw std::runtime_error("tile not instantiated");
}

// in_a: weight [M, K] bf16; in_b: activations [N, K] bf16 -> out [N, M]
torch::Tensor wvsk(const at::Tensor& in_a, const at::Tensor& in_b, int64_t cu, int64_t yt, int64_t un,
                   int64_t var) {
  TORCH_CHECK(in_a.scalar_type() == at::kBFloat16 && in_b.scalar_type() == at::kBFloat16);
  TORCH_CHECK(in_a.size(1) % 8 == 0);
  auto out = torch::empty({in_b.size(0), in_a.size(0)}, in_b.options());
  const at::cuda::OptionalCUDAGuard g(device_of(in_a));
  switch (in_b.size(0)) {
#define C(n) case n: by_tile<n>(in_a, in_b, out, cu, yt, un, var); break;
    C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(10) C(12) C(16)
#undef C
    default: throw std::runtime_error("N not instantiated");
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("wvsk", &wvsk); }

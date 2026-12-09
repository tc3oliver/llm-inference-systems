// Single-launch Gated Residual HC site (combine + per-stream RMSNorm + down/inject GEMV + SiLU + up GEMV +
// sigmoid-gated stream mean) for decode rows on gfx942 (wave64). Research prototype; the contract is AITER's
// hyper_connection_gated_residual reference (combine_and_mix, folded norm weight).
//
// Grid: NB = lowrank low-rank blocks (one down row each) + n_inj inject blocks. Block = HC waves, wave s = stream s.
// Phase 1: every block streams its down row over all streams (the residual combine is recomputed in every block;
//   block 0 also writes the combined residual). Low-rank blocks publish silu(row / HC) as bf16 and arrive at an epoch
//   counter (agent-scope release); inject blocks write their row to `packed` and exit.
// Phase 2: each low-rank block issues its up-row loads, waits for the counter to advance NB past the epoch base
//   (agent-scope acquire), gathers the low-rank vector, and finishes CH channels of every stream: up dots, sigmoid gate,
//   x_norm, mean over streams.
// The counter is never reset: every launch adds NB (a power of two), so the base is the value at entry with the low
// bits cleared. Every block of the grid must be resident at once (grid <= CUs here).
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int WAVE = 64;
constexpr int HC = 4;
constexpr int HS = 2048;
constexpr int HID = HC * HS;
constexpr int R = 256;               // low rank = low-rank blocks
constexpr int CH = HS / R;           // up channels per stream per block (8)
constexpr int VEC = 8;               // bf16 per 16-byte load
constexpr int ITERS = HS / (WAVE * VEC);  // 4
constexpr int UPV = R / WAVE;        // 4 low-rank elements per lane in the up dots

__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float(uint32_t(u) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {  // round to nearest even (no NaN inputs here)
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = WAVE / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, WAVE);
  return v;
}

struct alignas(16) U4 { uint32_t x, y, z, w; };

__device__ __forceinline__ void unpack8(const U4& q, float* f) {
  const uint32_t a[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(a[i] << 16);
    f[2 * i + 1] = __uint_as_float(a[i] & 0xffff0000u);
  }
}

template <int M, bool COMBINE, bool SHARED_W>
__global__ __launch_bounds__(HC * WAVE) void hc_fused_kernel(
    const uint16_t* __restrict__ residual,   // [M, HID]
    const uint16_t* __restrict__ y,          // [M, HS] (block output), unused if !COMBINE
    const uint16_t* __restrict__ inj,        // [M, *] row stride inj_stride, unused if !COMBINE
    int inj_stride,
    const uint16_t* __restrict__ w_dn,       // [n_pad, HID], (1 + norm_w) folded in
    const uint16_t* __restrict__ norm_w,     // [HS] if SHARED_W else [HID]
    const uint16_t* __restrict__ w_up,       // [HID, R]
    uint16_t* __restrict__ r2_out,           // [M, HID]
    uint16_t* __restrict__ packed,           // [M, n_pad]; only the inject columns are written
    int n_pad, int n_inj,
    uint16_t* lora,                          // [M, R] scratch, published across blocks
    uint32_t* counter,
    uint16_t* __restrict__ x_out,            // [M, HS]
    float eps) {
  const int tid = threadIdx.x;
  const int s = tid / WAVE;
  const int lane = tid % WAVE;
  const int b = blockIdx.x;
  const bool is_reg = b < R;
  const int n = b;  // down row (inject rows follow the low-rank rows)

  __shared__ float part[HC][M];
  __shared__ float mixv[HC][M][CH];
  __shared__ uint32_t base_sh;

  if (tid == 0) base_sh = __hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & ~uint32_t(R - 1);

  float gate[M];
#pragma unroll
  for (int m = 0; m < M; ++m)
    gate[m] = COMBINE ? 2.0f * sigm(bf2f(inj[m * inj_stride + s]) * (1.0f / HC)) : 0.0f;

  // ---- phase 1: down row n over stream s ----
  float acc[M], sq[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = sq[m] = 0.0f;
  const U4* wrow = reinterpret_cast<const U4*>(w_dn + (size_t)n * HID + s * HS);
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int k = it * WAVE + lane;  // 16-byte chunk index within the stream
    float wf[VEC];
    unpack8(wrow[k], wf);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float rf[VEC];
      unpack8(reinterpret_cast<const U4*>(residual + (size_t)m * HID + s * HS)[k], rf);
      if (COMBINE) {
        float yf[VEC];
        unpack8(reinterpret_cast<const U4*>(y + (size_t)m * HS)[k], yf);
        uint16_t cb[VEC];
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          cb[e] = f2bf(rf[e] + yf[e] * gate[m]);
          rf[e] = bf2f(cb[e]);
        }
        if (b == 0) {
          U4 q;
          q.x = cb[0] | (uint32_t(cb[1]) << 16);
          q.y = cb[2] | (uint32_t(cb[3]) << 16);
          q.z = cb[4] | (uint32_t(cb[5]) << 16);
          q.w = cb[6] | (uint32_t(cb[7]) << 16);
          reinterpret_cast<U4*>(r2_out + (size_t)m * HID + s * HS)[k] = q;
        }
      }
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        sq[m] = fmaf(rf[e], rf[e], sq[m]);
        acc[m] = fmaf(rf[e], wf[e], acc[m]);
      }
    }
  }
  float rstd[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    sq[m] = wsum(sq[m]);
    acc[m] = wsum(acc[m]);
    rstd[m] = rsqrtf(sq[m] * (1.0f / HS) + eps);
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) part[s][m] = acc[m] * rstd[m];
  }
  __syncthreads();
  if (s == 0 && lane < M) {
    float tot = 0.0f;
#pragma unroll
    for (int ss = 0; ss < HC; ++ss) tot += part[ss][lane];
    if (is_reg) {
      const float v = tot * (1.0f / HC);
      lora[lane * R + n] = f2bf(v * sigm(v));
    } else if (n < R + n_inj) {
      packed[lane * n_pad + n] = f2bf(tot);
    }
  }
  if (!is_reg) return;
  if (s == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (lane == 0) __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }

  // ---- phase 2: CH channels of stream s ----
  const int c0 = b * CH;
  // Up rows c0 .. c0+CH-1 of stream s, UPV low-rank elements per lane, issued before the wait.
  uint2 wu[CH];
#pragma unroll
  for (int r = 0; r < CH; ++r)
    wu[r] = reinterpret_cast<const uint2*>(w_up + (size_t)(s * HS + c0 + r) * R)[lane];
  // The channel this lane finishes after the reduce-scatter (lanes 8j..8j+7 hold channel j).
  const int ch = lane >> 3;
  float rc[M], yc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    rc[m] = bf2f(residual[(size_t)m * HID + s * HS + c0 + ch]);
    yc[m] = COMBINE ? bf2f(y[(size_t)m * HS + c0 + ch]) : 0.0f;
  }
  const float wc = bf2f(SHARED_W ? norm_w[c0 + ch] : norm_w[s * HS + c0 + ch]);

  if (tid == 0) {
    const uint32_t base = base_sh;
    while (__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - base < uint32_t(R))
      __builtin_amdgcn_s_sleep(1);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint2 lq = reinterpret_cast<const uint2*>(lora + m * R)[lane];
    const float lo[UPV] = {__uint_as_float(lq.x << 16), __uint_as_float(lq.x & 0xffff0000u),
                           __uint_as_float(lq.y << 16), __uint_as_float(lq.y & 0xffff0000u)};
    float d[CH];
#pragma unroll
    for (int r = 0; r < CH; ++r) {
      const float w0 = __uint_as_float(wu[r].x << 16), w1 = __uint_as_float(wu[r].x & 0xffff0000u);
      const float w2 = __uint_as_float(wu[r].y << 16), w3 = __uint_as_float(wu[r].y & 0xffff0000u);
      d[r] = fmaf(lo[0], w0, fmaf(lo[1], w1, fmaf(lo[2], w2, lo[3] * w3)));
    }
    // reduce-scatter 8 values over 64 lanes: after offsets 32/16/8 lane holds value (lane >> 3) & 7.
    float d4[4], d2[2], d1;
    {
      const bool hi = lane & 32;
#pragma unroll
      for (int r = 0; r < 4; ++r) d4[r] = (hi ? d[4 + r] : d[r]) + __shfl_xor(hi ? d[r] : d[4 + r], 32, WAVE);
    }
    {
      const bool hi = lane & 16;
#pragma unroll
      for (int r = 0; r < 2; ++r) d2[r] = (hi ? d4[2 + r] : d4[r]) + __shfl_xor(hi ? d4[r] : d4[2 + r], 16, WAVE);
    }
    {
      const bool hi = lane & 8;
      d1 = (hi ? d2[1] : d2[0]) + __shfl_xor(hi ? d2[0] : d2[1], 8, WAVE);
    }
    d1 += __shfl_xor(d1, 4, WAVE);
    d1 += __shfl_xor(d1, 2, WAVE);
    d1 += __shfl_xor(d1, 1, WAVE);
    if ((lane & 7) == 0) {
      float rv = rc[m];
      if (COMBINE) rv = rbf(rv + yc[m] * gate[m]);
      const float xn = rbf(rv * rstd[m] * (1.0f + wc));
      mixv[s][m][ch] = sigm(d1) * xn;
    }
  }
  __syncthreads();
  if (tid < M * CH) {
    const int m = tid / CH, r = tid % CH;
    float t = 0.0f;
#pragma unroll
    for (int ss = 0; ss < HC; ++ss) t += mixv[ss][m][r];
    x_out[(size_t)m * HS + c0 + r] = f2bf(t * (1.0f / HC));
  }
}

template <int M, bool COMBINE, bool SHARED_W>
void launch_m(const torch::Tensor& residual, const torch::Tensor& y, const torch::Tensor& inj, int inj_stride,
              const torch::Tensor& w_dn, const torch::Tensor& norm_w, const torch::Tensor& w_up, torch::Tensor& r2,
              torch::Tensor& packed, int n_inj, torch::Tensor& lora, torch::Tensor& counter, torch::Tensor& x,
              float eps) {
  auto u16 = [](const torch::Tensor& t) { return reinterpret_cast<uint16_t*>(t.data_ptr()); };
  const int grid = R + n_inj;
  hipLaunchKernelGGL((hc_fused_kernel<M, COMBINE, SHARED_W>), dim3(grid), dim3(HC * WAVE), 0,
                     c10::hip::getCurrentHIPStream().stream(), u16(residual), COMBINE ? u16(y) : nullptr,
                     COMBINE ? u16(inj) : nullptr, inj_stride, u16(w_dn), u16(norm_w), u16(w_up), u16(r2),
                     u16(packed), (int)packed.size(1), n_inj, u16(lora),
                     reinterpret_cast<uint32_t*>(counter.data_ptr()), u16(x), eps);
}

}  // namespace

// Returns nothing; fills r2 (if combine), packed inject columns, x. `counter` is a persistent int32 tensor.
void hc_fused(torch::Tensor residual, c10::optional<torch::Tensor> y, c10::optional<torch::Tensor> inj,
              int64_t inj_stride, torch::Tensor w_dn, torch::Tensor norm_w, torch::Tensor w_up, torch::Tensor r2,
              torch::Tensor packed, int64_t n_inj, torch::Tensor lora, torch::Tensor counter, torch::Tensor x,
              double eps) {
  TORCH_CHECK(residual.size(1) == HID && w_up.size(0) == HID && w_up.size(1) == R && w_dn.size(1) == HID);
  TORCH_CHECK(residual.is_contiguous() && w_dn.is_contiguous() && w_up.is_contiguous());
  const int m = residual.size(0);
  const bool combine = y.has_value();
  const bool shared_w = norm_w.numel() == HS;
  torch::Tensor yy = combine ? *y : residual, ii = combine ? *inj : residual;
#define HC_CASE(MM)                                                                                         \
  case MM:                                                                                                  \
    if (combine && !shared_w)                                                                               \
      launch_m<MM, true, false>(residual, yy, ii, inj_stride, w_dn, norm_w, w_up, r2, packed, n_inj, lora,  \
                                counter, x, eps);                                                           \
    else if (combine)                                                                                       \
      launch_m<MM, true, true>(residual, yy, ii, inj_stride, w_dn, norm_w, w_up, r2, packed, n_inj, lora,   \
                               counter, x, eps);                                                            \
    else if (!shared_w)                                                                                     \
      launch_m<MM, false, false>(residual, yy, ii, inj_stride, w_dn, norm_w, w_up, r2, packed, n_inj, lora, \
                                 counter, x, eps);                                                          \
    else                                                                                                    \
      launch_m<MM, false, true>(residual, yy, ii, inj_stride, w_dn, norm_w, w_up, r2, packed, n_inj, lora,  \
                                counter, x, eps);                                                           \
    break;
  switch (m) {
    HC_CASE(1)
    HC_CASE(2)
    HC_CASE(3)
    HC_CASE(4)
    HC_CASE(8)
    default:
      TORCH_CHECK(false, "hc_fused: rows ", m, " not instantiated");
  }
#undef HC_CASE
}

// Blocks of the M-row kernel that the device can hold at once (occupancy x CUs). The epoch wait needs the whole
// grid (lowrank + n_inj blocks) resident; callers fall back when this is smaller.
int64_t hc_fused_max_resident(int64_t m) {
  int per_cu = 0, dev = 0;
  hipGetDevice(&dev);
  hipDeviceProp_t prop;
  hipGetDeviceProperties(&prop, dev);
  const void* fn = nullptr;
  switch (m) {
    case 1: fn = (const void*)hc_fused_kernel<1, true, false>; break;
    case 2: fn = (const void*)hc_fused_kernel<2, true, false>; break;
    case 3: fn = (const void*)hc_fused_kernel<3, true, false>; break;
    case 4: fn = (const void*)hc_fused_kernel<4, true, false>; break;
    case 8: fn = (const void*)hc_fused_kernel<8, true, false>; break;
    default: return 0;
  }
  hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, fn, HC * WAVE, 0);
  return int64_t(per_cu) * prop.multiProcessorCount;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("hc_fused", &hc_fused);
  mod.def("hc_fused_max_resident", &hc_fused_max_resident);
}

// Single-launch Qwen4 hyper-connection combine + RMS + down/inject + SiLU + up + gated mean for decode (M<=4)
// on gfx942. 130 blocks x 256 threads, all co-resident. Shapes fixed: hidden 8192 = 4 streams x 2048,
// lowrank 256, 4 inject columns. The low-rank vector is exchanged between blocks through 4-byte words that carry
// a 16-bit launch epoch next to a bf16 value, so the exchange needs no atomic RMW and no fence.
#include <hip/hip_runtime.h>
#include <stdint.h>
#ifndef EXIT_AT
#define EXIT_AT 0
#endif

constexpr int H = 8192, S = 4, D = 2048, R = 256, NROW = 272, NT = 256, NB_DOWN = 128;

__device__ unsigned long long g_dbg[132 * 10];
#ifdef DBG
#define STAMP(k) do { __builtin_amdgcn_sched_barrier(0); ts_[k] = __builtin_amdgcn_s_memrealtime(); asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_sched_barrier(0); } while (0)
#define STAMPS_OUT() do { if (t == 0) for (int k_ = 0; k_ < 10; k_++) g_dbg[b * 10 + k_] = ts_[k_]; } while (0)
#else
#define STAMP(k)
#define STAMPS_OUT()
#endif

__device__ __forceinline__ float bf2f(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Sum P values across the 64 lanes of a wave; lane L ends up holding the total of value (L >> (6 - LOGP)).
template <int LOGP>
__device__ __forceinline__ float wave_reduce_scatter(float (&v)[1 << LOGP], int lane) {
  constexpr int P = 1 << LOGP;
  float w[P];
#pragma unroll
  for (int i = 0; i < P; i++) w[i] = v[i];
#pragma unroll
  for (int s = 0; s < LOGP; s++) {
    const int bit = 32 >> s, half = P >> (s + 1);
    const bool up = (lane & bit) != 0;
#pragma unroll
    for (int i = 0; i < half; i++) {
      const float keep = up ? w[i + half] : w[i];
      const float send = up ? w[i] : w[i + half];
      w[i] = keep + __shfl_xor(send, bit);
    }
  }
  float r = w[0];
#pragma unroll
  for (int o = (32 >> LOGP); o >= 1; o >>= 1) r += __shfl_xor(r, o);
  return r;
}

template <int MT, int LOGP>
__global__ __launch_bounds__(NT) void hc_fused(
    const uint16_t* __restrict__ res, const uint16_t* __restrict__ bo, const uint16_t* __restrict__ inj,
    int inj_stride, const uint16_t* __restrict__ nw, const uint16_t* __restrict__ wd,
    const uint16_t* __restrict__ wu, uint16_t* __restrict__ r2o, uint16_t* __restrict__ bin,
    uint16_t* __restrict__ packed, uint32_t* slots, int M, float eps) {
  constexpr int V = 12 * MT, P = 1 << LOGP;
  __shared__ float lds_red[V][NT];
  __shared__ float fin[V];
  __shared__ uint16_t lora_s[MT][R];
  const int t = threadIdx.x, b = blockIdx.x, lane = t & 63, wv = t >> 6;
  const bool is_inj = b >= NB_DOWN;
  const int row0 = is_inj ? R + 2 * (b - NB_DOWN) : 2 * b;
  unsigned long long ts_[10] = {0,0,0,0,0,0,0,0,0,0};
  STAMP(0);

  // ---- all global loads first ----
  uint4 wdv[2][4];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int i = 0; i < 4; i++)
      wdv[r][i] = *(const uint4*)(wd + (size_t)(row0 + r) * H + (size_t)(t + 256 * i) * 8);
  uint4 bov[MT], rv[MT][4];
  uint32_t injw[MT][4];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    const int mm = m < M ? m : 0;
    bov[m] = *(const uint4*)(bo + (size_t)mm * D + t * 8);
#pragma unroll
    for (int i = 0; i < 4; i++) rv[m][i] = *(const uint4*)(res + (size_t)mm * H + (size_t)(t + 256 * i) * 8);
#pragma unroll
    for (int s = 0; s < 4; s++) injw[m][s] = inj[mm * inj_stride + s];
  }
  const int j = t >> 2, q = t & 3, c = j >> 2, sidx = j & 3, c0 = b * 16;
  const int e = sidx * D + c0 + c;
  uint32_t pres[MT], pbo[MT];
  uint32_t pnw = 0;
  uint4 uv[8];
  if (!is_inj) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const int mm = m < M ? m : 0;
      pres[m] = res[(size_t)mm * H + e];
      pbo[m] = bo[(size_t)mm * D + c0 + c];
    }
    pnw = nw[c0 + c];
    const uint16_t* up = wu + (size_t)(sidx * D + c0 + c) * R + q * 64;
#pragma unroll
    for (int k = 0; k < 8; k++) uv[k] = *(const uint4*)(up + k * 8);
  }
    uint32_t prev_word = 0;
  if (!is_inj && t < 8) prev_word = __hip_atomic_load(slots + b * 8 + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  STAMP(1);
#ifdef LOADS_ONLY
  {
    uint32_t x = 0;
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int i = 0; i < 4; i++) x ^= wdv[r][i].x ^ wdv[r][i].y ^ wdv[r][i].z ^ wdv[r][i].w;
#pragma unroll
    for (int m = 0; m < MT; m++) { x ^= bov[m].x; for (int i = 0; i < 4; i++) x ^= rv[m][i].x ^ rv[m][i].w; }
#ifndef NO_UV
    if (!is_inj) for (int k = 0; k < 8; k++) x ^= uv[k].x ^ uv[k].w;
#endif
    if (x == 0x12345678u) packed[0] = 1;
    return;
  }
#endif

  // ---- combine, RMS partials, down dots ----
  float sc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int s = 0; s < 4; s++) sc[m][s] = 2.f / (1.f + __expf(-bf2f(injw[m][s]) * 0.25f));

  float v[V];
#pragma unroll
  for (int i = 0; i < V; i++) v[i] = 0.f;
#pragma unroll
  for (int m = 0; m < MT; m++) {
    const uint32_t bw[4] = {bov[m].x, bov[m].y, bov[m].z, bov[m].w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t rw[4] = {rv[m][i].x, rv[m][i].y, rv[m][i].z, rv[m][i].w};
      uint32_t ow[4];
      float a0 = 0.f, a1 = 0.f, sq = 0.f;
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const float x0 = lo(rw[p]) + lo(bw[p]) * sc[m][i];
        const float x1 = hi(rw[p]) + hi(bw[p]) * sc[m][i];
        const uint16_t q0 = f2bf(x0), q1 = f2bf(x1);
        const float f0 = bf2f(q0), f1 = bf2f(q1);
        sq += f0 * f0 + f1 * f1;
        ow[p] = (uint32_t)q0 | ((uint32_t)q1 << 16);
        const uint32_t w0 = ((const uint32_t*)&wdv[0][i])[p], w1 = ((const uint32_t*)&wdv[1][i])[p];
        a0 += lo(w0) * f0 + hi(w0) * f1;
        a1 += lo(w1) * f0 + hi(w1) * f1;
      }
      v[(m * 2 + 0) * 4 + i] = a0;
      v[(m * 2 + 1) * 4 + i] = a1;
      v[8 * MT + m * 4 + i] = sq;
      if (!is_inj && m < M && (t & 127) == b)
        *(uint4*)(r2o + (size_t)m * H + (size_t)(t + 256 * i) * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  }
  STAMP(2);
#if EXIT_AT == 1
  { float x = 0; for (int i = 0; i < V; i++) x += v[i]; if (x == 1234.5f) packed[0] = 1; return; }
#endif
  {
#pragma unroll
    for (int k = 0; k < V; k++) lds_red[k][t] = v[k];
    __syncthreads();
    constexpr int LPV = NT / P;  // lanes per value
    const int k = t / LPV, l = t % LPV;
    float x = 0.f;
    if (k < V) {
#pragma unroll
      for (int e2 = 0; e2 < P; e2++) x += lds_red[k][l + LPV * e2];
    }
#pragma unroll
    for (int o = LPV >> 1; o >= 1; o >>= 1) x += __shfl_xor(x, o);
    if (k < V && l == 0) fin[k] = x;
  }
  STAMP(7);
  __syncthreads();
  STAMP(8);
  STAMP(3);
#if EXIT_AT == 2
  { if (fin[t % V] == 1234.5f) packed[0] = 1; return; }
#endif

  float rr[MT][4];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int i = 0; i < 4; i++) rr[m][i] = rsqrtf(fin[8 * MT + m * 4 + i] * (1.f / D) + eps);

  asm volatile("" : "+v"(prev_word));
  if (t < 8) {
    const int m = t >> 1, r = t & 1;
    float val = 0.f;
    if (m < MT && m < M) {
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) d += fin[(m * 2 + r) * 4 + i] * rr[m][i];
      if (is_inj) packed[m * NROW + row0 + r] = f2bf(d);
      else {
        const float x = d * 0.25f;
        val = bf2f(f2bf(x / (1.f + __expf(-x))));
      }
    }
    if (!is_inj) {
      const uint32_t word = ((((prev_word >> 16) + 1u) & 0xffffu) << 16) | f2bf(val);
      __hip_atomic_store(slots + b * 8 + t, word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  STAMP(4);
#if EXIT_AT == 3
  return;
#endif
  if (is_inj) { STAMPS_OUT(); return; }

  // ---- wait for every block's low-rank words, then up projection ----
  const uint32_t target = (((prev_word >> 16) + 1u) & 0xffffu);
  __shared__ uint32_t s_target;
  if (t < 8 && t == 0) s_target = target;
  __syncthreads();
  const uint32_t tgt = s_target;
  {
    uint32_t wds[2 * MT];
    bool ok = true;
    do {
      ok = true;
      if (t < NB_DOWN) {
#pragma unroll
        for (int w = 0; w < 2 * MT; w++) {
          wds[w] = __hip_atomic_load(slots + t * 8 + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          ok = ok && ((wds[w] >> 16) == tgt);
        }
      }
    } while (!__syncthreads_and(ok));
    if (t < NB_DOWN) {
#pragma unroll
      for (int w = 0; w < 2 * MT; w++) lora_s[w >> 1][2 * t + (w & 1)] = (uint16_t)(wds[w] & 0xffffu);
    }
  }
  __syncthreads();
  STAMP(5);

#pragma unroll
  for (int m = 0; m < MT; m++) asm volatile("" : "+v"(pres[m]), "+v"(pbo[m]));
  asm volatile("" : "+v"(pnw));
  const float nwv = 1.f + bf2f(pnw);
#pragma unroll
  for (int m = 0; m < MT; m++) {
    float g = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const uint4 lv = *(const uint4*)&lora_s[m][q * 64 + k * 8];
      const uint32_t lw[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t uw[4] = {uv[k].x, uv[k].y, uv[k].z, uv[k].w};
#pragma unroll
      for (int p = 0; p < 4; p++) g += lo(uw[p]) * lo(lw[p]) + hi(uw[p]) * hi(lw[p]);
    }
    g += __shfl_xor(g, 1);
    g += __shfl_xor(g, 2);
    const float scs = sidx == 0 ? sc[m][0] : sidx == 1 ? sc[m][1] : sidx == 2 ? sc[m][2] : sc[m][3];
    const float rrs = sidx == 0 ? rr[m][0] : sidx == 1 ? rr[m][1] : sidx == 2 ? rr[m][2] : rr[m][3];
    const float r2 = bf2f(f2bf(bf2f(pres[m]) + bf2f(pbo[m]) * scs));
    const float xn = bf2f(f2bf(r2 * rrs * nwv));
    float gated = xn / (1.f + __expf(-g));
    gated += __shfl_xor(gated, 4);
    gated += __shfl_xor(gated, 8);
    if ((t & 15) == 0 && m < M) bin[(size_t)m * D + c0 + c] = f2bf(gated * 0.25f);
  }
  STAMP(6);
  STAMPS_OUT();
}

extern "C" int hc_fused_launch(const void* res, const void* bo, const void* inj, int inj_stride, const void* nw,
                               const void* wd, const void* wu, void* r2o, void* bin, void* packed, void* slots,
                               int M, float eps, void* stream) {
  dim3 grid(NB_DOWN + 2), blk(NT);
  hipStream_t st = (hipStream_t)stream;
#define L(MT, LP) hc_fused<MT, LP><<<grid, blk, 0, st>>>((const uint16_t*)res, (const uint16_t*)bo, (const uint16_t*)inj, inj_stride, (const uint16_t*)nw, (const uint16_t*)wd, (const uint16_t*)wu, (uint16_t*)r2o, (uint16_t*)bin, (uint16_t*)packed, (uint32_t*)slots, M, eps)
  if (M <= 1) L(1, 4); else if (M == 2) L(2, 5); else L(4, 6);
  return (int)hipGetLastError();
}
extern "C" int hc_dbg_read(unsigned long long* host) { return (int)hipMemcpyFromSymbol(host, HIP_SYMBOL(g_dbg), sizeof(unsigned long long) * 1320); }

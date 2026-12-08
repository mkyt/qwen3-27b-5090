// Qwen4's own kernels (see ops.h). First versions for correctness: simple grids, fp32 math, no fusion.
#include "ops.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <vector>

#include "kv_quant.cuh"
#include "launch.cuh"
#include "mma.cuh"
#include "qwen4.h"

namespace q27::qw4 {
namespace {

using M = Qwen4_35B_A3B;
constexpr int kD = M::kHidden;
constexpr int kHD = M::kHc * M::kHidden;  // 8192: the residual's width

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the result.
__device__ float block_sum(float v) {
  __shared__ float red[32];
  __shared__ float total;
  v = warp_sum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  __syncthreads();  // (red may still be read by a previous call)
  if (l == 0) red[w] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int i = 0; i < int(blockDim.x / 32); i++) s += red[i];
    total = s;
  }
  __syncthreads();
  return total;
}

int blocks(int64_t n, int t) { return int((n + t - 1) / t); }

// ---------------------------------------------------------------- generic

__global__ void rms_rows_kernel(const float* x, int64_t ld, int D, const float* w, int wrows, float eps, float* out) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x;
  const float* xr = x + r * ld;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xr[d] * xr[d];
  const float inv = rsqrtf(block_sum(ss) / D + eps);
  const float* wr = w + int64_t(r % wrows) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) out[int64_t(r) * D + d] = xr[d] * inv * wr[d];
}

// The same for D = 1024 N (N <= 8, rows 16-byte aligned): a thread's float4s loaded once and kept.
template <int N>
__global__ void rms_rows_vec_kernel(const float* x, int64_t ld, const float* w, int wrows, float eps, float* out) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = 1024 * N;
  const int r = blockIdx.x;
  const float4* xr = reinterpret_cast<const float4*>(x + r * ld);
  float4 v[N];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < N; j++) {
    v[j] = xr[j * 256 + threadIdx.x];
    ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
  }
  const float inv = rsqrtf(block_sum(ss) / D + eps);
  const float4* wr = reinterpret_cast<const float4*>(w + int64_t(r % wrows) * D);
  float4* o = reinterpret_cast<float4*>(out + int64_t(r) * D);
#pragma unroll
  for (int j = 0; j < N; j++) {
    const float4 wv = wr[j * 256 + threadIdx.x];
    o[j * 256 + threadIdx.x] = make_float4(v[j].x * inv * wv.x, v[j].y * inv * wv.y, v[j].z * inv * wv.z, v[j].w * inv * wv.w);
  }
}

__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Thread per (row, block of 32).
// Block per row.
__global__ void mm_rows_kernel(const bf16* mm, const int32_t* ids, int V, int K, float* out) {
  pdl_trigger();
  pdl_wait();
  const int id = ids[blockIdx.x];
  if (id < V) return;
  const bf16* src = mm + int64_t(id - V) * K;
  float* o = out + int64_t(blockIdx.x) * K;
  for (int c = threadIdx.x; c < K; c += blockDim.x) o[c] = __bfloat162float(src[c]);
}

// Rows ids[0..n) of an IQ4_NL table (row_bytes a multiple of 8, the table 8-byte aligned) to fp32. The table may be
// in pinned host memory (the n-gram table, read over PCIe): a CTA first copies its rows to shared memory in 8-byte
// words (one load per word, the warp's loads to consecutive words), then decodes from there. (Reading the blocks
// byte by byte from host memory took a PCIe round trip per byte: 0.28 GB/s.)
constexpr int kIq4StageBytes = 4608;
__global__ void __launch_bounds__(256) iq4nl_rows_kernel(const uint8_t* src, int64_t row_bytes, const int32_t* ids,
                                                         int n, int K, int rows_per_cta, float* out) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) uint8_t st[kIq4StageBytes];
  const int r0 = blockIdx.x * rows_per_cta, rows = min(rows_per_cta, n - r0);
  const int wpr = int(row_bytes / 8);
  for (int w = threadIdx.x; w < rows * wpr; w += blockDim.x) {
    const int r = w / wpr, wi = w % wpr;
    reinterpret_cast<uint2*>(st)[w] = reinterpret_cast<const uint2*>(src + int64_t(ids[r0 + r]) * row_bytes)[wi];
  }
  __syncthreads();
  for (int o = threadIdx.x; o < rows * K; o += blockDim.x) {
    const int r = o / K, col = o % K, j = col % 32;
    const uint8_t* p = st + r * row_bytes + (col / 32) * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(p));
    const uint8_t q = p[2 + j % 16];
    out[int64_t(r0 + r) * K + col] = d * kIq4nl[j < 16 ? q & 15 : q >> 4];
  }
}

// y [T][N] = x [T][K] . w [N][K]^T in fp32: tiles of 128 tokens x 64 outputs, 256 threads with 8 x 4 outputs each,
// K steps of 16 (the next step's loads in registers while this one runs). K split `splits` ways (the CTAs of split s
// take [s K / splits, (s + 1) K / splits) and write part[s][T][N], summed by linear_reduce_kernel in split order).
// Needs K a multiple of 16 * splits and ldx of 4.
constexpr int kLinBM = 128, kLinBN = 64, kLinBK = 16;
template <class W>
__device__ __forceinline__ float4 wload4(const W* w, int64_t i);
template <>
__device__ __forceinline__ float4 wload4<bf16>(const bf16* w, int64_t i) {
  const uint2 r = __ldg(reinterpret_cast<const uint2*>(w + i));
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&r);
  const float2 a = __bfloat1622float2(b[0]), c = __bfloat1622float2(b[1]);
  return make_float4(a.x, a.y, c.x, c.y);
}

template <class W>
__global__ void __launch_bounds__(256) linear_kernel(const float* x, int64_t ldx, const W* w, int T, int N, int K,
                                                     int splits, float* y, float* part) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) float xs[2][kLinBK][kLinBM + 4];
  __shared__ __align__(16) float ws[2][kLinBK][kLinBN + 4];
  const int n0 = blockIdx.x * kLinBN, t0 = blockIdx.y * kLinBM, sp = blockIdx.z;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int ks = K / splits, kb = sp * ks;
  // loads: x rows tid / 4 and tid / 4 + 64, w row tid / 4; 4 consecutive k at (tid % 4) * 4
  const int lr = threadIdx.x / 4, lc = (threadIdx.x % 4) * 4;
  const int xr0 = min(t0 + lr, T - 1), xr1 = min(t0 + lr + 64, T - 1), wr = min(n0 + lr, N - 1);
  const float* xp0 = x + int64_t(xr0) * ldx + kb + lc;
  const float* xp1 = x + int64_t(xr1) * ldx + kb + lc;
  const W* wp = w + int64_t(wr) * K + kb + lc;
  float4 ra = *reinterpret_cast<const float4*>(xp0), rb = *reinterpret_cast<const float4*>(xp1);
  float4 rw = wload4<W>(wp, 0);
  auto store = [&](int buf) {
    xs[buf][lc + 0][lr] = ra.x, xs[buf][lc + 1][lr] = ra.y, xs[buf][lc + 2][lr] = ra.z, xs[buf][lc + 3][lr] = ra.w;
    xs[buf][lc + 0][lr + 64] = rb.x, xs[buf][lc + 1][lr + 64] = rb.y;
    xs[buf][lc + 2][lr + 64] = rb.z, xs[buf][lc + 3][lr + 64] = rb.w;
    ws[buf][lc + 0][lr] = rw.x, ws[buf][lc + 1][lr] = rw.y, ws[buf][lc + 2][lr] = rw.z, ws[buf][lc + 3][lr] = rw.w;
  };
  store(0);
  __syncthreads();
  float acc[8][4] = {};
  const int steps = ks / kLinBK;
  for (int st = 0; st < steps; st++) {
    const int buf = st % 2;
    if (st + 1 < steps) {
      const int k = (st + 1) * kLinBK;
      ra = *reinterpret_cast<const float4*>(xp0 + k);
      rb = *reinterpret_cast<const float4*>(xp1 + k);
      rw = wload4<W>(wp, k);
    }
#pragma unroll
    for (int c = 0; c < kLinBK; c++) {
      const float4 a0 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8]);
      const float4 a1 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8 + 4]);
      const float4 b = *reinterpret_cast<const float4*>(&ws[buf][c][tx * 4]);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
    }
    if (st + 1 < steps) store(buf ^ 1);
    __syncthreads();
  }
  float* d = splits > 1 ? part + int64_t(sp) * T * N : y;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int t = t0 + ty * 8 + i;
    if (t >= T) break;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n = n0 + tx * 4 + j;
      if (n < N) d[int64_t(t) * N + n] = acc[i][j];
    }
  }
}

__global__ void linear_reduce_kernel(const float* part, int splits, int64_t n, float* y) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = part[i];
  for (int sp = 1; sp < splits; sp++) v += part[sp * n + i];
  y[i] = v;
}

// Few tokens (T <= kGemvMax): a warp per output n, its lanes over K in pieces of 8 weights.
constexpr int kGemvMax = 8;
constexpr int kGemvOuts = 4;  // outputs a CTA for 3 or more tokens (8: slower for a verify block of 8)
constexpr int kGemvRows = 16;  // tokens up to which linear_* runs as gemv calls (the verify block's kSpecMax)
template <class W>
__device__ __forceinline__ void wload(const W* w, int64_t i, float (&v)[8]);
template <>
__device__ __forceinline__ void wload<bf16>(const bf16* w, int64_t i, float (&v)[8]) {
  const uint4 r = __ldg(reinterpret_cast<const uint4*>(w + i));
  const bf16* b = reinterpret_cast<const bf16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __bfloat162float(b[j]);
}

// Block per kO outputs n0 .. n0 + kO - 1 (kO > 1: each x load serves kO weight rows; the token rows of x are read once
// a CTA instead of once an output): warp w takes the K quarter [w K / 4, (w + 1) K / 4), lanes 8 values apart. An
// (output, token)'s arithmetic does not depend on kO or kT (the same expression in the same K order, the same sum of
// the warps).
template <class W, int kT, int kO>
__global__ void __launch_bounds__(128) gemv_kernel(const float* x, int64_t ldx, const W* w, int N, int K, float* y) {
  pdl_trigger();
  pdl_wait();
  const int n0 = blockIdx.x * kO, warp = threadIdx.x / 32, lane = threadIdx.x % 32, kq = K / 4;
  float acc[kO][kT] = {};
  for (int k = warp * kq + lane * 8; k < (warp + 1) * kq; k += 256) {
    float wv[kO][8];
#pragma unroll
    for (int o = 0; o < kO; o++)
      if (n0 + o < N) wload<W>(w, int64_t(n0 + o) * K + k, wv[o]);
#pragma unroll
    for (int t = 0; t < kT; t++) {
      const float4 a = *reinterpret_cast<const float4*>(x + t * ldx + k);
      const float4 b = *reinterpret_cast<const float4*>(x + t * ldx + k + 4);
#pragma unroll
      for (int o = 0; o < kO; o++)
        acc[o][t] += wv[o][0] * a.x + wv[o][1] * a.y + wv[o][2] * a.z + wv[o][3] * a.w + wv[o][4] * b.x +
                     wv[o][5] * b.y + wv[o][6] * b.z + wv[o][7] * b.w;
    }
  }
  __shared__ float red[4][kO][kT];
#pragma unroll
  for (int o = 0; o < kO; o++)
#pragma unroll
    for (int t = 0; t < kT; t++) {
      const float v = warp_sum(acc[o][t]);
      if (lane == 0) red[warp][o][t] = v;
    }
  __syncthreads();
  for (int i = threadIdx.x; i < kO * kT; i += blockDim.x) {
    const int o = i / kT, t = i % kT;
    if (n0 + o < N) y[int64_t(t) * N + n0 + o] = red[0][o][t] + red[1][o][t] + red[2][o][t] + red[3][o][t];
  }
}

constexpr int kLinWave = 2 * 170;  // CTAs (2 per SM)
template <class W>
void linear_launch(const float* x, int64_t ldx, const W* w, int T, int N, int K, float* y, float* ws, size_t ws_bytes,
                   cudaStream_t s, bool gemv) {
  if (T == 0) return;
  if ((T <= kGemvRows || gemv) && K % 1024 == 0 && ldx % 4 == 0) {
    // (up to kGemvRows tokens as gemv calls of at most kGemvMax rows: every row the same arithmetic as one token's,
    // so a speculative verify block gives a decode step's results; gemv: any T, in calls of up to 32 rows)
    for (int t0 = 0; t0 < T;) {
      const float* xt = x + t0 * ldx;
      float* yt = y + int64_t(t0) * N;
      const int n = gemv && T - t0 >= 32 ? 32
                  : gemv && T - t0 == 24 ? 24
                  : gemv && T - t0 >= 16 ? 16
                                         : std::min(kGemvMax, T - t0);
      switch (n) {
#define Q4_GEMV(TT, KO)                                                                                      \
  case TT: {                                                                                                 \
    constexpr int kO = KO;                                                                                   \
    launch_pdl(gemv_kernel<W, TT, kO>, dim3((N + kO - 1) / kO), dim3(128), 0, s, xt, ldx, w, N, K, yt);      \
  } break;
        Q4_GEMV(1, 1) Q4_GEMV(2, 1) Q4_GEMV(3, kGemvOuts) Q4_GEMV(4, kGemvOuts) Q4_GEMV(5, kGemvOuts)
        Q4_GEMV(6, kGemvOuts) Q4_GEMV(7, kGemvOuts) Q4_GEMV(8, kGemvOuts) Q4_GEMV(16, kGemvOuts)
        Q4_GEMV(24, 2) Q4_GEMV(32, kGemvOuts)
#undef Q4_GEMV
      }
      Q27_CUDA(cudaGetLastError());
      t0 += n;
    }
  } else {
    Q27_CHECK(K % kLinBK == 0 && ldx % 4 == 0, "linear: K a multiple of 16, ldx of 4");
    const int ctas = blocks(N, kLinBN) * blocks(T, kLinBM);
    int splits = 1;  // up to ~2 waves of CTAs, splits of 256 or more
    while (splits < 8 && ctas * splits * 2 <= kLinWave && K % (kLinBK * splits * 2) == 0 && K / (splits * 2) >= 256 &&
           size_t(splits) * 2 * T * N * 4 <= ws_bytes)
      splits *= 2;
    launch_pdl(linear_kernel<W>, dim3(blocks(N, kLinBN), blocks(T, kLinBM), splits), dim3(256), 0, s, x, ldx, w, T, N,
               K, splits, y, ws);
    if (splits > 1) {
      Q27_CUDA(cudaGetLastError());
      const int64_t n = int64_t(T) * N;
      launch_pdl(linear_reduce_kernel, dim3(blocks(n, 256)), dim3(256), 0, s, ws, splits, n, y);
    }
  }
  Q27_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- q8_1 epilogues
// A warp's 32 consecutive values v (lane i: value i) of one q8_1 block -> q (lane's byte), ds (lane 0): quant_q8_1's
// arithmetic (d = amax / 127, codes roundf(v / d), (d16, d16 * sum)).
__device__ __forceinline__ void q8_1_warp(float v, int8_t* q, float2* ds) {
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float d = am / 127.f;
  const int c = am == 0.f ? 0 : int(roundf(v / d));
  int sum = c;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  *q = int8_t(c);
  if ((threadIdx.x & 31) == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    *ds = make_float2(d16, d16 * float(sum));
  }
}

// Block per row of kD (256 threads, 8 values each): x / rms(x) * w[r % wrows] as q8_1 (q [rows][kD], ds [rows][kD / 32]:
// rows r = t * kHc + s are the token's [kHc * kD] row), and rinv[r] = 1 / rms(x) (mix_quant recomputes the values).
__global__ void __launch_bounds__(256) rms_quant_kernel(const float* x, int64_t ld, const float* w, int wrows,
                                                        float eps, float* rinv, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, i0 = threadIdx.x * 8;
  const float* xr = x + r * ld;
  const float4 a = *reinterpret_cast<const float4*>(xr + i0), b = *reinterpret_cast<const float4*>(xr + i0 + 4);
  float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) ss += v[j] * v[j];
  const float inv = rsqrtf(block_sum(ss) / kD + eps);
  const float* wr = w + int64_t(r % wrows) * kD + i0;
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = v[j] * inv * wr[j], am = fmaxf(am, fabsf(v[j]));
  if (threadIdx.x == 0) rinv[r] = inv;
  // q8_1 blocks of 32: 4 threads
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  const float d = am / 127.f;
  int sum = 0;
  uint32_t pk[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int c = am == 0.f ? 0 : int(roundf(v[j] / d));
    sum += c;
    pk[j / 4] |= uint32_t(uint8_t(int8_t(c))) << (8 * (j % 4));
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  *reinterpret_cast<uint2*>(q + int64_t(r) * kD + i0) = make_uint2(pk[0], pk[1]);
  if (threadIdx.x % 4 == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    ds[int64_t(r) * (kD / 32) + threadIdx.x / 4] = make_float2(d16, d16 * float(sum));
  }
}

// The residual update of a sub-layer, then the next read's RMSNorm and q8_1 (rms_quant), block per token t (256
// threads, 8 values each; y read once for the token's rows r = t * kHc + s, or for kHc / gridDim.y of them: few tokens
// spread the rows over blockIdx.y): h[r] += 2 sigmoid(lo[t][kHcRank + s] / kHc)
// * y[t], y the dense output (kMoe false) or the MoE's (hc_combine_moe's y); then q / ds / rinv as rms_quant with the
// weight w (rows kHc).
struct MoeY {
  const float* ey;
  const int32_t* slot;
  const float *w, *sh, *sg;
  int sgld;
};
template <bool kMoe>
__global__ void __launch_bounds__(256) combine_rms_quant_kernel(float* h, const float* y, MoeY my, const float* lo,
                                                                int ld, const float* w, float eps, float* rinv,
                                                                int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, i0 = threadIdx.x * 8;
  float yv[8];
  if constexpr (kMoe) {
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] = 0.f;
#pragma unroll
    for (int e = 0; e < M::kExpertsUsed; e++) {
      const float we = my.w[t * M::kExpertsUsed + e];
      const float* er = my.ey + int64_t(my.slot ? my.slot[t * M::kExpertsUsed + e] : t * M::kExpertsUsed + e) * kD + i0;
      const float4 a = *reinterpret_cast<const float4*>(er), b = *reinterpret_cast<const float4*>(er + 4);
      const float ev[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 8; j++) yv[j] += we * ev[j];
    }
    const float g = sigmoidf(my.sg[int64_t(t) * my.sgld]);
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] += my.sh[int64_t(t) * kD + i0 + j] * g;
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] = y[int64_t(t) * kD + i0 + j];
  }
  const int per = M::kHc / gridDim.y;
#pragma unroll 1
  for (int sidx = blockIdx.y * per; sidx < (blockIdx.y + 1) * per; sidx++) {
    const int r = t * M::kHc + sidx;
    const float c = 2.f * sigmoidf(lo[int64_t(t) * ld + M::kHcRank + sidx] / M::kHc);
    float* hr = h + int64_t(r) * kD + i0;
    const float4 a = *reinterpret_cast<const float4*>(hr), b = *reinterpret_cast<const float4*>(hr + 4);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = v[j] + c * yv[j];
    *reinterpret_cast<float4*>(hr) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(hr + 4) = make_float4(v[4], v[5], v[6], v[7]);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) ss += v[j] * v[j];
    const float inv = rsqrtf(block_sum(ss) / kD + eps);
    if (threadIdx.x == 0) rinv[r] = inv;
    const float* wr = w + int64_t(sidx) * kD + i0;
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = v[j] * inv * wr[j], am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float d = am / 127.f;
    int sum = 0;
    uint32_t pk[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int cq = am == 0.f ? 0 : int(roundf(v[j] / d));
      sum += cq;
      pk[j / 4] |= uint32_t(uint8_t(int8_t(cq))) << (8 * (j % 4));
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    *reinterpret_cast<uint2*>(q + int64_t(r) * kD + i0) = make_uint2(pk[0], pk[1]);
    if (threadIdx.x % 4 == 0) {
      const float d16 = __half2float(__float2half_rn(d));
      ds[int64_t(r) * (kD / 32) + threadIdx.x / 4] = make_float2(d16, d16 * float(sum));
    }
  }
}

// q8_1 of silu(lo[t][i] / kHc), i < kHcRank (thread per value).
__global__ void act_quant_kernel(const float* lo, int ld, int T, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // T * kHcRank is a multiple of 256
  const int64_t t = i / M::kHcRank, j = i % M::kHcRank;
  q8_1_warp(siluf(lo[t * ld + j] / M::kHc), q + i, ds + i / 32);
}

// hc_mix of xn = h * rinv * w (as rms_quant computed it), and its output as q8_1 (thread per value).
__global__ void mix_quant_kernel(const float* h, const float* rinv, const float* w, const float* gate, int T,
                                 float* mixed, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // T * kD is a multiple of 256
  const int64_t t = i / kD, n = i % kD;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const int64_t j = t * kHD + k * kD + n;
    s += h[j] * rinv[t * M::kHc + k] * w[k * kD + n] * sigmoidf(gate[j]);
  }
  s /= M::kHc;
  mixed[i] = s;
  q8_1_warp(s, q + i, ds + i / 32);
}

// hc_up (Q8_0 [kHD][kHcRank], tiled: with one chunk, row r's 272-byte unit at w + 272 r) and mix_quant in one kernel
// for more than 64 tokens: the gate (32 KB a token) stays in shared memory. CTA (32 outputs n, 64 tokens), 8 warps:
// warp w takes rows k kD + n of stream k = w / 2, n of half w % 2, and the tokens' 8 n8 tiles. The products and their
// fp32 updates are gemm_gg's (gg_many_kernel, Q8_0: acc = fma(s_row d_tok, c, acc) per 32 values in order), and the
// mix the expression of mix_quant_kernel in the same order, so the outputs are the same bit for bit.
constexpr int kUpMixToks = 64, kUpMixRow = M::kHcRank + 16;
__global__ void __launch_bounds__(256) hc_up_mix_kernel(const int8_t* a, const float2* ads, const uint8_t* wt,
                                                        const float* h, const float* rinv, const float* w,
                                                        int T, float* mixed, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  constexpr int kU = 272, kSteps = M::kHcRank / 32;
  __shared__ __align__(16) uint8_t sm[kUpMixToks * M::kHc * 32 * 4];  // codes + (d, S), then the gate tile
  static_assert(kUpMixToks * kUpMixRow + kUpMixToks * kSteps * 8 <= int(sizeof(sm)), "hc_up_mix: shared memory");
  int8_t* xs = reinterpret_cast<int8_t*>(sm);
  float2* dss = reinterpret_cast<float2*>(sm + kUpMixToks * kUpMixRow);
  const int n0 = blockIdx.x * 32, t0 = blockIdx.y * kUpMixToks;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  for (int i = threadIdx.x; i < kUpMixToks * (M::kHcRank / 16); i += 256) {
    const int r = i / (M::kHcRank / 16), p = i % (M::kHcRank / 16);
    const int tok = min(t0 + r, T - 1);
    *reinterpret_cast<uint4*>(xs + r * kUpMixRow + 16 * p) =
        *reinterpret_cast<const uint4*>(a + int64_t(tok) * M::kHcRank + 16 * p);
  }
  for (int i = threadIdx.x; i < kUpMixToks * kSteps; i += 256) {
    const int r = i / kSteps, u = i % kSteps;
    dss[u * kUpMixToks + r] = ads[int64_t(min(t0 + r, T - 1)) * kSteps + u];
  }
  __syncthreads();
  const int k = warp / 2, row0 = k * kD + n0 + 16 * (warp % 2);
  const uint8_t* u0 = wt + int64_t(row0 + g) * kU;
  const uint8_t* u1 = wt + int64_t(row0 + g + 8) * kU;
  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int u = 0; u < kSteps; u++) {
    const uint32_t af[4] = {*reinterpret_cast<const uint32_t*>(u0 + 16 + 32 * u + 4 * t),
                            *reinterpret_cast<const uint32_t*>(u1 + 16 + 32 * u + 4 * t),
                            *reinterpret_cast<const uint32_t*>(u0 + 16 + 32 * u + 16 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(u1 + 16 + 32 * u + 16 + 4 * t)};
    const float s0 = __half2float(*reinterpret_cast<const __half*>(u0 + 2 * u));
    const float s1 = __half2float(*reinterpret_cast<const __half*>(u1 + 2 * u));
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const int8_t* xr = xs + (nt * 8 + g) * kUpMixRow + 32 * u;
      const uint32_t bf[2] = {*reinterpret_cast<const uint32_t*>(xr + 4 * t),
                              *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t)};
      int c[4];
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%10, %10, %10, %10};\n"
          : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
          : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[1]), "r"(0));
      const float2 da = dss[u * kUpMixToks + nt * 8 + 2 * t], db = dss[u * kUpMixToks + nt * 8 + 2 * t + 1];
      float* a4 = acc[nt];
      a4[0] = fmaf(s0 * da.x, float(c[0]), a4[0]);
      a4[1] = fmaf(s0 * db.x, float(c[1]), a4[1]);
      a4[2] = fmaf(s1 * da.x, float(c[2]), a4[2]);
      a4[3] = fmaf(s1 * db.x, float(c[3]), a4[3]);
    }
  }
  __syncthreads();  // (the codes are read: the gate tile [token][k][32] over them)
  float* gt = reinterpret_cast<float*>(sm);
  const int nl = 16 * (warp % 2) + g;
#pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    const int tk = nt * 8 + 2 * t;
    gt[(tk * M::kHc + k) * 32 + nl] = acc[nt][0];
    gt[((tk + 1) * M::kHc + k) * 32 + nl] = acc[nt][1];
    gt[(tk * M::kHc + k) * 32 + nl + 8] = acc[nt][2];
    gt[((tk + 1) * M::kHc + k) * 32 + nl + 8] = acc[nt][3];
  }
  __syncthreads();
  const int64_t n = n0 + lane;
  for (int r = warp; r < kUpMixToks; r += 8) {  // (warp-uniform: q8_1_warp's shuffles)
    const int64_t tt = t0 + r;
    if (tt >= T) break;
    float sv = 0.f;
#pragma unroll
    for (int kk = 0; kk < M::kHc; kk++) {
      const int64_t j = tt * kHD + kk * kD + n;
      sv += h[j] * rinv[tt * M::kHc + kk] * w[kk * kD + n] * sigmoidf(gt[(r * M::kHc + kk) * 32 + lane]);
    }
    sv /= M::kHc;
    const int64_t i = tt * kD + n;
    mixed[i] = sv;
    q8_1_warp(sv, q + i, ds + i / 32);
  }
}

// ---------------------------------------------------------------- hyper-connections

__global__ void hc_repeat_kernel(const float* x, int T, float* h) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, n = i % kD;
  h[i] = x[t * kD + n];
}

__global__ void hc_act_kernel(const float* lo, int ld, int T, float* a) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kHcRank) return;
  const int64_t t = i / M::kHcRank, j = i % M::kHcRank;
  a[i] = siluf(lo[t * ld + j] / M::kHc);
}

__global__ void hc_mix_kernel(const float* xn, const float* gate, int T, float* mixed) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kD) return;
  const int64_t t = i / kD, n = i % kD;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const int64_t j = t * kHD + k * kD + n;
    s += xn[j] * sigmoidf(gate[j]);
  }
  mixed[i] = s / M::kHc;
}

__global__ void hc_add_kernel(float* h, const float* y, int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  h[i] += y[(i / kHD) * kD + i % kD];
}

__global__ void hc_combine_kernel(float* h, const float* y, const float* lo, int ld, int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, s = (i / kD) % M::kHc, n = i % kD;
  h[i] += 2.f * sigmoidf(lo[t * ld + M::kHcRank + s] / M::kHc) * y[t * kD + n];
}

// ---------------------------------------------------------------- PLE

__global__ void ple_rows_kernel(const int32_t* ids, int T, const int32_t* prev, PleIds p, int32_t* rows) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  auto tok = [&](int j) -> int64_t { return j >= 0 ? ids[j] : prev[2 + j]; };
  const int64_t eos = M::kPleEos;
  const int64_t c0 = ids[t];
  int64_t c1 = tok(t - 1);
  bool cut = c1 == eos;
  c1 = cut ? eos : c1;
  int64_t c2 = tok(t - 2);
  cut = cut || c2 == eos;
  c2 = cut ? eos : c2;
  const int64_t v2 = (c0 * p.mult[0]) ^ (c1 * p.mult[1]);
  const int64_t v3 = v2 ^ (c2 * p.mult[2]);
  for (int h = 0; h < M::kPleHeads; h++) {
    const int64_t v = h < M::kPleHeadsPerNgram ? v2 : v3;
    rows[int64_t(t) * M::kPleHeads + h] = int32_t(v % p.vocab[h] + p.offset[h]);
  }
}

__global__ void ple_exchange_kernel(const int32_t* rows, int n, int32_t* host_rows, unsigned* req,
                                    const unsigned* done, unsigned* seq) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) host_rows[i] = rows[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x != 0) return;
  const unsigned q = *seq + 1;
  *seq = q;
  volatile unsigned* r = req;
  r[1] = unsigned(n);
  __threadfence_system();
  r[0] = q;
  __threadfence_system();
  const volatile unsigned* d = done;
  while (d[0] != q) __nanosleep(500);
  __threadfence_system();
}

__global__ void ple_prev_kernel(const int32_t* ids, int T, const int32_t* prev, int32_t* prev_out) {
  pdl_trigger();
  pdl_wait();
  if (T == 0) {
    const int32_t a = prev[0], b = prev[1];
    prev_out[0] = a, prev_out[1] = b;
    return;
  }
  const int32_t a = T >= 2 ? ids[T - 2] : prev[1], b = ids[T - 1];
  prev_out[0] = a, prev_out[1] = b;
}

// Block per (t, stream).
__global__ void ple_score_kernel(const float* key, const float* query, int T, float* score) {
  pdl_trigger();
  pdl_wait();
  const int64_t base = int64_t(blockIdx.x) * kD;
  float s = 0.f;
  for (int d = threadIdx.x; d < kD; d += blockDim.x) s += key[base + d] * query[base + d];
  const float g = block_sum(s) / sqrtf(float(kD));
  if (threadIdx.x == 0) {
    const float sg = float(g > 0.f) - float(g < 0.f);
    score[blockIdx.x] = sg * sqrtf(fmaxf(fabsf(g), 1e-6f));
  }
}

__global__ void ple_gate_kernel(const float* value, const float* score, int T, float* gated) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, s = (i / kD) % M::kHc, n = i % kD;
  gated[i] = value[t * kD + n] * sigmoidf(score[t * M::kHc + s]);
}

__global__ void ple_out_kernel(float* h, const float* gated, const float* normed, const float* hist, const float* w,
                               int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int t = int(i / kHD), c = int(i % kHD);
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < M::kPleConvK; k++) {
    const int j = t - (M::kPleConvK - 1 - k) * M::kPleNgram;
    const float x = j >= 0 ? normed[int64_t(j) * kHD + c] : hist[int64_t(c) * M::kPleHist + M::kPleHist + j];
    acc += w[c * M::kPleConvK + k] * x;
  }
  h[i] += gated[i] + siluf(acc);
}

// New history: the last kPleHist entries of [hist | normed] into hist_out; thread per channel (in place when
// hist_out == hist: increasing index).
__global__ void ple_hist_kernel(const float* normed, const float* hist, float* hist_out, int T) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  const float* hc = hist + int64_t(c) * M::kPleHist;
  float* ho = hist_out + int64_t(c) * M::kPleHist;
  for (int i = 0; i < M::kPleHist; i++) {
    const int j = T + i;
    ho[i] = j < M::kPleHist ? hc[j] : normed[int64_t(j - M::kPleHist) * kHD + c];
  }
}

// ---------------------------------------------------------------- GDN

// The conv states of `layers` layers after n of the raw inputs raw [layer][rs][kConvDim] (blockIdx.y: layer):
// out = the last 3 of [in | raw[0 .. n)] (in / out: kConvDim * 3 per layer).
__global__ void gdn_conv_commit_kernel(const float* raw, int rs, int n, const float* in, float* out) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  const int64_t z = blockIdx.y;
  const float* st = in + (z * M::kConvDim + c) * H;
  float* so = out + (z * M::kConvDim + c) * H;
  const float* r = raw + z * rs * M::kConvDim + c;
  for (int i = 0; i < H; i++) {
    const int j = n + i;
    so[i] = j < H ? st[j] : r[int64_t(j - H) * M::kConvDim];
  }
}

__global__ void gdn_state_kernel(const float* qkv, int ld, float* state, int T) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  float* st = state + c * H;
  for (int i = 0; i < H; i++) {
    const int j = T + i;
    st[i] = j < H ? st[j] : qkv[int64_t(j - H) * ld + c];
  }
}

// Many tokens: the conv and the split (see gdn_conv_split in ops.h) over a tile of kConvTile tokens. Block (tile, y) of 256 threads: y < 16 key head y (threads 0-127: its q
// channels, 128-255: its k channels), y >= 16 value heads 2 (y - 16) and 2 (y - 16) + 1 (tiled; 128 threads each).
// A thread keeps its channel's 3 past inputs in registers, so each input is read once (plus 3 at the tile start).
// The conv state is not written (gdn_state_kernel after).
constexpr int kConvTile = 16;
__global__ void __launch_bounds__(256) gdn_conv_split_kernel(const float* qkv, int ld, const float* state,
                                                             const float* w, const float* ba, int ldb, const float* a,
                                                             const float* dt, int T, float* q, float* k, float* v,
                                                             float* g, float* beta) {
  pdl_trigger();
  pdl_wait();
  constexpr int Q = M::kKHeads * M::kKDim, H = M::kConvK - 1;
  const int y = blockIdx.y, j = threadIdx.x, t0 = blockIdx.x * kConvTile;
  const int t1 = min(T, t0 + kConvTile);
  const bool isv = y >= M::kKHeads, isk = !isv && j >= M::kKDim;
  const int d = j % M::kKDim;
  const int hv = isv ? 2 * (y - M::kKHeads) + j / M::kVDim : 0;
  const int c = isv ? 2 * Q + hv * M::kVDim + d : (isk ? Q : 0) + y * M::kKDim + d;
  float hist[H], wc[M::kConvK];
#pragma unroll
  for (int i = 0; i < H; i++) {
    const int tj = t0 - H + i;
    hist[i] = tj >= 0 ? qkv[int64_t(tj) * ld + c] : state[c * H + H + tj];
  }
#pragma unroll
  for (int i = 0; i < M::kConvK; i++) wc[i] = w[c * M::kConvK + i];
  __shared__ float red[2][8];
  for (int t = t0; t < t1; t++) {
    const float in = qkv[int64_t(t) * ld + c];
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < H; i++) acc += wc[i] * hist[i];
    acc += wc[H] * in;
#pragma unroll
    for (int i = 0; i < H - 1; i++) hist[i] = hist[i + 1];
    hist[H - 1] = in;
    const float x = siluf(acc);
    if (isv) {
      const int gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
      v[(int64_t(t) * M::kVHeads + gh) * M::kVDim + d] = x;
      continue;
    }
    float* rb = red[t & 1];  // double-buffered: one barrier per token
    const float sq0 = warp_sum(x * x);
    if (j % 32 == 0) rb[j / 32] = sq0;
    __syncthreads();
    const float* r = rb + (isk ? 4 : 0);
    const float sq = r[0] + r[1] + r[2] + r[3];
    const float n = x * rsqrtf(sq + 1e-6f);
    if (isk)
      k[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n;
    else
      q[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n * rsqrtf(float(M::kKDim));
    if (y == 0 && j < M::kVHeads) {
      const int h = j, gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
      const float* bt = ba + int64_t(t) * ldb;
      const float xa = bt[M::kVHeads + h] + dt[h];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      g[int64_t(t) * M::kVHeads + gh] = sp * a[h];
      beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(bt[h]);
    }
  }
}

// Few tokens: gdn_conv_split_kernel's arithmetic in one block per head over all T tokens. Block y of kKHeads + kVHeads, 256 threads:
// y < 16 key head y (threads 0-127: its q channels, 128-255: its k channels), y >= 16 value head y - 16 (tiled;
// threads 0-127). A thread runs its channel's conv over the T tokens (the 3 past inputs in registers) and writes
// the new state.
__device__ __forceinline__ void gdn_prep_body(const float* qkv, int ld, const float* state, float* state_out,
                                              float* raw, const float* w, const float* ba, int ldb, const float* a,
                                              const float* dt, int T, float* q, float* k, float* v, float* g,
                                              float* beta) {
  constexpr int Q = M::kKHeads * M::kKDim, H = M::kConvK - 1;
  const int y = blockIdx.x, j = threadIdx.x;
  const bool isv = y >= M::kKHeads, isk = !isv && j >= M::kKDim;
  const bool live = !isv || j < M::kVDim;
  const int d = j % M::kKDim;
  const int c = isv ? 2 * Q + (y - M::kKHeads) * M::kVDim + j : (isk ? Q : 0) + y * M::kKDim + d;
  float hist[H] = {}, wc[M::kConvK] = {};
  if (live) {
#pragma unroll
    for (int i = 0; i < H; i++) hist[i] = state[c * H + i];
#pragma unroll
    for (int i = 0; i < M::kConvK; i++) wc[i] = w[c * M::kConvK + i];
  }
  __shared__ float red[8];
  for (int t = 0; t < T; t++) {
    float x = 0.f;
    if (live) {
      const float in = qkv[int64_t(t) * ld + c];
      if (raw) raw[int64_t(t) * M::kConvDim + c] = in;
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < H; i++) acc += wc[i] * hist[i];
      acc += wc[H] * in;
#pragma unroll
      for (int i = 0; i < H - 1; i++) hist[i] = hist[i + 1];
      hist[H - 1] = in;
      x = siluf(acc);
    }
    if (isv) {
      const int hv = y - M::kKHeads, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
      if (live) v[(int64_t(t) * M::kVHeads + gh) * M::kVDim + j] = x;
      continue;
    }
    float sq = warp_sum(x * x);
    __syncthreads();  // (red of the previous token is read)
    if (j % 32 == 0) red[j / 32] = sq;
    __syncthreads();
    const float* r = red + (isk ? 4 : 0);
    sq = r[0] + r[1] + r[2] + r[3];
    const float n = x * rsqrtf(sq + 1e-6f);
    if (isk)
      k[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n;
    else
      q[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n * rsqrtf(float(M::kKDim));
    if (y == 0 && j < M::kVHeads) {
      const int hv = j, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
      const float* bt = ba + int64_t(t) * ldb;
      const float xa = bt[M::kVHeads + hv] + dt[hv];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      g[int64_t(t) * M::kVHeads + gh] = sp * a[hv];
      beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(bt[hv]);
    }
  }
  if (live)
#pragma unroll
    for (int i = 0; i < H; i++) state_out[c * H + i] = hist[i];
}

__global__ void __launch_bounds__(256) gdn_prep_kernel(const float* qkv, int ld, const float* state, float* state_out,
                                                       float* raw, const float* w, const float* ba, int ldb,
                                                       const float* a, const float* dt, int T, float* q, float* k,
                                                       float* v, float* g, float* beta) {
  pdl_trigger();
  pdl_wait();
  gdn_prep_body(qkv, ld, state, state_out, raw, w, ba, ldb, a, dt, T, q, k, v, g, beta);
}

// gdn_prep for every lane (blockIdx.y), each on its rows and its conv state.
__global__ void __launch_bounds__(256) gdn_prep_lanes_kernel(const float* qkv, int ld, GdnLanes L, float* raw,
                                                             const float* w, const float* ba, int ldb, const float* a,
                                                             const float* dt, float* q, float* k, float* v, float* g,
                                                             float* beta) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.y;
  const int64_t r = L.r0[z];
  gdn_prep_body(qkv + r * ld, ld, L.conv[z], L.conv_out[z], raw ? raw + r * M::kConvDim : nullptr, w, ba + r * ldb,
                ldb, a, dt, L.k[z], q + r * M::kKHeads * M::kKDim, k + r * M::kKHeads * M::kKDim,
                v + r * M::kVHeads * M::kVDim, g + r * M::kVHeads, beta + r * M::kVHeads);
}

// Block per (t, tiled value head), 128 threads; the output as q8_1 (a warp: one block of 32).
__global__ void gdn_out_norm_kernel(const float* o, const float* z, int ldz, const float* w, float eps, int8_t* q,
                                    float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
  const float x = o[(int64_t(t) * M::kVHeads + gh) * M::kVDim + d];
  const float inv = rsqrtf(block_sum(x * x) / M::kVDim + eps);
  const int64_t i = int64_t(t) * M::kVHeads * M::kVDim + h * M::kVDim + d;
  q8_1_warp(x * inv * w[d] * sigmoidf(z[int64_t(t) * ldz + h * M::kVDim + d]), q + i, ds + i / 32);
}

// ---------------------------------------------------------------- sparse attention

__device__ __forceinline__ float rope_inv(int i) {
  return 1.f / powf(M::kRopeTheta, float(2 * i) / float(M::kRotaryDim));
}

// The rotary position of frequency i at sequence position p (Mrope).
__device__ __forceinline__ int mrope_pos(const Mrope& mr, int p, int i) {
  if (!mr.lim) return p;
  if (p >= mr.lim[0]) return p + mr.lim[1];
  const int axis = (i % 3 == 1 && i < 33) ? 1 : (i % 3 == 2 && i < 30) ? 2 : 0;
  return mr.tab[3 * p + axis];
}

// x [D] in shared memory, normalized: rotate its first kRotaryDim dims at position pos (thread d writes out[d]).
__device__ __forceinline__ float rope_at(const float* xs, int d, int pos, const Mrope& mr = {}) {
  constexpr int R = M::kRotaryDim, H = R / 2;
  if (d >= R) return xs[d];
  const int i = d % H;
  const float f = float(mrope_pos(mr, pos, i)) * rope_inv(i);
  const float c = cosf(f), s = sinf(f);
  return d < H ? xs[d] * c - xs[d + H] * s : xs[d] * c + xs[d - H] * s;
}

// Row t of a call (Rows): its lane, its position and its page table.
struct RowAt {
  int z, p;
  const int* pt;
};
__device__ __forceinline__ RowAt row_at(const Rows& R, int t) {
  int z = 0;
  for (int i = 1; i < R.n; i++) z = t >= R.r0[i] ? i : z;
  return {z, *R.pos[z] + t - R.r0[z], R.pt[z]};
}

// Block per (t, head), D threads.
__global__ void norm_rope_kernel(const float* x, int64_t ldx, int hstride, int H, int D, const float* w,
                                 const __grid_constant__ Rows R, float eps, float* out) {
  pdl_trigger();
  pdl_wait();
  __shared__ float xs[256];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const RowAt ra = row_at(R, t);
  const float v = x[int64_t(t) * ldx + int64_t(h) * hstride + d];
  const float inv = rsqrtf(block_sum(v * v) / D + eps);
  xs[d] = v * inv * w[d];
  __syncthreads();
  out[(int64_t(t) * H + h) * D + d] = rope_at(xs, d, ra.p, R.mr[ra.z]);
}

// The paged KV (pt: the sequence's page table, kPageTokens cells a page; null: cell = position): the cell of a
// position, the pooled row of a group (a page holds whole groups).
__device__ __forceinline__ int64_t pcell(const int* pt, int c) {
  return pt ? (int64_t(pt[c / kPageTokens]) * kPageTokens) | (c % kPageTokens) : c;
}
__device__ __forceinline__ int64_t pgroup(const int* pt, int g) {
  constexpr int GP = kPageTokens / M::kGroup;
  return pt ? (int64_t(pt[g / GP]) * GP) | (g % GP) : g;
}

// The QSA KV cache (KvType, as Qwen3.8-27B's): a K plane and a V plane per layer, row (cell, KV head) =
// cell * kKvHeads + head of kv_bytes(format) bytes: f16 values (kF16), E4M3 (kF8) or NVFP4 (kF4: codes then scales,
// kv_quant.cuh). The attention kernels convert rows to f16 (exact for all three).
enum KvFmt : int { kF16 = 0, kF8 = 1, kF4 = 2 };
template <int F>
constexpr int kv_bytes() {
  return F == kF16 ? 2 * M::kHeadDim : F == kF8 ? M::kHeadDim : M::kHeadDim / 2 + M::kHeadDim / 16;
}
template <int F, class P>
__device__ __forceinline__ P* kv_at(P* plane, int64_t cell, int head) {
  return plane + (cell * M::kKvHeads + head) * kv_bytes<F>();
}
// Dims d0 .. d0 + 7 (d0 % 8 == 0) of a row as 8 f16.
template <int F>
__device__ __forceinline__ uint4 kv_load8(const uint8_t* row, int d0) {
  if constexpr (F == kF16) return *reinterpret_cast<const uint4*>(row + 2 * d0);
  else if constexpr (F == kF8) return fp8x8_to_f16(*reinterpret_cast<const uint2*>(row + d0));
  else return load8_fp4_h<M>(row, d0);
}
// Dim d of a row (thread d of the row's kHeadDim threads; kF4 quantizes over 16 adjacent lanes).
template <int F>
__device__ __forceinline__ void kv_put(uint8_t* row, float x, int d) {
  if constexpr (F == kF16) reinterpret_cast<__half*>(row)[d] = __float2half_rn(x);
  else if constexpr (F == kF8) row[d] = to_kv<uint8_t>(x);
  else store_fp4<M>(row, x, d);
}

// Block per (row t, KV head), kHeadDim threads.
template <int KF, int VF>
__global__ void kv_store_kernel(const float* k, const float* v, int ldv, const __grid_constant__ Rows R, uint8_t* kc,
                                uint8_t* vc) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim;
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const RowAt ra = row_at(R, t);
  const int64_t cell = pcell(ra.pt, ra.p);
  kv_put<KF>(kv_at<KF>(kc, cell, h), k[(int64_t(t) * M::kKvHeads + h) * D + d], d);
  kv_put<VF>(kv_at<VF>(vc, cell, h), v[int64_t(t) * ldv + h * D + d], d);
}

// The indexer's keys (IdxType): raw keys as F32, BF16 or E4M3 (RF), pooled keys F32 (IdxType::F32) or BF16 (PF).
template <int RF>
__device__ __forceinline__ void raw_put(void* raw, int64_t i, float x) {
  if constexpr (RF == int(IdxType::F32)) static_cast<float*>(raw)[i] = x;
  else if constexpr (RF == int(IdxType::BF16)) static_cast<bf16*>(raw)[i] = __float2bfloat16_rn(x);
  else static_cast<uint8_t*>(raw)[i] = to_kv<uint8_t>(x);
}
template <int RF>
__device__ __forceinline__ float raw_get(const void* raw, int64_t i) {
  if constexpr (RF == int(IdxType::F32)) return static_cast<const float*>(raw)[i];
  else if constexpr (RF == int(IdxType::BF16)) return __bfloat162float(static_cast<const bf16*>(raw)[i]);
  else return from_kv(static_cast<const uint8_t*>(raw)[i]);
}
template <int PF>
__device__ __forceinline__ void pooled_put(void* p, int64_t i, float x) {
  if constexpr (PF == int(IdxType::F32)) static_cast<float*>(p)[i] = x;
  else static_cast<bf16*>(p)[i] = __float2bfloat16_rn(x);
}
// Elements i .. i + 3 (i a multiple of 4).
template <int PF>
__device__ __forceinline__ float4 pooled4(const void* p, int64_t i) {
  if constexpr (PF == int(IdxType::F32)) {
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
  } else {
    const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const bf16*>(p) + i);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

template <int RF>
__global__ void idx_raw_kernel(const float* k, int T, const __grid_constant__ Rows R, void* raw) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kIdxDim) return;
  const RowAt ra = row_at(R, int(i / M::kIdxDim));
  raw_put<RF>(raw, pcell(ra.pt, ra.p) * M::kIdxDim + i % M::kIdxDim, k[i]);
}

// Block per (possibly new group, lane) (k / 4 + 1 blocks a lane: those past the complete ones return), kIdxDim
// threads.
template <int RF, int PF>
__global__ void idx_pool_kernel(const void* raw, const __grid_constant__ Rows R, const float* w, float eps,
                                void* pooled) {
  pdl_trigger();
  pdl_wait();
  __shared__ float xs[M::kIdxDim];
  const int z = blockIdx.y, pos0 = *R.pos[z], g = pos0 / M::kGroup + blockIdx.x, d = threadIdx.x;
  const int* pt = R.pt[z];
  const Mrope& mr = R.mr[z];
  if (g >= (pos0 + R.k[z]) / M::kGroup) return;
  const int64_t r = pcell(pt, g * M::kGroup) * M::kIdxDim + d;  // (a group's cells are consecutive)
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < M::kGroup; i++) s += raw_get<RF>(raw, r + i * M::kIdxDim);
  const float m = s / M::kGroup;
  const float inv = rsqrtf(block_sum(m * m) / M::kIdxDim + eps);
  xs[d] = m * inv * w[d];
  __syncthreads();
  pooled_put<PF>(pooled, pgroup(pt, g) * M::kIdxDim + d, rope_at(xs, d, g * M::kGroup, mr));
}

__device__ __forceinline__ uint32_t order_key(float s) {
  if (!(s == s)) return 0u;
  const uint32_t b = __float_as_uint(s + 0.f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kSelThreads = 256;

// Exclusive scan of one int per thread over the block (kSelThreads); returns this thread's prefix, *total the sum.
__device__ int block_scan(int v, int* total) {
  __shared__ int sc[kSelThreads];
  __syncthreads();
  sc[threadIdx.x] = v;
  __syncthreads();
  for (int o = 1; o < kSelThreads; o <<= 1) {
    const int add = threadIdx.x >= o ? sc[threadIdx.x - o] : 0;
    __syncthreads();
    sc[threadIdx.x] += add;
    __syncthreads();
  }
  *total = sc[kSelThreads - 1];
  return sc[threadIdx.x] - v;
}

// Block per token (row t0 + blockIdx.x of the call), kSelThreads threads. ws: a row of `stride` floats per block.
// Grid (groups / 64, T): warp w of a CTA scores groups 64 x + 8 w .. + 7 of token t (those it has complete):
// order_key(sum_h relu(q[t][h] . pooled[g]) / sqrt(D)) -> keys row t (ws + t * stride).
template <int PF>
__global__ void __launch_bounds__(256) qsa_score_kernel(const float* q, const void* pooled,
                                                        const __grid_constant__ Rows R, float* ws, int64_t stride) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kIdxDim;
  const int t = blockIdx.y;
  const RowAt ra = row_at(R, t);
  const int p = ra.p, n = (p + 1) / M::kGroup;
  const int* pt = ra.pt;
  if (n <= M::kSelGroups) return;  // (all selected: no scores needed)
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g0 = blockIdx.x * 64 + warp * 8;
  if (g0 >= n) return;
  float4 qv[M::kIdxHeads];
#pragma unroll
  for (int h = 0; h < M::kIdxHeads; h++) qv[h] = *reinterpret_cast<const float4*>(q + (int64_t(t) * M::kIdxHeads + h) * D + lane * 4);
  uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(t) * stride);
#pragma unroll 2
  for (int g = g0; g < min(n, g0 + 8); g++) {
    const float4 k4 = pooled4<PF>(pooled, pgroup(pt, g) * D + lane * 4);
    float score = 0.f;
#pragma unroll
    for (int h = 0; h < M::kIdxHeads; h++) {
      const float dd = warp_sum(k4.x * qv[h].x + k4.y * qv[h].y + k4.z * qv[h].z + k4.w * qv[h].w);
      score += fmaxf(dd, 0.f);
    }
    if (lane == 0) keys[g] = order_key(score / sqrtf(float(D)));
  }
}

// Many tokens: the scores as a tiled fp32 GEMM (as linear_kernel) of the rows (token, head) = q [T][4][128] against
// the pooled keys [g][128]: tiles of 32 tokens x 4 heads by 64 groups; a thread's 8 rows are 2 tokens' 4 heads, so
// it sums the heads' relu itself. Keys of row t0 + i go to ws + i * stride (groups the token has complete only).
template <int PF>
__global__ void __launch_bounds__(256) qsa_score_many_kernel(const float* q, const void* pooled, int t0, int T,
                                                             const int* posp, float* ws, int64_t stride,
                                                             const int* pt) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kIdxDim, H = M::kIdxHeads;
  static_assert(H == 4, "qsa_score_many_kernel: a thread's 8 rows are 2 tokens x 4 heads");
  __shared__ __align__(16) float xs[2][kLinBK][kLinBM + 4];
  __shared__ __align__(16) float ks[2][kLinBK][kLinBN + 4];
  const int pos0 = *posp;
  const int g0 = blockIdx.x * kLinBN, r0 = blockIdx.y * kLinBM;  // r0: row (token t0 + r / 4, head r % 4)
  const int nmax = (pos0 + t0 + min(T, (r0 + kLinBM) / H) - 1 + 1) / M::kGroup;  // the tile's last token's groups
  if (g0 >= nmax || nmax <= M::kSelGroups) return;  // (no group of the tile's tokens past their selections)
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int lr = threadIdx.x / 4, lc = (threadIdx.x % 4) * 4;
  const int R = T * H;
  const float* xp0 = q + int64_t(t0 * H + min(r0 + lr, R - 1)) * D + lc;
  const float* xp1 = q + int64_t(t0 * H + min(r0 + lr + 64, R - 1)) * D + lc;
  const int64_t kp = pgroup(pt, min(g0 + lr, nmax - 1)) * D + lc;
  float4 ra = *reinterpret_cast<const float4*>(xp0), rb = *reinterpret_cast<const float4*>(xp1);
  float4 rw = pooled4<PF>(pooled, kp);
  auto store = [&](int buf) {
    xs[buf][lc + 0][lr] = ra.x, xs[buf][lc + 1][lr] = ra.y, xs[buf][lc + 2][lr] = ra.z, xs[buf][lc + 3][lr] = ra.w;
    xs[buf][lc + 0][lr + 64] = rb.x, xs[buf][lc + 1][lr + 64] = rb.y;
    xs[buf][lc + 2][lr + 64] = rb.z, xs[buf][lc + 3][lr + 64] = rb.w;
    ks[buf][lc + 0][lr] = rw.x, ks[buf][lc + 1][lr] = rw.y, ks[buf][lc + 2][lr] = rw.z, ks[buf][lc + 3][lr] = rw.w;
  };
  store(0);
  __syncthreads();
  float acc[8][4] = {};
  constexpr int steps = D / kLinBK;
#pragma unroll 1
  for (int st = 0; st < steps; st++) {
    const int buf = st % 2;
    if (st + 1 < steps) {
      const int k = (st + 1) * kLinBK;
      ra = *reinterpret_cast<const float4*>(xp0 + k);
      rb = *reinterpret_cast<const float4*>(xp1 + k);
      rw = pooled4<PF>(pooled, kp + k);
    }
#pragma unroll
    for (int c = 0; c < kLinBK; c++) {
      const float4 a0 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8]);
      const float4 a1 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8 + 4]);
      const float4 b = *reinterpret_cast<const float4*>(&ks[buf][c][tx * 4]);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
    }
    if (st + 1 < steps) store(buf ^ 1);
    __syncthreads();
  }
  const float inv = 1.f / sqrtf(float(D));
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int tl = (r0 + ty * 8) / H + u;  // token t0 + tl
    if (tl >= T) break;
    const int n = (pos0 + t0 + tl + 1) / M::kGroup;
    if (n <= M::kSelGroups) continue;
    uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(tl) * stride);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int g = g0 + tx * 4 + j;
      if (g >= n) continue;
      float sc = 0.f;
#pragma unroll
      for (int h = 0; h < H; h++) sc += fmaxf(acc[4 * u + h][j], 0.f);
      keys[g] = order_key(sc * inv);
    }
  }
}

// Few tokens: the scores (order keys) of the groups computed by many CTAs first (qsa_score_kernel, keys true).
template <int PF>
__global__ void __launch_bounds__(kSelThreads) qsa_select_kernel(const float* q, const void* pooled, int t0,
                                                                 const __grid_constant__ Rows R, int32_t* sel,
                                                                 int32_t* nsel, float* ws, int64_t stride,
                                                                 bool keys_in) {
  pdl_trigger();
  pdl_wait();
  constexpr int S = M::kSelGroups, D = M::kIdxDim;
  const int t = t0 + blockIdx.x;
  const RowAt ra = row_at(R, t);
  const int p = ra.p, n = (p + 1) / M::kGroup;
  const int* pt = ra.pt;
  int32_t* out = sel + int64_t(t) * S;
  if (n <= S) {
    for (int g = threadIdx.x; g < n; g += kSelThreads) out[g] = g;
    if (threadIdx.x == 0) nsel[t] = n;
    return;
  }
  __shared__ float qs[M::kIdxHeads * D];
  if (!keys_in)
    for (int i = threadIdx.x; i < M::kIdxHeads * D; i += kSelThreads) qs[i] = q[int64_t(t) * M::kIdxHeads * D + i];
  __syncthreads();
  uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(blockIdx.x) * stride);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int g = keys_in ? n : warp; g < n; g += kSelThreads / 32) {
    const float4 k4 = pooled4<PF>(pooled, pgroup(pt, g) * D + lane * 4);
    float score = 0.f;
#pragma unroll
    for (int h = 0; h < M::kIdxHeads; h++) {
      const float* qh = qs + h * D + lane * 4;
      const float dd = warp_sum(k4.x * qh[0] + k4.y * qh[1] + k4.z * qh[2] + k4.w * qh[3]);
      score += fmaxf(dd, 0.f);
    }
    if (lane == 0) keys[g] = order_key(score / sqrtf(float(D)));
  }
  __syncthreads();
  // Radix select of the S-th largest key.
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_remaining;
  uint32_t prefix = 0, mask = 0;
  int remaining = S;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kSelThreads) hist[i] = 0;
    __syncthreads();
    for (int g = threadIdx.x; g < n; g += kSelThreads) {
      const uint32_t key = keys[g];
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int cum = 0, d = 255;
      for (; d > 0; d--) {
        if (cum + hist[d] >= remaining) break;
        cum += hist[d];
      }
      s_prefix = prefix | (uint32_t(d) << shift);
      s_remaining = remaining - cum;
    }
    __syncthreads();
    prefix = s_prefix, remaining = s_remaining;
    mask |= 255u << shift;
  }
  // The keys above the threshold, and the first `remaining` (by index) equal to it, in index order.
  const int per = (n + kSelThreads - 1) / kSelThreads, g0 = threadIdx.x * per, g1 = min(n, g0 + per);
  int eq = 0;
  for (int g = g0; g < g1; g++) eq += keys[g] == prefix;
  int tot;
  int eq_rank = block_scan(eq, &tot);
  int cnt = 0;
  for (int g = g0, r = eq_rank; g < g1; g++) {
    const uint32_t key = keys[g];
    if (key > prefix || (key == prefix && r++ < remaining)) cnt++;
  }
  int at = block_scan(cnt, &tot);
  for (int g = g0, r = eq_rank; g < g1; g++) {
    const uint32_t key = keys[g];
    if (key > prefix || (key == prefix && r++ < remaining)) out[at++] = g;
  }
  if (threadIdx.x == 0) nsel[t] = tot;
}

// The token's cells (the selected groups' cells, then the incomplete group's), split kAttnSplits ways for few tokens
// (up to kAttnSplitMax), else one split.
// Block (t, KV head, split), warp = query head (the 8 of the KV head share the tiles): tiles of 32 cells, K and V
// staged in shared memory by the block; lane j scores cell j, then every lane updates its 8 dims over the tile.
// Partials (m, l, acc[256]) per (t, head, split), then qsa_attn_combine_kernel.
constexpr int kAttnSplits = 32;
constexpr int kAttnSplitMax = 16;  // tokens up to which qsa_attention splits
constexpr int kAttnTile = 32;
constexpr int kKRow = M::kHeadDim + 8;  // K tile row in halves (padded: lanes reading rows j are conflict-free)

template <int KF, int VF, bool kAll>
__global__ void __launch_bounds__(256) qsa_attn_split_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                             const int32_t* sel, const int32_t* nsel,
                                                             const __grid_constant__ Rows R, int splits, float* part) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, rep = M::kHeads / M::kKvHeads, G = M::kGroup;
  __shared__ float qs[rep][D];
  __shared__ __align__(16) __half ks[kAttnTile][kKRow];
  __shared__ __align__(16) __half vs[kAttnTile][D];
  __shared__ int cid[kAttnTile];
  const int t = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const RowAt ra = row_at(R, t);
  const int* pt = ra.pt;
  const int h = kvh * rep + warp, p = ra.p, n = (p + 1) / G;
  const int ns = kAll ? n : nsel[t], nsc = ns * G, nc = nsc + (p + 1 - n * G);
  const int per = (nc + splits - 1) / splits, c0 = sp * per, c1 = min(nc, c0 + per);
  const int32_t* st = kAll ? nullptr : sel + int64_t(t) * M::kSelGroups;
  for (int i = threadIdx.x; i < rep * D; i += 256) qs[i / D][i % D] = q[(int64_t(t) * M::kHeads + kvh * rep) * D + i];
  const float scale = rsqrtf(float(D));
  float acc[8] = {};
  float m = -INFINITY, l = 0.f;
  for (int i0 = c0; i0 < c1; i0 += kAttnTile) {
    __syncthreads();  // (the previous tile is read; qs written)
    if (threadIdx.x < kAttnTile) {
      const int i = i0 + threadIdx.x;
      int cell = -1;
      if (i < c1) {
        const int logical = kAll ? i : (i < nsc ? st[i / G] * G + i % G : n * G + (i - nsc));
        cell = int(pcell(pt, logical));
      }
      cid[threadIdx.x] = cell;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 2 * kAttnTile * (D / 8); i += 256) {
      const int isv = i / (kAttnTile * (D / 8)), j = (i / (D / 8)) % kAttnTile, piece = i % (D / 8);
      const int c = cid[j];
      uint4 v = make_uint4(0, 0, 0, 0);
      if (c >= 0) v = isv ? kv_load8<VF>(kv_at<VF>(vc, c, kvh), piece * 8) : kv_load8<KF>(kv_at<KF>(kc, c, kvh), piece * 8);
      *reinterpret_cast<uint4*>(isv ? &vs[j][piece * 8] : &ks[j][piece * 8]) = v;
    }
    __syncthreads();
    float sc = 0.f;
#pragma unroll 4
    for (int piece = 0; piece < D / 8; piece++) {
      const uint4 kr = *reinterpret_cast<const uint4*>(&ks[lane][piece * 8]);
      const __half2* k2 = reinterpret_cast<const __half2*>(&kr);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 kf = __half22float2(k2[i]);
        sc += qs[warp][piece * 8 + 2 * i] * kf.x + qs[warp][piece * 8 + 2 * i + 1] * kf.y;
      }
    }
    sc = cid[lane] >= 0 ? sc * scale : -INFINITY;
    float mt = sc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
    const float mn = fmaxf(m, mt), corr = expf(m - mn);
    const float pr = expf(sc - mn);
    l = l * corr + warp_sum(pr);
#pragma unroll
    for (int k = 0; k < 8; k++) acc[k] *= corr;
#pragma unroll 8
    for (int j = 0; j < kAttnTile; j++) {
      const float pj = __shfl_sync(0xffffffffu, pr, j);
      const uint4 vr = *reinterpret_cast<const uint4*>(&vs[j][lane * 8]);
      const __half2* v2 = reinterpret_cast<const __half2*>(&vr);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 vf = __half22float2(v2[i]);
        acc[2 * i] += pj * vf.x, acc[2 * i + 1] += pj * vf.y;
      }
    }
    m = mn;
  }
  float* pp = part + ((int64_t(t) * M::kHeads + h) * splits + sp) * (D + 2);
  if (lane == 0) pp[0] = m, pp[1] = l;
#pragma unroll
  for (int k = 0; k < 8; k++) pp[2 + lane * 8 + k] = acc[k];
}

// Many tokens (qsa_attn_pair_kernel): tensor cores (mma m16n8k16 f16, fp32 accumulation), tiles of 32 cells, V tiles
// double-buffered in shared memory by cp.async.
constexpr int kMmaTile = 32;
constexpr int kMmaRow = M::kHeadDim + 8;  // V rows in halves (528 B: ldmatrix conflict-free)
constexpr int kMmaSmem = 2 * kMmaTile * kMmaRow * 2;

// Exclusive scan of one int per thread over a block of 128 threads; *total the sum.
__device__ __forceinline__ int scan128(int v, int* total) {
  __shared__ int sw[4];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) sw[warp] = x;
  __syncthreads();
  int base = 0;
  for (int w = 0; w < warp; w++) base += sw[w];
  *total = sw[0] + sw[1] + sw[2] + sw[3];
  return base + x - v;
}

// Block per (two neighbouring tokens a = 2 blockIdx.x and b = a + 1, KV head), 4 warps. The two tokens share the
// tiles: rows 0..7 of the A operand are a's 8 query heads, rows 8..15 b's, and the cells are the union of the two
// tokens' cells in ascending order (the selected groups of both, then the incomplete group), each token masking the
// cells it did not select, so the K / V of a cell is read once for both. (PM-21: before, a block per token left rows
// 8..15 zero; the pair takes 2 / 3 of the time. The tiles differ from a token alone's, so the online softmax sums in
// another order: about 2e-4 relative to the former kernel's output.)
// Warp w scores cells 8w..8w+7 with S = Q K^T, where the k positions of a lane are a permutation of the dims (q.k does
// not depend on the order): lane (g, t) holds dims 64t + 4kk .. 64t + 4kk + 3 of k step kk, so its K operand is one
// contiguous 128-byte slice of cell 8w + g's row, loaded from global memory into registers a tile ahead, and its Q
// operands the same slices of head g's q of both tokens (registers for the whole loop). The row maxima / sums meet in
// shared memory, P goes to shared memory as f16, and warp w accumulates dims 64w..64w+63 of P V. Partials as
// qsa_attn_split_kernel's (one split).
constexpr int kPairMax = 2 * M::kSelGroups + 1;  // union entries (groups)

template <int KF, int VF>
__global__ void __launch_bounds__(128, 3) qsa_attn_pair_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                               const int32_t* sel, const int32_t* nsel, int T,
                                                               const int* posp, float* part, const int* pt) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, rep = M::kHeads / M::kKvHeads, G = M::kGroup;
  static_assert(rep == 8 && D == 256, "qsa_attn_pair_kernel: 8 query heads of 256 dims per KV head");
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ __align__(16) __half ps[16][kMmaTile + 8];
  __shared__ float red_m[4][16], red_l[4][16];
  __shared__ int32_t ug[kPairMax];  // group << 2 | (selected by a) | (selected by b) << 1
  __shared__ int s_nu;
  const int ta = 2 * blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool hb = ta + 1 < T;
  const int g = lane / 4, tq = lane % 4, c2 = 2 * tq;
  const int pa = *posp + ta, na = (pa + 1) / G, nb = hb ? (pa + 2) / G : -1;
  const int la = nsel[ta], lb = hb ? nsel[ta + 1] : 0;
  const int32_t* sa = sel + int64_t(ta) * M::kSelGroups;
  const int32_t* sb = sa + M::kSelGroups;
  // The union of the sorted selections: each element's place = its index + the other list's elements below it - the
  // common ones counted twice.
  auto lower = [](const int32_t* s, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (s[mid] < x) lo = mid + 1; else hi = mid;
    }
    return lo;
  };
  int common;
  {
    const int per = (la + 127) / 128, i0 = min(la, threadIdx.x * per), i1 = min(la, i0 + per);
    int dup = 0;
    for (int i = i0; i < i1; i++) {
      const int r = lower(sb, lb, sa[i]);
      dup += r < lb && sb[r] == sa[i];
    }
    int before = scan128(dup, &common);
    for (int i = i0; i < i1; i++) {
      const int x = sa[i], r = lower(sb, lb, x);
      const bool d = r < lb && sb[r] == x;
      ug[i + r - before] = x << 2 | 1 | (d ? 2 : 0);
      before += d;
    }
  }
  {
    const int per = (lb + 127) / 128, j0 = min(lb, threadIdx.x * per), j1 = min(lb, j0 + per);
    int dup = 0;
    for (int j = j0; j < j1; j++) {
      const int r = lower(sa, la, sb[j]);
      dup += r < la && sa[r] == sb[j];
    }
    int tot;
    int before = scan128(dup, &tot);
    for (int j = j0; j < j1; j++) {
      const int y = sb[j], r = lower(sa, la, y);
      const bool d = r < la && sa[r] == y;
      if (!d) ug[j + r - before] = y << 2 | 2;
      before += d;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int nu = la + lb - common;
    if (nu == 0 || (ug[nu - 1] >> 2) != na) ug[nu++] = na << 2;  // the incomplete group (b's may be a's last)
    s_nu = nu;
  }
  __syncthreads();
  const int nuc = s_nu * G;
  // Which tokens take union cell ci, and its position.
  auto member = [&](int ci, int& c) {
    if (ci >= nuc) { c = pa; return 0; }
    const int e = ug[ci / G], gr = e >> 2;
    c = gr * G + ci % G;
    return ((e & 1) || (gr == na && c <= pa) ? 1 : 0) | ((e & 2) || (gr == nb && c <= pa + 1) ? 2 : 0);
  };
  // V: f16 rows double-buffered by cp.async (kF16), else the stored rows double-buffered raw (kVRaw bytes from
  // kRawAt) and converted into one f16 buffer per tile.
  constexpr int kVB = kv_bytes<VF>(), kVPieces = kVB / 16, kRawAt = kMmaTile * kMmaRow * 2;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  auto issue_v = [&](int tile) {
    const int i0 = tile * kMmaTile;
    for (int i = threadIdx.x; i < kMmaTile * kVPieces; i += 128) {
      const int j = i / kVPieces, piece = i % kVPieces;
      int c;
      const int mb = member(i0 + j, c);
      const uint32_t dst = VF == kF16 ? sbase + uint32_t(((tile % 2) * kMmaTile * kMmaRow + j * kMmaRow + piece * 8) * 2)
                                      : sbase + uint32_t(kRawAt + ((tile % 2) * kMmaTile + j) * kVB + piece * 16);
      cp_async16z(dst, kv_at<VF>(vc, pcell(pt, c), kvh) + piece * 16, mb != 0);
    }
    cp_commit();
  };
  // K: this lane's 64 dims 64 tq .. 64 tq + 63 of its cell, as stored (kr: f16 8 words, FP8 4, NVFP4 2 and the 4
  // scales in ksc), converted to f16 (kh) before the tile's MMAs.
  uint4 kr[KF == kF16 ? 8 : KF == kF8 ? 4 : 2];
  uint32_t ksc = 0;
  auto load_k = [&](int tile) {
    int c;
    const int mb = member(tile * kMmaTile + 8 * warp + g, c);
    const uint8_t* row = kv_at<KF>(kc, pcell(pt, c), kvh);
    const uint4* src = reinterpret_cast<const uint4*>(row + (KF == kF16 ? 128 : KF == kF8 ? 64 : 32) * tq);
#pragma unroll
    for (int i = 0; i < int(sizeof(kr) / 16); i++) kr[i] = mb ? __ldg(src + i) : make_uint4(0, 0, 0, 0);
    if constexpr (KF == kF4) ksc = mb ? __ldg(reinterpret_cast<const uint32_t*>(row + D / 2) + tq) : 0u;
  };
  const int tiles = (nuc + kMmaTile - 1) / kMmaTile;
  issue_v(0);
  load_k(0);
  uint32_t qa[D / 16][4];  // rows g (a) and g + 8 (b)
  {
    const float* qh = q + (int64_t(ta) * M::kHeads + kvh * rep + g) * D + 64 * tq;
    const float* qb = qh + M::kHeads * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const float4 x = *reinterpret_cast<const float4*>(qh + 4 * kk);
      const float4 y = hb ? *reinterpret_cast<const float4*>(qb + 4 * kk) : make_float4(0.f, 0.f, 0.f, 0.f);
      qa[kk][0] = pack_f16(x.x, x.y), qa[kk][1] = pack_f16(y.x, y.y);
      qa[kk][2] = pack_f16(x.z, x.w), qa[kk][3] = pack_f16(y.z, y.w);
    }
  }
  const float scale = rsqrtf(float(D));
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int tile = 0; tile < tiles; tile++) {
    uint4 kh[8];
    if constexpr (KF == kF16) {
#pragma unroll
      for (int i = 0; i < 8; i++) kh[i] = kr[i];
    } else if constexpr (KF == kF8) {
#pragma unroll
      for (int i = 0; i < 4; i++)
        kh[2 * i] = fp8x8_to_f16(make_uint2(kr[i].x, kr[i].y)), kh[2 * i + 1] = fp8x8_to_f16(make_uint2(kr[i].z, kr[i].w));
    } else {
#pragma unroll
      for (int b = 0; b < 2; b++) fp4x32_to_f16(reinterpret_cast<const uint32_t*>(&kr[b]), ksc >> (16 * b),
                                                reinterpret_cast<uint32_t*>(&kh[4 * b]));
    }
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const uint4 w4 = kh[kk / 2];
      const uint32_t b[2] = {kk % 2 ? w4.z : w4.x, kk % 2 ? w4.w : w4.y};
      mma_f16_16816(sc, qa[kk], b);
    }
    if (tile + 1 < tiles) {
      load_k(tile + 1);
      issue_v(tile + 1);
    }
    const int ci = tile * kMmaTile + 8 * warp + c2;
    int c;
    const int m0 = member(ci, c), m1 = member(ci + 1, c);
    float s[2][2] = {{m0 & 1 ? sc[0] * scale : -INFINITY, m1 & 1 ? sc[1] * scale : -INFINITY},
                     {m0 & 2 ? sc[2] * scale : -INFINITY, m1 & 2 ? sc[3] * scale : -INFINITY}};
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float mx = fmaxf(s[r][0], s[r][1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (tq == 0) red_m[warp][g + 8 * r] = mx;
    }
    __syncthreads();  // (red_m; the previous tile's P read)
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = g + 8 * r;
      const float mn = fmaxf(m[r], fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row])));
      const float ms = mn == -INFINITY ? 0.f : mn;  // (no cell of this token yet)
      corr[r] = expf(m[r] - ms);
      const float p0 = expf(s[r][0] - ms), p1 = expf(s[r][1] - ms);
      float sm = p0 + p1;
      sm += __shfl_xor_sync(0xffffffffu, sm, 1);
      sm += __shfl_xor_sync(0xffffffffu, sm, 2);
      if (tq == 0) red_l[warp][row] = sm;
      *reinterpret_cast<uint32_t*>(&ps[row][8 * warp + c2]) = pack_f16(p0, p1);
      m[r] = mn;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] *= corr[0], acc[j][1] *= corr[0], acc[j][2] *= corr[1], acc[j][3] *= corr[1];
    if (tile + 1 < tiles) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();  // (P, red_l; this tile's V in)
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = g + 8 * r;
      l[r] = l[r] * corr[r] + (red_l[0][row] + red_l[1][row]) + (red_l[2][row] + red_l[3][row]);
    }
    if constexpr (VF != kF16) {  // the raw tile to the f16 buffer
      const uint8_t* raw = smem + kRawAt + (tile % 2) * kMmaTile * kVB;
      __half* vh = reinterpret_cast<__half*>(smem);
      for (int i = threadIdx.x; i < kMmaTile * (D / 8); i += 128) {
        const int j = i / (D / 8), piece = i % (D / 8);
        *reinterpret_cast<uint4*>(vh + j * kMmaRow + piece * 8) = kv_load8<VF>(raw + j * kVB, piece * 8);
      }
      __syncthreads();
    }
    const uint32_t vb = sbase + uint32_t((VF == kF16 ? tile % 2 : 0) * kMmaTile * kMmaRow * 2);
#pragma unroll
    for (int kk = 0; kk < kMmaTile / 16; kk++) {
      const uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(&ps[g][16 * kk + c2]),
                             *reinterpret_cast<const uint32_t*>(&ps[g + 8][16 * kk + c2]),
                             *reinterpret_cast<const uint32_t*>(&ps[g][16 * kk + 8 + c2]),
                             *reinterpret_cast<const uint32_t*>(&ps[g + 8][16 * kk + 8 + c2])};
#pragma unroll
      for (int jp = 0; jp < 4; jp++) {
        uint32_t b[4];
        const int row = 16 * kk + (lane % 8) + 8 * ((lane / 8) % 2), col = 64 * warp + 16 * jp + 8 * (lane / 16);
        ldsm_x4_trans(b, vb + uint32_t((row * kMmaRow + col) * 2));
        mma_f16_16816(acc[2 * jp], a, b);
        mma_f16_16816(acc[2 * jp + 1], a, b + 2);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < (hb ? 2 : 1); r++) {
    float* pp = part + (int64_t(ta + r) * M::kHeads + kvh * rep + g) * (D + 2);
    if (warp == 0 && tq == 0) pp[0] = m[r], pp[1] = l[r];
#pragma unroll
    for (int j = 0; j < 8; j++)
      *reinterpret_cast<float2*>(pp + 2 + 64 * warp + 8 * j + c2) = make_float2(acc[j][2 * r], acc[j][2 * r + 1]);
  }
}

// Block per (t, head), D threads; the output as q8_1.
__global__ void qsa_attn_combine_kernel(const float* part, int splits, const float* qg, int ldg, int8_t* qo,
                                        float2* ds) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim;
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float* pp = part + (int64_t(t) * M::kHeads + h) * splits * (D + 2);
  float mx = -INFINITY;
  for (int sp = 0; sp < splits; sp++) mx = fmaxf(mx, pp[sp * (D + 2)]);
  float l = 0.f, acc = 0.f;
  for (int sp = 0; sp < splits; sp++) {
    const float* q = pp + sp * (D + 2);
    if (q[1] == 0.f) continue;
    const float f = expf(q[0] - mx);
    l += q[1] * f;
    acc += q[2 + d] * f;
  }
  const int64_t i = (int64_t(t) * M::kHeads + h) * D + d;
  q8_1_warp(acc / l * sigmoidf(qg[int64_t(t) * ldg + h * 2 * D + D + d]), qo + i, ds + i / 32);
}

// ---------------------------------------------------------------- MoE

// Warp per token: lane l holds experts l + 32 j. Softmax, then 8 rounds of a warp argmax (ties: the lower index).
__global__ void moe_route_kernel(const float* logits, int ld, int T, int32_t* ids, float* w, const int32_t* perm) {
  constexpr int J = M::kExperts / 32;
  __shared__ int sp[M::kExperts];  // (perm, read before the wait: it does not change within a step)
  if (perm)
    for (int i = threadIdx.x; i < M::kExperts; i += blockDim.x) sp[i] = perm[i];
  pdl_trigger();
  pdl_wait();
  if (perm) __syncthreads();
  const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= T) return;
  float v[J];
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < J; j++) v[j] = logits[int64_t(t) * ld + lane + 32 * j], mx = fmaxf(mx, v[j]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < J; j++) v[j] = expf(v[j] - mx), sum += v[j];
  sum = warp_sum(sum);
#pragma unroll
  for (int j = 0; j < J; j++) v[j] /= sum;
  float top[M::kExpertsUsed];
  int topi[M::kExpertsUsed];
#pragma unroll
  for (int k = 0; k < M::kExpertsUsed; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    top[k] = bv, topi[k] = bi;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (lane + 32 * j == bi) v[j] = -INFINITY;
  }
  if (lane == 0) {
    float s = 0.f;
    for (int k = 0; k < M::kExpertsUsed; k++) s += top[k];
    for (int k = 0; k < M::kExpertsUsed; k++) {
      ids[t * M::kExpertsUsed + k] = perm ? sp[topi[k]] : topi[k];
      w[t * M::kExpertsUsed + k] = top[k] / s;
    }
  }
}

// Groups the assignments by expert in one CTA: counts (shared atomics: the order within an expert varies, which no
// output depends on), the groups' offsets, the tile table and, per assignment, its grouped row (slot) and the token of
// each grouped row (map).
constexpr int kGroupThreads = 1024;
__global__ void __launch_bounds__(kGroupThreads) moe_group_kernel(const int32_t* eids, int A, int topk, int E,
                                                                  int tile_rows, int max_tiles, int32_t* slot,
                                                                  int32_t* map, int4* tiles) {
  pdl_trigger();
  pdl_wait();
  extern __shared__ int sh[];  // [E] counts, [E] offsets, [E] tile offsets
  int *cnt = sh, *off = sh + E, *toff = sh + 2 * E;
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int a = threadIdx.x; a < A; a += blockDim.x) slot[a] = atomicAdd(&cnt[eids[a]], 1);
  __syncthreads();
  if (E <= int(blockDim.x)) {  // exclusive scans of the counts and the tile counts across the block
    __shared__ int2 wsum[kGroupThreads / 32];
    __shared__ int2 total;
    const int e = threadIdx.x, lane = e % 32, w = e / 32;
    const int c = e < E ? cnt[e] : 0, tc = (c + tile_rows - 1) / tile_rows;
    int o = c, to = tc;  // (inclusive within the warp)
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, o, d), b = __shfl_up_sync(0xffffffffu, to, d);
      if (lane >= d) o += a, to += b;
    }
    if (lane == 31) wsum[w] = make_int2(o, to);
    __syncthreads();
    if (w == 0) {
      const int nw = int(blockDim.x) / 32;
      int2 v = lane < nw ? wsum[lane] : make_int2(0, 0);
      int so = v.x, st = v.y;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, so, d), b = __shfl_up_sync(0xffffffffu, st, d);
        if (lane >= d) so += a, st += b;
      }
      if (lane < nw) wsum[lane] = make_int2(so - v.x, st - v.y);  // (exclusive: the warps before)
      if (lane == nw - 1) total = make_int2(so, st);
    }
    __syncthreads();
    if (e < E) off[e] = wsum[w].x + o - c, toff[e] = wsum[w].y + to - tc;
    for (int i = total.y + threadIdx.x; i < max_tiles; i += blockDim.x) tiles[i] = make_int4(-1, 0, 0, 0);
  } else if (threadIdx.x == 0) {  // (a serial scan)
    int o = 0, to = 0;
    for (int e = 0; e < E; e++) {
      off[e] = o, toff[e] = to;
      o += cnt[e], to += (cnt[e] + tile_rows - 1) / tile_rows;
    }
    for (int i = to; i < max_tiles; i++) tiles[i] = make_int4(-1, 0, 0, 0);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    for (int j = 0, r = 0; r < cnt[e]; j++, r += tile_rows)
      tiles[toff[e] + j] = make_int4(e, off[e] + r, off[e] + cnt[e], 0);
  for (int a = threadIdx.x; a < A; a += blockDim.x) {
    const int r = off[eids[a]] + slot[a];
    slot[a] = r;
    map[r] = a / topk;
  }
}

__global__ void gather_q8_1_kernel(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq,
                                   float2* dds) {
  pdl_trigger();
  pdl_wait();
  const int per = K / 16 + K / 32;  // int4 chunks of the codes, then float2 scales
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n) * per) return;
  const int r = int(i / per), j = int(i % per);
  const int64_t src = map[r];
  if (j < K / 16)
    reinterpret_cast<int4*>(dq + int64_t(r) * K)[j] = reinterpret_cast<const int4*>(q + src * K)[j];
  else
    dds[int64_t(r) * (K / 32) + j - K / 16] = ds[src * (K / 32) + j - K / 16];
}

// h[t][s][n] += 2 sigmoid(lo[t][kHcRank + s] / kHc) * y[t][n], y the MoE output: sum_j w[t][j] * ey[slot][n] +
// sh[t][n] * sigmoid(sg[t * sgld]) (slot null: t * 8 + j).
__global__ void hc_combine_moe_kernel(float* h, const float* ey, const int32_t* slot, const float* w, const float* sh,
                                      const float* sg, int sgld, const float* lo, int ld, int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // (t, n)
  if (i >= int64_t(T) * kD) return;
  const int64_t t = i / kD, n = i % kD;
  float y = 0.f;
#pragma unroll
  for (int j = 0; j < M::kExpertsUsed; j++)
    y += w[t * M::kExpertsUsed + j] *
         ey[int64_t(slot ? slot[t * M::kExpertsUsed + j] : int(t) * M::kExpertsUsed + j) * kD + n];
  y += sh[i] * sigmoidf(sg[t * sgld]);
#pragma unroll
  for (int k = 0; k < M::kHc; k++) h[t * kHD + k * kD + n] += 2.f * sigmoidf(lo[t * ld + M::kHcRank + k] / M::kHc) * y;
}

}  // namespace

__global__ void map_ids_kernel(int32_t* ids, int n, const int32_t* table) {
  pdl_trigger();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ids[i] = table[ids[i]];
}

__global__ void add_pos_kernel(int* pos, int T) {
  pdl_trigger();
  pdl_wait(); *pos += T; }

// Greedy decode: the top-1 of one row and its log-prob. Stage 1: block b of kTop1Blocks takes a slice: its max
// (lowest index on ties) and sum of exp(x - max); stage 2 combines.
constexpr int kTop1Blocks = 120;
__global__ void __launch_bounds__(256) top1_part_kernel(const float* x, int V, float4* part) {
  pdl_trigger();
  pdl_wait();
  const int per = (V + kTop1Blocks - 1) / kTop1Blocks, i0 = blockIdx.x * per, i1 = min(V, i0 + per);
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = i0 + threadIdx.x; i < i1; i += 256) {
    const float v = x[i];
    if (v > m) m = v, mi = i;
  }
  __shared__ float sm[8];
  __shared__ int si[8];
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && oi < mi)) m = om, mi = oi;
  }
  if (threadIdx.x % 32 == 0) sm[threadIdx.x / 32] = m, si[threadIdx.x / 32] = mi;
  __syncthreads();
  m = sm[0], mi = si[0];
  for (int w = 1; w < 8; w++)
    if (sm[w] > m || (sm[w] == m && si[w] < mi)) m = sm[w], mi = si[w];
  float e = 0.f;
  for (int i = i0 + threadIdx.x; i < i1; i += 256) e += expf(x[i] - m);
  e = block_sum(e);
  if (threadIdx.x == 0) part[blockIdx.x] = make_float4(m, __int_as_float(mi), e, 0.f);
}

__global__ void top1_final_kernel(const float4* part, int32_t* id, float* logp) {
  pdl_trigger();
  pdl_wait();
  __shared__ float4 p[kTop1Blocks];
  for (int i = threadIdx.x; i < kTop1Blocks; i += blockDim.x) p[i] = part[i];
  __syncthreads();
  if (threadIdx.x) return;
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = 0; i < kTop1Blocks; i++) {
    const int pi = __float_as_int(p[i].y);
    if (p[i].x > m || (p[i].x == m && pi < mi)) m = p[i].x, mi = pi;
  }
  float s = 0.f;
  for (int i = 0; i < kTop1Blocks; i++)
    if (p[i].z > 0.f) s += p[i].z * expf(p[i].x - m);
  *id = mi;
  *logp = -logf(s);
}

// ---------------------------------------------------------------- launchers

void rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, int wrows, float eps, float* out,
              cudaStream_t s) {
  if (rows == 0) return;
  launch_pdl(rms_rows_kernel, dim3(rows), dim3(256), 0, s, x, ld, D, w, wrows, eps, out);
  Q27_CUDA(cudaGetLastError());
}

void df_rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, float eps, float* out, cudaStream_t s) {
  if (rows == 0) return;
  const int wrows = 1;
  // (in place, x == out, is fine: a row's block reads all of it before writing)
  if (D % 1024 == 0 && D <= 8192 && ld % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(out) % 16 == 0) {
    switch (D / 1024) {
#define Q4_RMS(N) \
  case N: launch_pdl(rms_rows_vec_kernel<N>, dim3(rows), dim3(256), 0, s, x, ld, w, wrows, eps, out); break;
      Q4_RMS(1) Q4_RMS(2) Q4_RMS(3) Q4_RMS(4) Q4_RMS(5) Q4_RMS(6) Q4_RMS(7) Q4_RMS(8)
#undef Q4_RMS
    }
    Q27_CUDA(cudaGetLastError());
    return;
  }
  launch_pdl(rms_rows_kernel, dim3(rows), dim3(256), 0, s, x, ld, D, w, wrows, eps, out);
  Q27_CUDA(cudaGetLastError());
}

void iq4nl_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int n, int K, float* out, cudaStream_t s) {
  Q27_CHECK(K % 32 == 0 && row_bytes == K / 32 * 18 && row_bytes % 8 == 0 && row_bytes <= kIq4StageBytes &&
                reinterpret_cast<uintptr_t>(src) % 8 == 0,
            "iq4nl_rows: K a multiple of 128, rows of K / 32 blocks, an 8-byte aligned table");
  if (n == 0) return;
  const int rpc = int(kIq4StageBytes / row_bytes);
  launch_pdl(iq4nl_rows_kernel, dim3((n + rpc - 1) / rpc), dim3(256), 0, s, src, row_bytes, ids, n, K, rpc, out);
  Q27_CUDA(cudaGetLastError());
}

void mm_rows(const bf16* mm, const int32_t* ids, int n, int V, int K, float* out, cudaStream_t s) {
  launch_pdl(mm_rows_kernel, dim3(n), dim3(256), 0, s, mm, ids, V, K, out);
  Q27_CUDA(cudaGetLastError());
}

void linear_bf16w(const float* x, int64_t ldx, const bf16* w, int T, int N, int K, float* y, float* ws,
                  size_t ws_bytes, cudaStream_t s, bool gemv) {
  linear_launch<bf16>(x, ldx, w, T, N, K, y, ws, ws_bytes, s, gemv);
}

__global__ void to_bf16_kernel(const float* x, int64_t ldx, int K, int64_t n, bf16* out) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  const float4 v = *reinterpret_cast<const float4*>(x + i / K * ldx + i % K);
  *reinterpret_cast<__nv_bfloat162*>(out + i) = __floats2bfloat162_rn(v.x, v.y);
  *reinterpret_cast<__nv_bfloat162*>(out + i + 2) = __floats2bfloat162_rn(v.z, v.w);
}

void to_bf16(const float* x, int64_t ldx, int T, int K, bf16* out, cudaStream_t s) {
  Q27_CHECK(K % 4 == 0 && ldx % 4 == 0, "to_bf16: K and ldx multiples of 4");
  const int64_t n = int64_t(T) * K;
  if (n == 0) return;
  launch_pdl(to_bf16_kernel, dim3(unsigned((n / 4 + 255) / 256)), dim3(256), 0, s, x, ldx, K, n, out);
  Q27_CUDA(cudaGetLastError());
}


void rms_quant(const float* x, int64_t ld, int rows, const float* w, int wrows, float eps, float* rinv, int8_t* q,
               float2* ds, cudaStream_t s) {
  if (rows == 0) return;
  Q27_CHECK(ld % 4 == 0, "rms_quant: unaligned rows");
  launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, s, x, ld, w, wrows, eps, rinv, q, ds);
  Q27_CUDA(cudaGetLastError());
}

constexpr int kCombineSpread = 256;  // tokens up to which combine_rms_quant spreads a token's rows over CTAs
void combine_rms_quant(float* h, const float* y, const float* lo, int ld, int T, const float* w, float eps, float* rinv,
                       int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(combine_rms_quant_kernel<false>, dim3(T, T <= kCombineSpread ? M::kHc : 1), dim3(256), 0, s, h, y, MoeY{},
             lo, ld, w, eps, rinv, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void combine_moe_rms_quant(float* h, const float* ey, const int32_t* slot, const float* ew, const float* sh,
                           const float* sg, int sgld, const float* lo, int ld, int T, const float* w, float eps,
                           float* rinv, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(combine_rms_quant_kernel<true>, dim3(T, T <= kCombineSpread ? M::kHc : 1), dim3(256), 0, s, h, nullptr,
             MoeY{ey, slot, ew, sh, sg, sgld}, lo, ld, w, eps, rinv, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void act_quant(const float* lo, int ld, int T, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(act_quant_kernel, dim3(T * M::kHcRank / 256), dim3(256), 0, s, lo, ld, T, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void mix_quant(const float* h, const float* rinv, const float* w, const float* gate, int T, float* mixed, int8_t* q,
               float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(mix_quant_kernel, dim3(T * kD / 256), dim3(256), 0, s, h, rinv, w, gate, T, mixed, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void hc_up_mix(const int8_t* a, const float2* ads, const uint8_t* wt, const float* h, const float* rinv,
               const float* w, int T, float* mixed, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(hc_up_mix_kernel, dim3(kD / 32, (T + kUpMixToks - 1) / kUpMixToks), dim3(256), 0, s, a, ads, wt, h, rinv,
             w, T, mixed, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void hc_repeat(const float* x, int T, float* h, cudaStream_t s) {
  launch_pdl(hc_repeat_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, x, T, h);
  Q27_CUDA(cudaGetLastError());
}

void hc_act(const float* lo, int ld, int T, float* a, cudaStream_t s) {
  launch_pdl(hc_act_kernel, dim3(blocks(int64_t(T) * M::kHcRank, 256)), dim3(256), 0, s, lo, ld, T, a);
  Q27_CUDA(cudaGetLastError());
}

void hc_mix(const float* xn, const float* gate, int T, float* mixed, cudaStream_t s) {
  launch_pdl(hc_mix_kernel, dim3(blocks(int64_t(T) * kD, 256)), dim3(256), 0, s, xn, gate, T, mixed);
  Q27_CUDA(cudaGetLastError());
}

void hc_add(float* h, const float* y, int T, cudaStream_t s) {
  launch_pdl(hc_add_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, h, y, T);
  Q27_CUDA(cudaGetLastError());
}

void hc_combine(float* h, const float* y, const float* lo, int ld, int T, cudaStream_t s) {
  launch_pdl(hc_combine_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, h, y, lo, ld, T);
  Q27_CUDA(cudaGetLastError());
}

void ple_rows(const int32_t* ids, int T, const int32_t* prev, int32_t* prev_out, const PleIds& p, int32_t* rows,
              cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(ple_rows_kernel, dim3(blocks(T, 128)), dim3(128), 0, s, ids, T, prev, p, rows);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_prev_kernel, dim3(1), dim3(1), 0, s, ids, T, prev, prev_out);
  Q27_CUDA(cudaGetLastError());
}

void ple_score(const float* key, const float* query, int T, float* score, cudaStream_t s) {
  launch_pdl(ple_score_kernel, dim3(T * M::kHc), dim3(256), 0, s, key, query, T, score);
  Q27_CUDA(cudaGetLastError());
}

void ple_gate(const float* value, const float* score, int T, float* gated, cudaStream_t s) {
  launch_pdl(ple_gate_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, value, score, T, gated);
  Q27_CUDA(cudaGetLastError());
}

void ple_out(float* h, const float* gated, const float* normed, const float* hist, float* hist_out, const float* w,
             int T, cudaStream_t s) {
  launch_pdl(ple_out_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, h, gated, normed, hist, w, T);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_hist_kernel, dim3(blocks(kHD, 256)), dim3(256), 0, s, normed, hist, hist_out, T);
  Q27_CUDA(cudaGetLastError());
}

void ple_commit(const int32_t* ids, int n, const int32_t* prev, int32_t* prev_out, const float* normed,
                const float* hist, float* hist_out, cudaStream_t s) {
  launch_pdl(ple_prev_kernel, dim3(1), dim3(1), 0, s, ids, n, prev, prev_out);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_hist_kernel, dim3(blocks(kHD, 256)), dim3(256), 0, s, normed, hist, hist_out, n);
  Q27_CUDA(cudaGetLastError());
}

void ple_exchange(const int32_t* rows, int n, int32_t* host_rows, unsigned* req, const unsigned* done,
                  unsigned* seq, cudaStream_t s) {
  ple_exchange_kernel<<<1, 1024, 0, s>>>(rows, n, host_rows, req, done, seq);
  Q27_CUDA(cudaGetLastError());
}

void gdn_conv_commit(const float* raw, int rs, int n, const float* in, float* out, int layers, cudaStream_t s) {
  launch_pdl(gdn_conv_commit_kernel, dim3(blocks(M::kConvDim, 256), layers), dim3(256), 0, s, raw, rs, n, in, out);
  Q27_CUDA(cudaGetLastError());
}

void gdn_conv_split(const float* qkv, int ld, float* state, const float* w, const float* ba, int ldb, const float* a,
                    const float* dt, int T, float* q, float* k, float* v, float* g, float* beta, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(gdn_conv_split_kernel, dim3((T + kConvTile - 1) / kConvTile, M::kKHeads + M::kVHeads / 2), dim3(256), 0,
             s, qkv, ld, state, w, ba, ldb, a, dt, T, q, k, v, g, beta);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(gdn_state_kernel, dim3(blocks(M::kConvDim, 256)), dim3(256), 0, s, qkv, ld, state, T);
  Q27_CUDA(cudaGetLastError());
}

void gdn_prep(const float* qkv, int ld, const float* state, float* state_out, float* raw, const float* w,
              const float* ba, int ldb, const float* a, const float* dt, int T, float* q, float* k, float* v, float* g,
              float* beta, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(gdn_prep_kernel, dim3(M::kKHeads + M::kVHeads), dim3(256), 0, s, qkv, ld, state, state_out, raw, w, ba,
             ldb, a, dt, T, q, k, v, g, beta);
  Q27_CUDA(cudaGetLastError());
}

void gdn_prep_lanes(const float* qkv, int ld, const GdnLanes& L, float* raw, const float* w, const float* ba, int ldb,
                    const float* a, const float* dt, float* q, float* k, float* v, float* g, float* beta,
                    cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(gdn_prep_lanes_kernel, dim3(M::kKHeads + M::kVHeads, L.n), dim3(256), 0, s, qkv, ld, L, raw, w, ba, ldb,
             a, dt, q, k, v, g, beta);
  Q27_CUDA(cudaGetLastError());
}

void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, int T, float eps, int8_t* q, float2* ds,
                  cudaStream_t s) {
  launch_pdl(gdn_out_norm_kernel, dim3(T, M::kVHeads), dim3(M::kVDim), 0, s, o, z, ldz, w, eps, q, ds);
  Q27_CUDA(cudaGetLastError());
}

Rows Rows::one(int T, const int* pos, const int* pt, Mrope mr) {
  Rows r;
  r.n = 1, r.k[0] = T, r.pos[0] = pos, r.pt[0] = pt, r.mr[0] = mr;
  return r;
}

void norm_rope(const float* x, int64_t ldx, int hstride, int H, int D, const float* w, const Rows& R, float eps,
               float* out, cudaStream_t s) {
  Q27_CHECK(D % 32 == 0 && D <= 256 && D >= M::kRotaryDim, "norm_rope: D");
  if (R.rows() == 0) return;
  launch_pdl(norm_rope_kernel, dim3(R.rows(), H), dim3(D), 0, s, x, ldx, hstride, H, D, w, R, eps, out);
  Q27_CUDA(cudaGetLastError());
}

template <int KF, int VF>
void pair_smem_once() {
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(qsa_attn_pair_kernel<KF, VF>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmem));
    return true;
  }();
  (void)set;
}

// The kernel template of a KvType: f(KF, VF) with the K / V formats as integral constants.
template <class F>
void kv_dispatch(KvType t, F&& f) {
  switch (t) {
    case KvType::BF16: f(std::integral_constant<int, kF16>{}, std::integral_constant<int, kF16>{}); break;
    case KvType::FP8: f(std::integral_constant<int, kF8>{}, std::integral_constant<int, kF8>{}); break;
    case KvType::NVFP4: f(std::integral_constant<int, kF4>{}, std::integral_constant<int, kF4>{}); break;
    case KvType::FP8_NVFP4: f(std::integral_constant<int, kF8>{}, std::integral_constant<int, kF4>{}); break;
  }
}

void kv_store(const float* k, const float* v, int ldv, const Rows& R, uint8_t* kc, uint8_t* vc, KvType kv,
              cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  kv_dispatch(kv, [&](auto KF, auto VF) {
    launch_pdl(kv_store_kernel<KF, VF>, dim3(T, M::kKvHeads), dim3(M::kHeadDim), 0, s, k, v, ldv, R, kc, vc);
  });
  Q27_CUDA(cudaGetLastError());
}

// The kernel template of an IdxType: f(RF, PF) with the raw / pooled formats as integral constants.
template <class F>
void idx_dispatch(IdxType t, F&& f) {
  constexpr int F32 = int(IdxType::F32), B16 = int(IdxType::BF16), E4 = int(IdxType::FP8);
  switch (t) {
    case IdxType::F32: f(std::integral_constant<int, F32>{}, std::integral_constant<int, F32>{}); break;
    case IdxType::BF16: f(std::integral_constant<int, B16>{}, std::integral_constant<int, B16>{}); break;
    case IdxType::FP8: f(std::integral_constant<int, E4>{}, std::integral_constant<int, B16>{}); break;
  }
}

void idx_store(const float* k, const Rows& R, void* raw, const float* w, float eps, void* pooled, IdxType it,
               cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  idx_dispatch(it, [&](auto RF, auto PF) {
    launch_pdl(idx_raw_kernel<RF>, dim3(blocks(int64_t(T) * M::kIdxDim, 256)), dim3(256), 0, s, k, T, R, raw);
    Q27_CUDA(cudaGetLastError());
    launch_pdl(idx_pool_kernel<RF, PF>, dim3(R.kmax() / M::kGroup + 1, R.n), dim3(M::kIdxDim), 0, s,
               static_cast<const void*>(raw), R, w, eps, pooled);
    Q27_CUDA(cudaGetLastError());
  });
}

namespace {
constexpr size_t kSelWsBytes = size_t(64) << 20;
}

size_t qsa_select_ws_bytes(int T, int L) {
  const size_t row = (size_t(L / M::kGroup) + 1) * 4;
  return std::max(row, std::min(size_t(T) * row, kSelWsBytes));
}

template <int PF>
void qsa_select_t(const float* q, const void* pooled, const Rows& R, int L, int32_t* sel, int32_t* nsel, float* ws,
                  cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  const int64_t stride = L / M::kGroup + 1;  // floats per row (the groups of the longest row, and one)
  const int rows = int(std::max<int64_t>(1, std::min<int64_t>(T, int64_t(kSelWsBytes) / (stride * 4))));
  if (R.kmax() <= kAttnSplitMax && T <= rows) {  // few tokens: the scores by many CTAs, then the selections
    launch_pdl(qsa_score_kernel<PF>, dim3(unsigned((L / M::kGroup + 63) / 64), unsigned(T)), dim3(256), 0, s, q,
               pooled, R, ws, stride);
    launch_pdl(qsa_select_kernel<PF>, dim3(T), dim3(kSelThreads), 0, s, q, pooled, 0, R, sel, nsel, ws, stride, true);
    return;
  }
  Q27_CHECK(R.n == 1, "qsa_select: many tokens of one sequence only");
  const int* pos = R.pos[0];
  const int* pt = R.pt[0];
  for (int t0 = 0; t0 < T; t0 += rows) {  // many tokens: the scores as a GEMM (qsa_score_many_kernel), then selections
    const int n = std::min(rows, T - t0);
    launch_pdl(qsa_score_many_kernel<PF>, dim3(unsigned((L / M::kGroup + kLinBN - 1) / kLinBN),
                                           unsigned((n * M::kIdxHeads + kLinBM - 1) / kLinBM)),
               dim3(256), 0, s, q, pooled, t0, n, pos, ws, stride, pt);
    Q27_CUDA(cudaGetLastError());
    launch_pdl(qsa_select_kernel<PF>, dim3(n), dim3(kSelThreads), 0, s, q, pooled, t0, R, sel, nsel, ws, stride, true);
    Q27_CUDA(cudaGetLastError());
  }
}

void qsa_select(const float* q, const void* pooled, IdxType it, const Rows& R, int L, int32_t* sel, int32_t* nsel,
                float* ws, cudaStream_t s) {
  idx_dispatch(it, [&](auto, auto PF) { qsa_select_t<PF>(q, pooled, R, L, sel, nsel, ws, s); });
}

void qsa_attention(const float* q, const float* qg, int ldg, const uint8_t* kc, const uint8_t* vc, KvType kv,
                   const int32_t* sel, const int32_t* nsel, const Rows& R, int8_t* qo, float2* ds, float* ws,
                   cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  const int splits = R.kmax() <= kAttnSplitMax ? kAttnSplits : 1;  // (as each lane alone)
  if (splits > 1) {
    kv_dispatch(kv, [&](auto KF, auto VF) {
      auto kernel = sel ? qsa_attn_split_kernel<KF, VF, false> : qsa_attn_split_kernel<KF, VF, true>;
      launch_pdl(kernel, dim3(T, M::kKvHeads, splits), dim3(256), 0, s, q, kc, vc, sel, nsel, R, splits, ws);
    });
  } else {
    Q27_CHECK(R.n == 1 && sel, "qsa_attention: many tokens require an index selection for a single sequence");
    const int* pos = R.pos[0];
    const int* pt = R.pt[0];
    kv_dispatch(kv, [&](auto KF, auto VF) {
      pair_smem_once<KF, VF>();
      launch_pdl(qsa_attn_pair_kernel<KF, VF>, dim3((T + 1) / 2, M::kKvHeads), dim3(128), kMmaSmem, s, q, kc, vc, sel,
                 nsel, T, pos, ws, pt);
    });
  }
  Q27_CUDA(cudaGetLastError());
  launch_pdl(qsa_attn_combine_kernel, dim3(T, M::kHeads), dim3(M::kHeadDim), 0, s, ws, splits, qg, ldg, qo, ds);
  Q27_CUDA(cudaGetLastError());
}
namespace {
__global__ void qsa_page_hits_kernel(const int32_t* sel, const int32_t* nsel, int* counts) {
  const int t = blockIdx.x;
  for (int i = threadIdx.x; i < nsel[t]; i += blockDim.x)
    atomicAdd(&counts[sel[int64_t(t) * M::kSelGroups + i] / (kPageTokens / M::kGroup)], 1);
}
}  // namespace

void qsa_page_hits(const int32_t* sel, const int32_t* nsel, int T, int* counts, cudaStream_t s) {
  if (T > 0) qsa_page_hits_kernel<<<T, 256, 0, s>>>(sel, nsel, counts);
}

size_t qsa_attention_ws_bytes(int T, int lane_rows) {
  return size_t(std::max({kAttnSplitMax * kAttnSplits, T, lane_rows * kAttnSplits})) * M::kHeads * (M::kHeadDim + 2) *
         4;
}

namespace {
// One CTA of 256 threads: counts[e] += the assignments to expert e; uni[0] += the distinct experts, uni[1] += 1.
__global__ void moe_count_kernel(const int32_t* eids, int A, uint32_t* counts, unsigned long long* uni) {
  __shared__ int seen[M::kExperts];
  pdl_trigger();
  pdl_wait();
  for (int e = threadIdx.x; e < M::kExperts; e += blockDim.x) seen[e] = 0;
  __syncthreads();
  for (int a = threadIdx.x; a < A; a += blockDim.x) {
    const int e = eids[a];
    atomicAdd(&counts[e], 1u);
    seen[e] = 1;
  }
  __syncthreads();
  if (uni && threadIdx.x < 32) {
    int n = 0;
    for (int e = threadIdx.x; e < M::kExperts; e += 32) n += seen[e];
    n = __reduce_add_sync(0xffffffffu, n);
    if (threadIdx.x == 0 && uni) atomicAdd(&uni[0], (unsigned long long)n), atomicAdd(&uni[1], 1ull);
  }
}
}  // namespace

void moe_count(const int32_t* eids, int A, uint32_t* counts, unsigned long long* uni, cudaStream_t s) {
  if (A == 0) return;
  launch_pdl(moe_count_kernel, dim3(1), dim3(256), 0, s, eids, A, counts, uni);
  Q27_CUDA(cudaGetLastError());
}

void moe_route(const float* logits, int ld, int T, int32_t* ids, float* w, cudaStream_t s, const int32_t* perm) {
  if (T == 0) return;
  launch_pdl(moe_route_kernel, dim3(blocks(T, 4)), dim3(128), 0, s, logits, ld, T, ids, w, perm);
  Q27_CUDA(cudaGetLastError());
}

void moe_group(const int32_t* eids, int A, int topk, int E, int tile_rows, int max_tiles, int32_t* slot, int32_t* map,
               int4* tiles, cudaStream_t s) {
  launch_pdl(moe_group_kernel, dim3(1), dim3(kGroupThreads), size_t(3 * E) * 4, s, eids, A, topk, E, tile_rows,
             max_tiles, slot, map, tiles);
  Q27_CUDA(cudaGetLastError());
}

void gather_q8_1(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
                 cudaStream_t s) {
  if (n == 0) return;
  launch_pdl(gather_q8_1_kernel, dim3(blocks(int64_t(n) * (K / 16 + K / 32), 256)), dim3(256), 0, s, q, ds, map, n, K, dq, dds);
  Q27_CUDA(cudaGetLastError());
}

void hc_combine_moe(float* h, const float* ey, const int32_t* slot, const float* w, const float* sh, const float* sg,
                    int sgld, const float* lo, int ld, int T, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(hc_combine_moe_kernel, dim3(blocks(int64_t(T) * kD, 256)), dim3(256), 0, s, h, ey, slot, w, sh, sg, sgld, lo, ld, T);
  Q27_CUDA(cudaGetLastError());
}

void map_ids(int32_t* ids, int n, const int32_t* table, cudaStream_t s) {
  launch_pdl(map_ids_kernel, dim3(blocks(n, 128)), dim3(128), 0, s, ids, n, table);
  Q27_CUDA(cudaGetLastError());
}

void add_pos(int* pos, int T, cudaStream_t s) {
  launch_pdl(add_pos_kernel, dim3(1), dim3(1), 0, s, pos, T);
  Q27_CUDA(cudaGetLastError());
}

void top1_logsoftmax(const float* logits, int V, int32_t* id, float* logp, float* ws, cudaStream_t s) {
  float4* part = reinterpret_cast<float4*>(ws);
  launch_pdl(top1_part_kernel, dim3(kTop1Blocks), dim3(256), 0, s, logits, V, part);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(top1_final_kernel, dim3(1), dim3(128), 0, s, part, id, logp);
  Q27_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- DFlash 2 drafter

namespace {

using DF = Qwen4DFlash2;

__global__ void df_conv_kernel(const float* h, const float* coef, int side, const float* base, int T, float* out,
                               bool acc, int blk) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * DF::kHidden) return;
  const int n = int(i / DF::kHidden), d = int(i % DF::kHidden), g = d / DF::kConvGroup;
  const float* cf = coef + int64_t(n) * DF::kCoef + side * 2 * DF::kGroups;
  const float c0 = base[(side * 2 + 0) * DF::kHidden + d] + cf[g];
  const float c1 = base[(side * 2 + 1) * DF::kHidden + d] + cf[DF::kGroups + g];
  float v = c0 * h[i];
  if (n % blk > 0) v += c1 * h[i - DF::kHidden];
  out[i] = acc ? out[i] + v : v;
}

// RMSNorm over 128 then RoPE (NeoX halves of the whole head) of one head row; thread d.
__device__ __forceinline__ float df_norm_rope(float x, const float* w, int pos, float* xs) {
  const int d = threadIdx.x;
  const float ss = block_sum(x * x);
  x = x * rsqrtf(ss / DF::kHeadDim + DF::kEps) * w[d];
  xs[d] = x;
  __syncthreads();
  constexpr int half = DF::kHeadDim / 2;
  const float inv_freq = 1.f / powf(DF::kRopeTheta, float(2 * (d % half)) / float(DF::kHeadDim));
  const float f = float(pos) * inv_freq;
  const float rot = d < half ? -xs[d + half] : xs[d - half];
  return x * cosf(f) + rot * sinf(f);
}

// Block (row t, head slot): slots < nq the query heads, then the key heads (with their values).
__global__ void __launch_bounds__(DF::kHeadDim) df_qk_kernel(const float* x, int64_t ld, int nq, int koff, int voff,
                                                             const float* q_norm, const float* k_norm,
                                                             const int* pos_d, int pos_add, float* q, float* ring_k,
                                                             float* ring_v) {
  pdl_trigger();
  __shared__ float xs[DF::kHeadDim];
  const int t = blockIdx.x, slot = blockIdx.y, d = threadIdx.x;
  pdl_wait();
  const int pos = *pos_d + pos_add + t;
  const float* row = x + t * ld;
  if (slot < nq) {
    q[(int64_t(t) * nq + slot) * DF::kHeadDim + d] = df_norm_rope(row[slot * DF::kHeadDim + d], q_norm, pos, xs);
  } else {
    const int h = slot - nq;
    const float k = df_norm_rope(row[koff + h * DF::kHeadDim + d], k_norm, pos, xs);
    const int64_t c = (int64_t(pos % DF::kRing) * DF::kKvHeads + h) * DF::kHeadDim + d;
    ring_k[c] = k;
    ring_v[c] = row[voff + h * DF::kHeadDim + d];
  }
}

__global__ void __launch_bounds__(DF::kHeadDim) df_qk_lanes_kernel(const float* x, int64_t ld, int nq, int koff,
                                                                   int voff, const float* q_norm, const float* k_norm,
                                                                   DfLanes L, int B, float* q) {
  pdl_trigger();
  __shared__ float xs[DF::kHeadDim];
  const int t = blockIdx.x, slot = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
  pdl_wait();
  const int pos = *L.pos[z] + t;
  const int64_t r = int64_t(z) * B + t;
  const float* row = x + r * ld;
  if (slot < nq) {
    q[(r * nq + slot) * DF::kHeadDim + d] = df_norm_rope(row[slot * DF::kHeadDim + d], q_norm, pos, xs);
  } else {
    const int h = slot - nq;
    const float k = df_norm_rope(row[koff + h * DF::kHeadDim + d], k_norm, pos, xs);
    const int64_t c = (int64_t(pos % DF::kRing) * DF::kKvHeads + h) * DF::kHeadDim + d;
    L.rk[z][c] = k;
    L.rv[z][c] = row[voff + h * DF::kHeadDim + d];
  }
}

// Block (query head h, key split sp), warp = block row t (its query at q = *pos_d + t), a lane 4 of the 128 dims: the
// keys at positions max(0, q - 2047) .. q of the split's share (online softmax), partials (m, l, acc) to part.
constexpr int kDfSplits = 64;
constexpr int kDfPart = DF::kHeadDim + 4;
__global__ void __launch_bounds__(DF::kBlock * 32) df_attn_kernel(const float* q, const float* ring_k,
                                                                  const float* ring_v, const int* pos_d, int T,
                                                                  float* part) {
  pdl_trigger();
  pdl_wait();
  const int h = blockIdx.x, sp = blockIdx.y, t = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= T) return;
  const int g = h / (DF::kHeads / DF::kKvHeads);
  const int p0 = *pos_d, qp = p0 + t, lo = max(0, qp - (DF::kWindow - 1));
  // the split's keys: an equal share of the widest row's range [max(0, p0 + T - 1 - 2047), p0 + T - 1]
  const int all_lo = max(0, p0 + T - 1 - (DF::kWindow - 1)), n = p0 + T - all_lo, per = (n + kDfSplits - 1) / kDfSplits;
  const int k0 = max(lo, all_lo + sp * per), k1 = min(qp, all_lo + (sp + 1) * per - 1);
  const float scale = rsqrtf(float(DF::kHeadDim));
  const float4 qv = *reinterpret_cast<const float4*>(q + (int64_t(t) * DF::kHeads + h) * DF::kHeadDim + lane * 4);
  float m = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  auto cell = [&](int p) { return (int64_t(p % DF::kRing) * DF::kKvHeads + g) * DF::kHeadDim + lane * 4; };
  int p = k0;
  for (; p + 1 <= k1; p += 2) {  // two keys at a time (independent loads and reductions)
    const int64_t c0 = cell(p), c1 = cell(p + 1);
    const float4 ka = *reinterpret_cast<const float4*>(ring_k + c0), kb = *reinterpret_cast<const float4*>(ring_k + c1);
    const float4 va = *reinterpret_cast<const float4*>(ring_v + c0), vb = *reinterpret_cast<const float4*>(ring_v + c1);
    float sa = qv.x * ka.x + qv.y * ka.y + qv.z * ka.z + qv.w * ka.w;
    float sb = qv.x * kb.x + qv.y * kb.y + qv.z * kb.z + qv.w * kb.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sa += __shfl_xor_sync(0xffffffffu, sa, o), sb += __shfl_xor_sync(0xffffffffu, sb, o);
    sa *= scale, sb *= scale;
    const float mn = fmaxf(m, fmaxf(sa, sb)), r = expf(m - mn), ea = expf(sa - mn), eb = expf(sb - mn);
    l = l * r + ea + eb;
    a0 = a0 * r + ea * va.x + eb * vb.x, a1 = a1 * r + ea * va.y + eb * vb.y;
    a2 = a2 * r + ea * va.z + eb * vb.z, a3 = a3 * r + ea * va.w + eb * vb.w;
    m = mn;
  }
  if (p <= k1) {
    const int64_t c = cell(p);
    const float4 k = *reinterpret_cast<const float4*>(ring_k + c);
    const float4 v = *reinterpret_cast<const float4*>(ring_v + c);
    const float sc = warp_sum(qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w) * scale;
    const float mn = fmaxf(m, sc), r = expf(m - mn), e = expf(sc - mn);
    l = l * r + e;
    a0 = a0 * r + e * v.x, a1 = a1 * r + e * v.y, a2 = a2 * r + e * v.z, a3 = a3 * r + e * v.w;
    m = mn;
  }
  float* o = part + ((int64_t(sp) * T + t) * DF::kHeads + h) * kDfPart;
  *reinterpret_cast<float4*>(o + lane * 4) = make_float4(a0, a1, a2, a3);
  if (lane == 0) o[DF::kHeadDim] = m, o[DF::kHeadDim + 1] = l;
}

// Block (row t, head h), thread d: the splits' partials combined (their (m, l) through shared memory first).
__global__ void __launch_bounds__(DF::kHeadDim) df_attn_combine_kernel(const float* part, int T, float* out) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  __shared__ float sm[kDfSplits], sl[kDfSplits];
  auto at = [&](int sp) { return part + ((int64_t(sp) * T + t) * DF::kHeads + h) * kDfPart; };
  if (d < kDfSplits) sm[d] = at(d)[DF::kHeadDim], sl[d] = at(d)[DF::kHeadDim + 1];
  __syncthreads();
  float M = -INFINITY;
  for (int sp = 0; sp < kDfSplits; sp++) M = fmaxf(M, sm[sp]);
  float L = 0.f, A = 0.f;
#pragma unroll 8
  for (int sp = 0; sp < kDfSplits; sp++) {
    const float m = sm[sp];
    if (m == -INFINITY) continue;
    const float r = expf(m - M);
    L += sl[sp] * r, A += at(sp)[d] * r;
  }
  out[(int64_t(t) * DF::kHeads + h) * DF::kHeadDim + d] = A / L;
}

__global__ void __launch_bounds__(DF::kBlock * 32) df_attn_lanes_kernel(const float* q, DfLanes L, int B, float* part,
                                                                        int64_t part_stride) {
  pdl_trigger();
  pdl_wait();
  const int h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, t = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= B) return;
  const int g = h / (DF::kHeads / DF::kKvHeads);
  const int p0 = *L.pos[z], qp = p0 + t, lo = max(0, qp - (DF::kWindow - 1));
  // (the splits of a whole block's keys, as df_attn_kernel's: a trimmed block's rows the same as the whole block's)
  constexpr int BK = DF::kBlock;
  const int all_lo = max(0, p0 + BK - 1 - (DF::kWindow - 1)), n = p0 + BK - all_lo, per = (n + kDfSplits - 1) / kDfSplits;
  const int k0 = max(lo, all_lo + sp * per), k1 = min(qp, all_lo + (sp + 1) * per - 1);
  const float scale = rsqrtf(float(DF::kHeadDim));
  const int64_t r = int64_t(z) * B + t;
  const float4 qv = *reinterpret_cast<const float4*>(q + (r * DF::kHeads + h) * DF::kHeadDim + lane * 4);
  const float *ring_k = L.rk[z], *ring_v = L.rv[z];
  float m = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  auto cell = [&](int p) { return (int64_t(p % DF::kRing) * DF::kKvHeads + g) * DF::kHeadDim + lane * 4; };
  int p = k0;
  for (; p + 1 <= k1; p += 2) {
    const int64_t c0 = cell(p), c1 = cell(p + 1);
    const float4 ka = *reinterpret_cast<const float4*>(ring_k + c0), kb = *reinterpret_cast<const float4*>(ring_k + c1);
    const float4 va = *reinterpret_cast<const float4*>(ring_v + c0), vb = *reinterpret_cast<const float4*>(ring_v + c1);
    float sa = qv.x * ka.x + qv.y * ka.y + qv.z * ka.z + qv.w * ka.w;
    float sb = qv.x * kb.x + qv.y * kb.y + qv.z * kb.z + qv.w * kb.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sa += __shfl_xor_sync(0xffffffffu, sa, o), sb += __shfl_xor_sync(0xffffffffu, sb, o);
    sa *= scale, sb *= scale;
    const float mn = fmaxf(m, fmaxf(sa, sb)), r = expf(m - mn), ea = expf(sa - mn), eb = expf(sb - mn);
    l = l * r + ea + eb;
    a0 = a0 * r + ea * va.x + eb * vb.x, a1 = a1 * r + ea * va.y + eb * vb.y;
    a2 = a2 * r + ea * va.z + eb * vb.z, a3 = a3 * r + ea * va.w + eb * vb.w;
    m = mn;
  }
  if (p <= k1) {
    const int64_t c = cell(p);
    const float4 k = *reinterpret_cast<const float4*>(ring_k + c);
    const float4 v = *reinterpret_cast<const float4*>(ring_v + c);
    const float sc = warp_sum(qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w) * scale;
    const float mn = fmaxf(m, sc), r = expf(m - mn), e = expf(sc - mn);
    l = l * r + e;
    a0 = a0 * r + e * v.x, a1 = a1 * r + e * v.y, a2 = a2 * r + e * v.z, a3 = a3 * r + e * v.w;
    m = mn;
  }
  float* o = part + z * part_stride + ((int64_t(sp) * B + t) * DF::kHeads + h) * kDfPart;
  *reinterpret_cast<float4*>(o + lane * 4) = make_float4(a0, a1, a2, a3);
  if (lane == 0) o[DF::kHeadDim] = m, o[DF::kHeadDim + 1] = l;
}

__global__ void __launch_bounds__(DF::kHeadDim) df_attn_combine_lanes_kernel(const float* part, int B,
                                                                             int64_t part_stride, float* out) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
  __shared__ float sm[kDfSplits], sl[kDfSplits];
  const float* pz = part + z * part_stride;
  auto at = [&](int sp) { return pz + ((int64_t(sp) * B + t) * DF::kHeads + h) * kDfPart; };
  if (d < kDfSplits) sm[d] = at(d)[DF::kHeadDim], sl[d] = at(d)[DF::kHeadDim + 1];
  __syncthreads();
  float M = -INFINITY;
  for (int sp = 0; sp < kDfSplits; sp++) M = fmaxf(M, sm[sp]);
  float L = 0.f, A = 0.f;
#pragma unroll 8
  for (int sp = 0; sp < kDfSplits; sp++) {
    const float m = sm[sp];
    if (m == -INFINITY) continue;
    const float r = expf(m - M);
    L += sl[sp] * r, A += at(sp)[d] * r;
  }
  const int64_t r = int64_t(z) * B + t;
  out[(r * DF::kHeads + h) * DF::kHeadDim + d] = A / L;
}

// Top-16 of rows of logits [rows][V]: stage 1, block (chunk c, row r) over 2048 values (warp top-16s, merged) -> 16
// (value, id); stage 2, block r over the chunks' 16s (at most 128 chunks: 8 a thread). Order: value descending, then
// the lower id. 16 rounds of a block argmax.
constexpr int kDfTopChunk = 2048, kDfTopChunksMax = 128;
__device__ __forceinline__ bool df_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__device__ void df_block_top16(float (&v)[8], int (&id)[8], int nv, float* out_v, int32_t* out_i) {
  __shared__ float sv[8];
  __shared__ int si[8], sw[8];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int r = 0; r < DF::kSelK; r++) {
    float bv = -INFINITY;
    int bi = INT_MAX, bj = -1;
    for (int j = 0; j < nv; j++)
      if (df_better(v[j], id[j], bv, bi)) bv = v[j], bi = id[j], bj = j;
    float wv = bv;
    int wi = bi;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (df_better(ov, oi, wv, wi)) wv = ov, wi = oi;
    }
    if (lane == 0) sv[warp] = wv, si[warp] = wi;
    __syncthreads();
    if (threadIdx.x == 0) {
      float b = sv[0];
      int bi2 = si[0];
      for (int w = 1; w < 8; w++)
        if (df_better(sv[w], si[w], b, bi2)) b = sv[w], bi2 = si[w];
      out_v[r] = b, out_i[r] = bi2, sw[0] = bi2;
    }
    __syncthreads();
    if (bj >= 0 && id[bj] == sw[0]) v[bj] = -INFINITY, id[bj] = INT_MAX;
    __syncthreads();
  }
}

// The warp's top-16 of its lanes' n values each (removed as taken) -> out (lane i < 16 holds entry i).
template <int N>
__device__ __forceinline__ void df_warp_top16(float (&v)[N], int (&id)[N], float& out_v, int& out_i) {
  const int lane = threadIdx.x % 32;
  out_v = -INFINITY, out_i = INT_MAX;
  for (int r = 0; r < DF::kSelK; r++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < N; j++)
      if (df_better(v[j], id[j], bv, bi)) bv = v[j], bi = id[j];
    float wv = bv;
    int wi = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (df_better(ov, oi, wv, wi)) wv = ov, wi = oi;
    }
    if (lane == r) out_v = wv, out_i = wi;
#pragma unroll
    for (int j = 0; j < N; j++)  // (ids are distinct: only the owner matches)
      if (id[j] == wi) v[j] = -INFINITY, id[j] = INT_MAX;
  }
}

// Stage 1, block (chunk c, row r) of 4 warps: each warp the top-16 of its 512 values (16 a lane), then warp 0 the
// top-16 of the 4 x 16.
__global__ void __launch_bounds__(128) df_top1_kernel(const float* logits, int V, float* pv, int32_t* pi) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x, r = blockIdx.y, nc = gridDim.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int b = c * kDfTopChunk + warp * (kDfTopChunk / 4);
  const float* x = logits + int64_t(r) * V;
  float v[16];
  int id[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int i = b + j * 32 + lane;
    v[j] = i < V ? x[i] : -INFINITY, id[j] = i < V ? i : INT_MAX;
  }
  float wv;
  int wi;
  df_warp_top16(v, id, wv, wi);
  __shared__ float sv[4 * DF::kSelK];
  __shared__ int si[4 * DF::kSelK];
  if (lane < DF::kSelK) sv[warp * DF::kSelK + lane] = wv, si[warp * DF::kSelK + lane] = wi;
  __syncthreads();
  if (warp != 0) return;
  float v2[2] = {sv[lane], sv[32 + lane]};
  int id2[2] = {si[lane], si[32 + lane]};
  df_warp_top16(v2, id2, wv, wi);
  if (lane < DF::kSelK) {
    pv[(int64_t(r) * nc + c) * DF::kSelK + lane] = wv;
    pi[(int64_t(r) * nc + c) * DF::kSelK + lane] = wi;
  }
}

__global__ void __launch_bounds__(256) df_top2_kernel(const float* pv, const int32_t* pi, int nc, float* out_v,
                                                      int32_t* out_i) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, N = nc * DF::kSelK;
  float v[8];
  int id[8];
  for (int j = 0; j < 8; j++) v[j] = -INFINITY, id[j] = INT_MAX;
  for (int j = 0; j < 8 && j * 256 + int(threadIdx.x) < N; j++) {
    v[j] = pv[int64_t(r) * N + j * 256 + threadIdx.x];
    id[j] = pi[int64_t(r) * N + j * 256 + threadIdx.x];
  }
  df_block_top16(v, id, 8, out_v + r * DF::kSelK, out_i + r * DF::kSelK);
}

__global__ void df_silu_mul_kernel(const float* gu, int T, float* out) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * DF::kInter) return;
  const int64_t t = i / DF::kInter, j = i % DF::kInter;
  out[i] = siluf(gu[t * 2 * DF::kInter + j]) * gu[t * 2 * DF::kInter + DF::kInter + j];
}

__device__ __forceinline__ void bf16x8(const bf16* p, float* v) {
  const uint4 r = __ldg(reinterpret_cast<const uint4*>(p));
  const bf16* b = reinterpret_cast<const bf16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __bfloat162float(b[j]);
}

// Block e: lattice[e][p][c] = unary[e][c] + sum_r pred[prev(e, p)][r] hp[e][r] succ[cand[e][c]][r], prev(0, .) the
// anchor (p = 0 only), prev(e, p) = cand[e - 1][p].
__global__ void __launch_bounds__(256) df_lattice_kernel(const float* cand_v, const int32_t* cand_i, const float* hp,
                                                         const bf16* pred_cb, const bf16* succ_cb,
                                                         const int32_t* anchor, float* lattice) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK, R = DF::kSelRank;
  __shared__ float s_succ[K][R], s_pred[K][R];
  const int e = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int np = e == 0 ? 1 : K;
  const float hpv = hp[e * R + tid];
  for (int i = tid; i < K * R / 8; i += blockDim.x) {
    const int c = i / (R / 8), r8 = (i % (R / 8)) * 8;
    bf16x8(succ_cb + int64_t(cand_i[e * K + c]) * R + r8, &s_succ[c][r8]);
    if (c < np) bf16x8(pred_cb + int64_t(e == 0 ? *anchor : cand_i[(e - 1) * K + c]) * R + r8, &s_pred[c][r8]);
  }
  __syncthreads();
  for (int p = 0; p < np; p++) s_pred[p][tid] *= hpv;
  __syncthreads();
  for (int pc = warp; pc < np * K; pc += blockDim.x / 32) {
    const int p = pc / K, c = pc % K;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < R / 32; j++) acc += s_pred[p][lane + 32 * j] * s_succ[c][lane + 32 * j];
    acc = warp_sum(acc);
    if (lane == 0) lattice[(e * K + p) * K + c] = cand_v[e * K + c] + acc;
  }
}

// The greedy walk (one warp): at position e the best candidate of the row of the previous choice (ties: the lower
// index).
__global__ void df_walk_kernel(const float* lattice, const int32_t* cand_i, int32_t* out, int nd) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK;
  const int lane = threadIdx.x;
  int prev = 0;
  for (int e = 0; e < nd; e++) {
    float v = lane < K ? lattice[(e * K + prev) * K + lane] : -INFINITY;
    int idx = lane;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
      if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    prev = idx;
    if (lane == 0) out[e] = cand_i[e * K + idx];
  }
}

}  // namespace

void df_conv(const float* h, const float* coef, int side, const float* base, int T, float* out, bool acc,
             cudaStream_t s, int blk) {
  launch_pdl(df_conv_kernel, dim3(blocks(int64_t(T) * DF::kHidden, 256)), dim3(256), 0, s, h, coef, side, base, T, out,
             acc, blk > 0 ? blk : DF::kBlock);
  Q27_CUDA(cudaGetLastError());
}

void df_qk(const float* x, int64_t ld, int nq, int koff, int voff, const float* q_norm, const float* k_norm,
           const int* pos_d, int pos_add, int T, float* q, float* ring_k, float* ring_v, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(df_qk_kernel, dim3(T, nq + DF::kKvHeads), dim3(DF::kHeadDim), 0, s, x, ld, nq, koff, voff, q_norm, k_norm,
             pos_d, pos_add, q, ring_k, ring_v);
  Q27_CUDA(cudaGetLastError());
}

void df_qk_lanes(const float* x, int64_t ld, int nq, int koff, int voff, const float* q_norm, const float* k_norm,
                 const DfLanes& L, int B, float* q, cudaStream_t s) {
  if (L.n == 0 || B == 0) return;
  launch_pdl(df_qk_lanes_kernel, dim3(B, nq + DF::kKvHeads, L.n), dim3(DF::kHeadDim), 0, s, x, ld, nq, koff, voff,
             q_norm, k_norm, L, B, q);
  Q27_CUDA(cudaGetLastError());
}

void df_attn(const float* q, const float* ring_k, const float* ring_v, const int* pos_d, int T, float* out, float* ws,
             cudaStream_t s) {
  Q27_CHECK(T >= 1 && T <= DF::kBlock, "df_attn: 1..8 rows");
  launch_pdl(df_attn_kernel, dim3(DF::kHeads, kDfSplits), dim3(DF::kBlock * 32), 0, s, q, ring_k, ring_v, pos_d, T, ws);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_attn_combine_kernel, dim3(T, DF::kHeads), dim3(DF::kHeadDim), 0, s, ws, T, out);
  Q27_CUDA(cudaGetLastError());
}

void df_attn_lanes(const float* q, const DfLanes& L, int B, float* out, float* ws, cudaStream_t s) {
  if (L.n == 0) return;
  Q27_CHECK(B >= 1 && B <= DF::kBlock, "df_attn_lanes: 1..8 rows");
  const int64_t stride = int64_t(df_attn_ws_floats());
  launch_pdl(df_attn_lanes_kernel, dim3(DF::kHeads, kDfSplits, L.n), dim3(DF::kBlock * 32), 0, s, q, L, B, ws, stride);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_attn_combine_lanes_kernel, dim3(B, DF::kHeads, L.n), dim3(DF::kHeadDim), 0, s, ws, B, stride, out);
  Q27_CUDA(cudaGetLastError());
}

size_t df_attn_ws_floats() { return size_t(kDfSplits) * DF::kBlock * DF::kHeads * kDfPart; }

void df_top16(const float* logits, int rows, int V, float* vals, int32_t* ids, float* ws, cudaStream_t s) {
  const int nc = blocks(V, kDfTopChunk);
  Q27_CHECK(nc <= kDfTopChunksMax, "df_top16: V up to 128 x 2048");
  float* pv = ws;
  int32_t* pi = reinterpret_cast<int32_t*>(ws + size_t(rows) * nc * DF::kSelK);
  launch_pdl(df_top1_kernel, dim3(nc, rows), dim3(128), 0, s, logits, V, pv, pi);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_top2_kernel, dim3(rows), dim3(256), 0, s, pv, pi, nc, vals, ids);
  Q27_CUDA(cudaGetLastError());
}

size_t df_top16_ws_floats(int rows) { return size_t(rows) * kDfTopChunksMax * DF::kSelK * 2; }

void df_silu_mul(const float* gu, int T, float* out, cudaStream_t s) {
  launch_pdl(df_silu_mul_kernel, dim3(blocks(int64_t(T) * DF::kInter, 256)), dim3(256), 0, s, gu, T, out);
  Q27_CUDA(cudaGetLastError());
}

void df_select(const float* cand_v, const int32_t* cand_i, const float* hp, const bf16* pred_cb, const bf16* succ_cb,
               const int32_t* anchor, float* lattice, int32_t* out, cudaStream_t s, int nd) {
  launch_pdl(df_lattice_kernel, dim3(nd), dim3(256), 0, s, cand_v, cand_i, hp, pred_cb, succ_cb, anchor,
             lattice);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_walk_kernel, dim3(1), dim3(32), 0, s, lattice, cand_i, out, nd);
  Q27_CUDA(cudaGetLastError());
}

namespace {
__global__ void df_lanes_ids_kernel(const int32_t* anc, int n, int B, int32_t mask, int32_t* lids) {
  pdl_trigger();
  pdl_wait();
  const int i = threadIdx.x;
  if (i < n * B) lids[i] = i % B == 0 ? anc[i / B] : mask;
}

__global__ void df_lanes_rows_kernel(const int32_t* lids, int B, const int32_t* drafts, int nd, DfLaneRows L, int n,
                                     int32_t* ids) {
  pdl_trigger();
  pdl_wait();
  const int z = threadIdx.x / 32, i = threadIdx.x % 32;
  if (z >= n) return;
  if (i == 0) ids[L.r[z]] = lids[z * B];
  if (i < L.D[z]) ids[L.r[z] + 1 + i] = drafts[z * nd + i];
}
}  // namespace

void df_lanes_ids(const int32_t* anc, int n, int B, int32_t mask, int32_t* lids, cudaStream_t s) {
  Q27_CHECK(n * B <= 1024, "df_lanes_ids: at most 1024 rows");
  launch_pdl(df_lanes_ids_kernel, dim3(1), dim3(n * B), 0, s, anc, n, B, mask, lids);
  Q27_CUDA(cudaGetLastError());
}

void df_lanes_rows(const int32_t* lids, int B, const int32_t* drafts, int nd, const DfLaneRows& L, int n, int32_t* ids,
                   cudaStream_t s) {
  Q27_CHECK(n <= kMaxLanes && nd <= 32, "df_lanes_rows: lanes / drafts");
  launch_pdl(df_lanes_rows_kernel, dim3(1), dim3(32 * n), 0, s, lids, B, drafts, nd, L, n, ids);
  Q27_CUDA(cudaGetLastError());
}

// Batched lattice across n lanes: blockIdx.x = e (0..nd-1), blockIdx.y = z (0..n-1).
__global__ void __launch_bounds__(256) df_lattice_lanes_kernel(const float* cand_v, const int32_t* cand_i,
                                                               const float* hp, const bf16* pred_cb,
                                                               const bf16* succ_cb, const int32_t* ids, int B, int nd,
                                                               float* lattice) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK, R = DF::kSelRank;
  __shared__ float s_succ[K][R], s_pred[K][R];
  const int e = blockIdx.x, z = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const size_t c0 = size_t(z) * nd;
  const float* cv = cand_v + c0 * K;
  const int32_t* ci = cand_i + c0 * K;
  const float* h = hp + c0 * R;
  const int32_t* anchor = ids + size_t(z) * B;
  float* lat = lattice + size_t(z) * DF::kDraft * K * K;
  const int np = e == 0 ? 1 : K;
  const float hpv = h[e * R + tid];
  for (int i = tid; i < K * R / 8; i += blockDim.x) {
    const int c = i / (R / 8), r8 = (i % (R / 8)) * 8;
    bf16x8(succ_cb + int64_t(ci[e * K + c]) * R + r8, &s_succ[c][r8]);
    if (c < np) bf16x8(pred_cb + int64_t(e == 0 ? *anchor : ci[(e - 1) * K + c]) * R + r8, &s_pred[c][r8]);
  }
  __syncthreads();
  for (int p = 0; p < np; p++) s_pred[p][tid] *= hpv;
  __syncthreads();
  for (int pc = warp; pc < np * K; pc += blockDim.x / 32) {
    const int p = pc / K, c = pc % K;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < R / 32; j++) acc += s_pred[p][lane + 32 * j] * s_succ[c][lane + 32 * j];
    acc = warp_sum(acc);
    if (lane == 0) lat[(e * K + p) * K + c] = cv[e * K + c] + acc;
  }
}

__global__ void df_walk_lanes_kernel(const float* lattice, const int32_t* cand_i, int32_t* out, int nd) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK;
  const int z = blockIdx.x, lane = threadIdx.x;
  const size_t c0 = size_t(z) * nd;
  const float* lat = lattice + size_t(z) * DF::kDraft * K * K;
  const int32_t* ci = cand_i + c0 * K;
  int32_t* o = out + c0;
  int prev = 0;
  for (int e = 0; e < nd; e++) {
    float v = lane < K ? lat[(e * K + prev) * K + lane] : -INFINITY;
    int idx = lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
      if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    prev = idx;
    if (lane == 0) o[e] = ci[e * K + prev];
  }
}

void df_select_lanes(const float* cand_v, const int32_t* cand_i, const float* hp, const bf16* pred_cb,
                     const bf16* succ_cb, const int32_t* ids, int B, int n, int nd, float* lattice, int32_t* out,
                     cudaStream_t s) {
  if (n <= 0 || nd <= 0) return;
  launch_pdl(df_lattice_lanes_kernel, dim3(nd, n), dim3(256), 0, s, cand_v, cand_i, hp, pred_cb, succ_cb, ids, B, nd,
             lattice);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_walk_lanes_kernel, dim3(n), dim3(32), 0, s, lattice, cand_i, out, nd);
  Q27_CUDA(cudaGetLastError());
}

namespace {
constexpr int kArgmaxSplits = 16;

__global__ void __launch_bounds__(256) argmax_stage1_kernel(const float* logits, int V, float* pv, int32_t* pi) {
  pdl_trigger();
  pdl_wait();
  const int sp = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const float* x = logits + int64_t(row) * V;
  const int v4 = V / 4;
  const int per = (v4 + kArgmaxSplits - 1) / kArgmaxSplits;
  const int c0 = sp * per, c1 = min(v4, c0 + per);
  float bv = -INFINITY;
  int bi = INT_MAX;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = c0 + tid; i < c1; i += 256) {
    const float4 v = __ldg(x4 + i);
    const int base = i * 4;
    if (v.x > bv || (v.x == bv && base < bi)) bv = v.x, bi = base;
    if (v.y > bv || (v.y == bv && base + 1 < bi)) bv = v.y, bi = base + 1;
    if (v.z > bv || (v.z == bv && base + 2 < bi)) bv = v.z, bi = base + 2;
    if (v.w > bv || (v.w == bv && base + 3 < bi)) bv = v.w, bi = base + 3;
  }
  if (sp == kArgmaxSplits - 1) {
    for (int i = v4 * 4 + tid; i < V; i += 256) {
      const float v = x[i];
      if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
    }
  }
  // Warp reduce
  const int warp = tid / 32, lane = tid % 32;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) sv[warp] = bv, si[warp] = bi;
  __syncthreads();
  if (warp == 0) {
    bv = lane < 8 ? sv[lane] : -INFINITY;
    bi = lane < 8 ? si[lane] : INT_MAX;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) {
      pv[row * kArgmaxSplits + sp] = bv;
      pi[row * kArgmaxSplits + sp] = bi;
    }
  }
}

__global__ void argmax_stage2_kernel(const float* pv, const int32_t* pi, int32_t* out_i) {
  pdl_trigger();
  pdl_wait();
  const int row = blockIdx.x, lane = threadIdx.x;
  float bv = lane < kArgmaxSplits ? pv[row * kArgmaxSplits + lane] : -INFINITY;
  int bi = lane < kArgmaxSplits ? pi[row * kArgmaxSplits + lane] : INT_MAX;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
  if (lane == 0) out_i[row] = bi;
}
}  // namespace

__global__ void gdn_conv_commit_lanes_kernel(const float* raw, int rs, CommitConvLanes L) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  const int64_t layer = blockIdx.y;
  const int z = blockIdx.z;
  const int n = L.m[z];
  float* st = L.conv[z] + (layer * M::kConvDim + c) * H;
  const float* r = raw + (layer * rs + L.r0[z]) * M::kConvDim + c;
  for (int i = 0; i < H; i++) {
    const int j = n + i;
    st[i] = j < H ? st[j] : r[int64_t(j - H) * M::kConvDim];
  }
}

__global__ void ple_prev_pos_lanes_kernel(const int32_t* ids, CommitPleLanes L) {
  pdl_trigger();
  pdl_wait();
  const int z = threadIdx.x;
  if (z >= L.n) return;
  *L.pos_d[z] = L.pos_new[z];
  const int n = L.m[z];
  int32_t* prev = L.prev[z];
  if (n > 0) {
    const int32_t* row = ids + L.r0[z];
    const int32_t a = n >= 2 ? row[n - 2] : prev[1], b = row[n - 1];
    prev[0] = a, prev[1] = b;
  }
}

__global__ void ple_hist_lanes_kernel(const float* normed, CommitPleLanes L) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  const int z = blockIdx.y;
  const int n = L.m[z];
  float* hc = L.hist[z] + int64_t(c) * M::kPleHist;
  const float* nr = normed + int64_t(L.r0[z]) * kHD + c;
  for (int i = 0; i < M::kPleHist; i++) {
    const int j = n + i;
    hc[i] = j < M::kPleHist ? hc[j] : nr[int64_t(j - M::kPleHist) * kHD];
  }
}

__global__ void __launch_bounds__(DF::kHeadDim) df_ctx_store_lanes_kernel(const float* df_kv, CommitDfLanes L) {
  pdl_trigger();
  __shared__ float xs[DF::kHeadDim];
  const int t = blockIdx.x, lh = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
  pdl_wait();
  if (t >= L.m[z]) return;
  const int l = lh / DF::kKvHeads, h = lh % DF::kKvHeads;
  const int pos = L.pos0[z] + t;
  constexpr int KV = DF::kLayers * DF::kKv;
  const float* row = df_kv + int64_t(L.r0[z] + t) * KV + l * DF::kKv;
  const float k = df_norm_rope(row[h * DF::kHeadDim + d], L.k_norm[l], pos, xs);
  const int64_t c = (int64_t(pos % DF::kRing) * DF::kKvHeads + h) * DF::kHeadDim + d;
  const size_t ring = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim;
  L.rk[z][l * ring + c] = k;
  L.rv[z][l * ring + c] = row[DF::kKvHeads * DF::kHeadDim + h * DF::kHeadDim + d];
}

__global__ void ple_out_lanes_kernel(float* h, const float* gated, const float* normed, PleLanes L, const float* w) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  const int t = blockIdx.y, z = blockIdx.z;
  if (t >= L.k[z]) return;
  const int r0 = L.r0[z];
  const float* hist = L.hist[z];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < M::kPleConvK; k++) {
    const int j = t - (M::kPleConvK - 1 - k) * M::kPleNgram;
    const float x = j >= 0 ? normed[int64_t(r0 + j) * kHD + c] : hist[int64_t(c) * M::kPleHist + M::kPleHist + j];
    acc += w[c * M::kPleConvK + k] * x;
  }
  const int64_t idx = int64_t(r0 + t) * kHD + c;
  h[idx] += gated[idx] + siluf(acc);
}

void ple_out_lanes(float* h, const float* gated, const float* normed, const PleLanes& L, const float* w, int max_k,
                   cudaStream_t s) {
  if (L.n == 0 || max_k <= 0) return;
  launch_pdl(ple_out_lanes_kernel, dim3(blocks(kHD, 256), max_k, L.n), dim3(256), 0, s, h, gated, normed, L, w);
  Q27_CUDA(cudaGetLastError());
}

void gdn_conv_commit_lanes(const float* raw, int rs, int layers, const CommitConvLanes& L, cudaStream_t s) {
  if (L.n == 0 || layers == 0) return;
  launch_pdl(gdn_conv_commit_lanes_kernel, dim3(blocks(M::kConvDim, 256), layers, L.n), dim3(256), 0, s, raw, rs, L);
  Q27_CUDA(cudaGetLastError());
}

void ple_commit_lanes(const int32_t* ids, const float* normed, const CommitPleLanes& L, cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(ple_prev_pos_lanes_kernel, dim3(1), dim3(L.n), 0, s, ids, L);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_hist_lanes_kernel, dim3(blocks(kHD, 256), L.n), dim3(256), 0, s, normed, L);
  Q27_CUDA(cudaGetLastError());
}

void df_ctx_store_lanes(const float* df_kv, int max_m, const CommitDfLanes& L, cudaStream_t s) {
  if (L.n == 0 || max_m <= 0) return;
  launch_pdl(df_ctx_store_lanes_kernel, dim3(max_m, DF::kLayers * DF::kKvHeads, L.n), dim3(DF::kHeadDim), 0, s, df_kv,
             L);
  Q27_CUDA(cudaGetLastError());
}

void argmax_rows(const float* logits, int rows, int V, int32_t* out_i, void* ws, cudaStream_t s) {
  if (rows <= 0) return;
  float* pv = static_cast<float*>(ws);
  int32_t* pi = reinterpret_cast<int32_t*>(pv + size_t(rows) * kArgmaxSplits);
  launch_pdl(argmax_stage1_kernel, dim3(kArgmaxSplits, rows), dim3(256), 0, s, logits, V, pv, pi);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(argmax_stage2_kernel, dim3(rows), dim3(32), 0, s, pv, pi, out_i);
  Q27_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- speculative sampling

namespace {

// Counter-based uniform in [0, 1) (the same mix as common/spec.h's rng_uniform).
__device__ __forceinline__ float chain_uniform(uint64_t seed, uint64_t step, uint32_t idx) {
  uint64_t z = seed + (step * 256 + idx + 1) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return float(z >> 40) * (1.f / 16777216.f);
}

// The sampler's distribution over a sorted list v [K] (descending): p (unnormalized) after the temperature, min_p and
// top-p cuts; returns the entries kept, their mass in `mass` (common/sampling.cu's target_dist).
__device__ int chain_dist(const float* v, int K, float temperature, float top_p, float min_p, float* p, float& mass) {
  float total = 0.f;
  for (int i = 0; i < K; i++) total += p[i] = expf((v[i] - v[0]) / temperature);
  if (min_p > 0.f) {
    int m = 1;
    while (m < K && p[m] >= min_p) m++;
    if (m < K) {
      K = m, total = 0.f;
      for (int i = 0; i < K; i++) total += p[i];
    }
  }
  int n = K;
  float cum = 0.f;
  for (int i = 0; i < K; i++) {
    cum += p[i] / total;
    if (cum >= top_p) {
      n = i + 1;
      break;
    }
  }
  mass = 0.f;
  for (int i = 0; i < n; i++) mass += p[i];
  return n;
}

__device__ __forceinline__ void spec_chain_accept_body(const float* tv, const int32_t* ti, int K, int ld,
                                                       const int32_t* drafts, int D, float temperature, float top_p,
                                                       float min_p, uint64_t seed, uint64_t step, int32_t* out) {
  if (temperature <= 0.f) {  // greedy: the rows' first entries while they are the drafts
    int r = 0;
    while (r < D && ti[r * ld] == drafts[r]) out[1 + r] = drafts[r], r++;
    out[1 + r] = ti[r * ld];
    out[0] = r + 1;
    return;
  }
  float p[64];
  for (int r = 0;; r++) {
    const float* v = tv + r * ld;
    const int32_t* id = ti + r * ld;
    float mass;
    const int m = chain_dist(v, K, temperature, top_p, min_p, p, mass);
    if (r < D) {
      const int x = drafts[r];
      int xi = -1;
      for (int i = 0; i < m; i++)
        if (id[i] == x) xi = i;
      if (xi >= 0 && chain_uniform(seed, step, 32 + r) * mass < p[xi]) {
        out[1 + r] = x;
        continue;
      }
      if (xi >= 0) mass -= p[xi], p[xi] = 0.f;  // rejected: the residual p - q = p without x
    }
    float c = 0.f, u = chain_uniform(seed, step, 160 + r) * mass;
    int tok = -1;
    for (int i = 0; i < m && tok < 0; i++) {
      c += p[i];
      if (u < c && p[i] > 0.f) tok = id[i];
    }
    if (tok < 0)  // (rounding at the end of the list: the last kept entry with mass)
      for (int i = m - 1; i >= 0 && tok < 0; i--)
        if (p[i] > 0.f) tok = id[i];
    out[1 + r] = tok;
    out[0] = r + 1;
    return;
  }
}

__global__ void spec_chain_accept_kernel(const float* tv, const int32_t* ti, int K, int ld, const int32_t* drafts,
                                         int D, float temperature, float top_p, float min_p, uint64_t seed,
                                         uint64_t step, int32_t* out) {
  if (threadIdx.x != 0) return;
  spec_chain_accept_body(tv, ti, K, ld, drafts, D, temperature, top_p, min_p, seed, step, out);
}

__global__ void spec_chain_accept_lanes_kernel(const float* tv, const int32_t* ti, int K, int ld, const int32_t* ids,
                                               AcceptLanes L, int32_t* out_all, int out_stride) {
  if (threadIdx.x != 0) return;
  const int z = blockIdx.x;
  const int r0 = L.r0[z];
  spec_chain_accept_body(tv + int64_t(r0) * ld, ti + int64_t(r0) * ld, K, ld, ids + r0 + 1, L.D[z], L.temp[z],
                         L.topp[z], L.minp[z], L.seed[z], L.step[z], out_all + size_t(z) * out_stride);
}

}  // namespace

void spec_chain_accept(const float* tv, const int32_t* ti, int K, int ld, const int32_t* drafts, int D,
                       float temperature, float top_p, float min_p, uint64_t seed, uint64_t step, int32_t* out,
                       cudaStream_t s) {
  Q27_CHECK(K >= 1 && K <= 64 && ld >= K && D >= 0 && D < 16, "spec_chain_accept: K 1..64, D 0..15");
  spec_chain_accept_kernel<<<1, 32, 0, s>>>(tv, ti, K, ld, drafts, D, temperature, top_p, min_p, seed, step, out);
  Q27_CUDA(cudaGetLastError());
}

void spec_chain_accept_lanes(const float* tv, const int32_t* ti, int K, int ld, const int32_t* ids,
                             const AcceptLanes& L, int32_t* out, int out_stride, cudaStream_t s) {
  if (L.n == 0) return;
  Q27_CHECK(K >= 1 && K <= 64 && ld >= K, "spec_chain_accept_lanes: K 1..64");
  spec_chain_accept_lanes_kernel<<<L.n, 32, 0, s>>>(tv, ti, K, ld, ids, L, out, out_stride);
  Q27_CUDA(cudaGetLastError());
}

namespace {

__global__ void bias_rows_kernel(float* logits, int V, const int32_t* ids, const float* vals, int n,
                                 const int32_t* eos, int neos, int eos_before, int first_pos) {
  const int r = blockIdx.x;
  float* row = logits + size_t(r) * V;
  for (int i = threadIdx.x; i < n; i += blockDim.x) row[ids[i]] += vals[i];
  __syncthreads();
  if (threadIdx.x < neos && first_pos + r < eos_before) row[eos[threadIdx.x]] = -INFINITY;
}

// One block of 64 threads per row: thread i's entry gets its penalty, then goes to its rank.
__global__ void penalize_chain_kernel(float* tv, int32_t* ti, const uint32_t* counts, const int32_t* chain,
                                      float presence, float frequency) {
  const int r = blockIdx.x, i = threadIdx.x;
  __shared__ float v[64];
  __shared__ int32_t id[64];
  const int32_t t = ti[r * 64 + i];
  int c = int(counts[t]);
  for (int j = 1; j <= r; j++) c += chain[j] == t;
  v[i] = tv[r * 64 + i] - (presence * (c > 0) + frequency * float(c));
  id[i] = t;
  __syncthreads();
  int rank = 0;
  for (int j = 0; j < 64; j++) rank += v[j] > v[i] || (v[j] == v[i] && j < i);
  tv[r * 64 + rank] = v[i];
  ti[r * 64 + rank] = id[i];
}

__global__ void chain_count_kernel(uint32_t* counts, const int32_t* out, int delta) {
  if (threadIdx.x != 0) return;
  for (int i = 0; i < out[0]; i++) counts[out[1 + i]] += uint32_t(delta);
}

__global__ void chain_logprobs_kernel(const float* logits, int V, const int32_t* li, const float* ll, int top,
                                      const int32_t* out, Logprobs* dst) {
  const int j = threadIdx.x, n = out[0];
  if (j == 0) dst->n = n, dst->top = top;
  if (j >= n) return;
  const float* row = logits + size_t(j) * V;
  const float lse = row[li[j * kMaxTopLogprobs]] - ll[j * kMaxTopLogprobs];  // (logit - log-prob of the top entry)
  dst->lp[j] = row[out[1 + j]] - lse;
  for (int e = 0; e < top; e++) {
    dst->top_id[j][e] = li[j * kMaxTopLogprobs + e];
    dst->top_lp[j][e] = ll[j * kMaxTopLogprobs + e];
  }
}

}  // namespace

void bias_rows(float* logits, int V, int k, const int32_t* ids, const float* vals, int n, const int32_t* eos, int neos,
               int eos_before, int first_pos, cudaStream_t s) {
  Q27_CHECK(k >= 1 && neos <= 32, "bias_rows: out of range");
  bias_rows_kernel<<<k, 128, 0, s>>>(logits, V, ids, vals, n, eos, neos, eos_before, first_pos);
  Q27_CUDA(cudaGetLastError());
}

void penalize_chain(float* tv, int32_t* ti, int k, const uint32_t* counts, const int32_t* chain, float presence,
                    float frequency, cudaStream_t s) {
  penalize_chain_kernel<<<k, 64, 0, s>>>(tv, ti, counts, chain, presence, frequency);
  Q27_CUDA(cudaGetLastError());
}

void chain_count(uint32_t* counts, const int32_t* out, int delta, cudaStream_t s) {
  chain_count_kernel<<<1, 32, 0, s>>>(counts, out, delta);
  Q27_CUDA(cudaGetLastError());
}

void chain_logprobs(const float* logits, int V, const int32_t* li, const float* ll, int top, const int32_t* out,
                    Logprobs* dst, cudaStream_t s) {
  Q27_CHECK(top >= 0 && top <= kMaxTopLogprobs, "chain_logprobs: top 0..20");
  chain_logprobs_kernel<<<1, kLogprobTokens, 0, s>>>(logits, V, li, ll, top, out, dst);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::qw4

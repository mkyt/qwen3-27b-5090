// Qwen4's own kernels (see ops.h). First versions for correctness: simple grids, fp32 math, no fusion.
#include "ops.h"

#include <algorithm>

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
  const int r = blockIdx.x;
  const float* xr = x + r * ld;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xr[d] * xr[d];
  const float inv = rsqrtf(block_sum(ss) / D + eps);
  const float* wr = w + int64_t(r % wrows) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) out[int64_t(r) * D + d] = xr[d] * inv * wr[d];
}

__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Thread per (row, block of 32).
__global__ void iq4nl_rows_kernel(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int n, int K,
                                  float* out) {
  const int nb = K / 32;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n) * nb) return;
  const int r = int(i / nb), b = int(i % nb);
  const uint8_t* p = src + int64_t(ids[r]) * row_bytes + b * 18;
  const unsigned short dh = (unsigned short)(p[0] | (p[1] << 8));
  const float d = __half2float(__ushort_as_half(dh));
  float* o = out + int64_t(r) * K + b * 32;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const uint8_t q = p[2 + j];
    o[j] = d * kIq4nl[q & 15];
    o[j + 16] = d * kIq4nl[q >> 4];
  }
}

// y [T][N] = x [T][K] . w [N][K]^T: 64 x 64 tiles, 256 threads with 4 x 4 outputs each, K steps of 16.
template <class W>
__device__ __forceinline__ float wval(const W* w, int64_t i);
template <>
__device__ __forceinline__ float wval<bf16>(const bf16* w, int64_t i) { return __bfloat162float(w[i]); }
template <>
__device__ __forceinline__ float wval<float>(const float* w, int64_t i) { return w[i]; }

template <class W>
__global__ void __launch_bounds__(256) linear_kernel(const float* x, int64_t ldx, const W* w, int T, int N, int K,
                                                     float* y) {
  __shared__ float xs[16][64 + 1], ws[16][64 + 1];
  const int t0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += 16) {
    for (int i = threadIdx.x; i < 64 * 16; i += 256) {
      const int r = i / 16, c = i % 16;
      const int t = t0 + r, n = n0 + r, k = k0 + c;
      xs[c][r] = (t < T && k < K) ? x[int64_t(t) * ldx + k] : 0.f;
      ws[c][r] = (n < N && k < K) ? wval(w, int64_t(n) * K + k) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 16; c++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = xs[c][ty * 4 + i], b[i] = ws[c][tx * 4 + i];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int t = t0 + ty * 4 + i, n = n0 + tx * 4 + j;
      if (t < T && n < N) y[int64_t(t) * N + n] = acc[i][j];
    }
}

// ---------------------------------------------------------------- hyper-connections

__global__ void hc_repeat_kernel(const float* x, int T, float* h) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, n = i % kD;
  h[i] = x[t * kD + n];
}

__global__ void hc_act_kernel(const float* lo, int ld, int T, float* a) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kHcRank) return;
  const int64_t t = i / M::kHcRank, j = i % M::kHcRank;
  a[i] = siluf(lo[t * ld + j] / M::kHc);
}

__global__ void hc_mix_kernel(const float* xn, const float* gate, int T, float* mixed) {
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

__global__ void hc_combine_kernel(float* h, const float* y, const float* lo, int ld, int T) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, s = (i / kD) % M::kHc, n = i % kD;
  h[i] += 2.f * sigmoidf(lo[t * ld + M::kHcRank + s] / M::kHc) * y[t * kD + n];
}

// ---------------------------------------------------------------- PLE

__global__ void ple_rows_kernel(const int32_t* ids, int T, const int32_t* prev, PleIds p, int32_t* rows) {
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

__global__ void ple_prev_kernel(const int32_t* ids, int T, int32_t* prev) {
  const int32_t a = T >= 2 ? ids[T - 2] : prev[1], b = ids[T - 1];
  prev[0] = a, prev[1] = b;
}

// Block per (t, stream).
__global__ void ple_score_kernel(const float* key, const float* query, int T, float* score) {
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
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, s = (i / kD) % M::kHc, n = i % kD;
  gated[i] = value[t * kD + n] * sigmoidf(score[t * M::kHc + s]);
}

__global__ void ple_out_kernel(float* h, const float* gated, const float* normed, const float* hist, const float* w,
                               int T) {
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

// New history: the last kPleHist entries of [hist | normed]; thread per channel (in place, increasing index).
__global__ void ple_hist_kernel(const float* normed, float* hist, int T) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  float* hc = hist + int64_t(c) * M::kPleHist;
  for (int i = 0; i < M::kPleHist; i++) {
    const int j = T + i;
    hc[i] = j < M::kPleHist ? hc[j] : normed[int64_t(j - M::kPleHist) * kHD + c];
  }
}

// ---------------------------------------------------------------- GDN

__global__ void gdn_conv_kernel(const float* qkv, int ld, const float* state, const float* w, int T, float* conv) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kConvDim) return;
  const int t = int(i / M::kConvDim), c = int(i % M::kConvDim);
  constexpr int H = M::kConvK - 1;
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < M::kConvK; k++) {
    const int j = t + k - H;
    const float x = j >= 0 ? qkv[int64_t(j) * ld + c] : state[c * H + H + j];
    acc += w[c * M::kConvK + k] * x;
  }
  conv[i] = siluf(acc);
}

__global__ void gdn_state_kernel(const float* qkv, int ld, float* state, int T) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  float* st = state + c * H;
  for (int i = 0; i < H; i++) {
    const int j = T + i;
    st[i] = j < H ? st[j] : qkv[int64_t(j - H) * ld + c];
  }
}

// Block (t, y) of 256 threads: y < 16 key head y (q: threads 0-127, k: 128-255); y >= 16 value head y - 16 (tiled).
__global__ void __launch_bounds__(256) gdn_split_kernel(const float* conv, const float* ba, int ld, const float* a,
                                                        const float* dt, float* q, float* k, float* v, float* g,
                                                        float* beta) {
  constexpr int Q = M::kKHeads * M::kKDim;  // 2048
  const int t = blockIdx.x, y = blockIdx.y, j = threadIdx.x;
  const float* ct = conv + int64_t(t) * M::kConvDim;
  if (y >= M::kKHeads) {
    const int hv = y - M::kKHeads, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
    if (j < M::kVDim) v[(int64_t(t) * M::kVHeads + gh) * M::kVDim + j] = ct[2 * Q + hv * M::kVDim + j];
    return;
  }
  const bool isk = j >= M::kKDim;
  const int d = j % M::kKDim;
  const float x = ct[(isk ? Q : 0) + y * M::kKDim + d];
  __shared__ float red[8];
  float sq = warp_sum(x * x);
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
    const float* bt = ba + int64_t(t) * ld;
    const float xa = bt[M::kVHeads + hv] + dt[hv];
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    g[int64_t(t) * M::kVHeads + gh] = sp * a[hv];
    beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(bt[hv]);
  }
}

// Block per (t, tiled value head), 128 threads.
__global__ void gdn_out_norm_kernel(const float* o, const float* z, int ldz, const float* w, float eps, float* out) {
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
  const float x = o[(int64_t(t) * M::kVHeads + gh) * M::kVDim + d];
  const float inv = rsqrtf(block_sum(x * x) / M::kVDim + eps);
  out[int64_t(t) * M::kVHeads * M::kVDim + h * M::kVDim + d] =
      x * inv * w[d] * sigmoidf(z[int64_t(t) * ldz + h * M::kVDim + d]);
}

// ---------------------------------------------------------------- sparse attention

__device__ __forceinline__ float rope_inv(int i) {
  return 1.f / powf(M::kRopeTheta, float(2 * i) / float(M::kRotaryDim));
}

// x [D] in shared memory, normalized: rotate its first kRotaryDim dims at position pos (thread d writes out[d]).
__device__ __forceinline__ float rope_at(const float* xs, int d, int pos) {
  constexpr int R = M::kRotaryDim, H = R / 2;
  if (d >= R) return xs[d];
  const int i = d % H;
  const float f = float(pos) * rope_inv(i);
  const float c = cosf(f), s = sinf(f);
  return d < H ? xs[d] * c - xs[d + H] * s : xs[d] * c + xs[d - H] * s;
}

// Block per (t, head), D threads.
__global__ void norm_rope_kernel(const float* x, int64_t ldx, int hstride, int H, int D, const float* w, int pos0,
                                 float eps, float* out) {
  __shared__ float xs[256];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float v = x[int64_t(t) * ldx + int64_t(h) * hstride + d];
  const float inv = rsqrtf(block_sum(v * v) / D + eps);
  xs[d] = v * inv * w[d];
  __syncthreads();
  out[(int64_t(t) * H + h) * D + d] = rope_at(xs, d, pos0 + t);
}

__global__ void kv_store_kernel(const float* k, const float* v, int ldv, int T, int pos0, __half* kc, __half* vc) {
  constexpr int W = M::kKvHeads * M::kHeadDim;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * W) return;
  const int64_t t = i / W, c = i % W;
  kc[(pos0 + t) * W + c] = __float2half_rn(k[i]);
  vc[(pos0 + t) * W + c] = __float2half_rn(v[t * ldv + c]);
}

__global__ void idx_raw_kernel(const float* k, int T, int pos0, float* raw) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kIdxDim) return;
  raw[int64_t(pos0) * M::kIdxDim + i] = k[i];
}

// Block per new group, kIdxDim threads.
__global__ void idx_pool_kernel(const float* raw, int g0, const float* w, float eps, float* pooled) {
  __shared__ float xs[M::kIdxDim];
  const int g = g0 + blockIdx.x, d = threadIdx.x;
  const float* r = raw + int64_t(g) * M::kGroup * M::kIdxDim + d;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < M::kGroup; i++) s += r[i * M::kIdxDim];
  const float m = s / M::kGroup;
  const float inv = rsqrtf(block_sum(m * m) / M::kIdxDim + eps);
  xs[d] = m * inv * w[d];
  __syncthreads();
  pooled[int64_t(g) * M::kIdxDim + d] = rope_at(xs, d, g * M::kGroup);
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
__global__ void __launch_bounds__(kSelThreads) qsa_select_kernel(const float* q, const float* pooled, int t0, int pos0,
                                                                 int32_t* sel, int32_t* nsel, float* ws,
                                                                 int64_t stride) {
  constexpr int S = M::kSelGroups, D = M::kIdxDim;
  const int t = t0 + blockIdx.x, p = pos0 + t, n = (p + 1) / M::kGroup;
  int32_t* out = sel + int64_t(t) * S;
  if (n <= S) {
    for (int g = threadIdx.x; g < n; g += kSelThreads) out[g] = g;
    if (threadIdx.x == 0) nsel[t] = n;
    return;
  }
  __shared__ float qs[M::kIdxHeads * D];
  for (int i = threadIdx.x; i < M::kIdxHeads * D; i += kSelThreads) qs[i] = q[int64_t(t) * M::kIdxHeads * D + i];
  __syncthreads();
  uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(blockIdx.x) * stride);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int g = warp; g < n; g += kSelThreads / 32) {
    const float4 k4 = *reinterpret_cast<const float4*>(pooled + int64_t(g) * D + lane * 4);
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

// Block per (t, KV head): warp w is query head kvh * 8 + w, lane holds 8 of its 256 dims.
__global__ void __launch_bounds__(256) qsa_attention_kernel(const float* q, const float* qg, int ldg, const __half* kc,
                                                            const __half* vc, const int32_t* sel, const int32_t* nsel,
                                                            int pos0, float* out) {
  constexpr int D = M::kHeadDim, W = M::kKvHeads * D, rep = M::kHeads / M::kKvHeads;
  const int t = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int h = kvh * rep + warp, p = pos0 + t, n = (p + 1) / M::kGroup;
  const float scale = rsqrtf(float(D));
  float qv[8], acc[8] = {};
  const float* qh = q + (int64_t(t) * M::kHeads + h) * D + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) qv[i] = qh[i];
  float m = -INFINITY, l = 0.f;
  auto cell = [&](int c) {
    const uint4 kr = *reinterpret_cast<const uint4*>(kc + int64_t(c) * W + kvh * D + lane * 8);
    const __half* kh = reinterpret_cast<const __half*>(&kr);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) dot += qv[i] * __half2float(kh[i]);
    const float sc = warp_sum(dot) * scale;
    const float mn = fmaxf(m, sc), corr = expf(m - mn), e = expf(sc - mn);
    l = l * corr + e;
    m = mn;
    const uint4 vr = *reinterpret_cast<const uint4*>(vc + int64_t(c) * W + kvh * D + lane * 8);
    const __half* vh = reinterpret_cast<const __half*>(&vr);
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = acc[i] * corr + e * __half2float(vh[i]);
  };
  const int ns = nsel[t];
  const int32_t* st = sel + int64_t(t) * M::kSelGroups;
  for (int i = 0; i < ns; i++) {
    const int g = st[i];
#pragma unroll
    for (int j = 0; j < M::kGroup; j++) cell(g * M::kGroup + j);
  }
  for (int c = n * M::kGroup; c <= p; c++) cell(c);
  const float* gt = qg + int64_t(t) * ldg + h * 2 * D + D + lane * 8;
  float* o = out + int64_t(t) * M::kHeads * D + h * D + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = acc[i] / l * sigmoidf(gt[i]);
}

// ---------------------------------------------------------------- MoE

// Block per token, one thread per expert.
__global__ void __launch_bounds__(M::kExperts) moe_route_kernel(const float* logits, int32_t* ids, float* w) {
  static_assert(M::kExperts == 256, "one thread per expert");
  const int t = blockIdx.x, e = threadIdx.x;
  const float x = logits[int64_t(t) * M::kExperts + e];
  __shared__ float red[8];
  __shared__ float bv[8];
  __shared__ int bi[8];
  float mx = x;
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (e % 32 == 0) red[e / 32] = mx;
  __syncthreads();
  mx = red[0];
  for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
  const float ex = expf(x - mx);
  const float prob = ex / block_sum(ex);
  float v = prob;
  float top[M::kExpertsUsed];
  int topi[M::kExpertsUsed];
  for (int k = 0; k < M::kExpertsUsed; k++) {
    float bvv = v;
    int bii = e;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bvv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bii, o);
      if (ov > bvv || (ov == bvv && oi < bii)) bvv = ov, bii = oi;
    }
    __syncthreads();
    if (e % 32 == 0) bv[e / 32] = bvv, bi[e / 32] = bii;
    __syncthreads();
    float best = bv[0];
    int besti = bi[0];
    for (int i = 1; i < 8; i++)
      if (bv[i] > best || (bv[i] == best && bi[i] < besti)) best = bv[i], besti = bi[i];
    top[k] = best, topi[k] = besti;
    if (e == besti) v = -INFINITY;
  }
  if (e == 0) {
    float s = 0.f;
    for (int k = 0; k < M::kExpertsUsed; k++) s += top[k];
    for (int k = 0; k < M::kExpertsUsed; k++) {
      ids[t * M::kExpertsUsed + k] = topi[k];
      w[t * M::kExpertsUsed + k] = top[k] / s;
    }
  }
}

__global__ void gather_q8_1_kernel(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq,
                                   float2* dds) {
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

__global__ void moe_combine_kernel(const float* y, const int32_t* slot, const float* w, const float* sh,
                                   const float* sg, int T, float* out) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kD) return;
  const int64_t t = i / kD, n = i % kD;
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < M::kExpertsUsed; j++)
    s += w[t * M::kExpertsUsed + j] * y[int64_t(slot[t * M::kExpertsUsed + j]) * kD + n];
  out[i] = s + sh[i] * sigmoidf(sg[t]);
}

}  // namespace

// ---------------------------------------------------------------- launchers

void rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, int wrows, float eps, float* out,
              cudaStream_t s) {
  if (rows == 0) return;
  rms_rows_kernel<<<rows, 256, 0, s>>>(x, ld, D, w, wrows, eps, out);
  Q27_CUDA(cudaGetLastError());
}

void iq4nl_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int n, int K, float* out, cudaStream_t s) {
  Q27_CHECK(K % 32 == 0, "iq4nl_rows: K a multiple of 32");
  if (n == 0) return;
  iq4nl_rows_kernel<<<blocks(int64_t(n) * (K / 32), 256), 256, 0, s>>>(src, row_bytes, ids, n, K, out);
  Q27_CUDA(cudaGetLastError());
}

void linear_bf16w(const float* x, int64_t ldx, const bf16* w, int T, int N, int K, float* y, cudaStream_t s) {
  if (T == 0) return;
  linear_kernel<bf16><<<dim3(blocks(N, 64), blocks(T, 64)), 256, 0, s>>>(x, ldx, w, T, N, K, y);
  Q27_CUDA(cudaGetLastError());
}

void linear_f32w(const float* x, int64_t ldx, const float* w, int T, int N, int K, float* y, cudaStream_t s) {
  if (T == 0) return;
  linear_kernel<float><<<dim3(blocks(N, 64), blocks(T, 64)), 256, 0, s>>>(x, ldx, w, T, N, K, y);
  Q27_CUDA(cudaGetLastError());
}

void hc_repeat(const float* x, int T, float* h, cudaStream_t s) {
  hc_repeat_kernel<<<blocks(int64_t(T) * kHD, 256), 256, 0, s>>>(x, T, h);
  Q27_CUDA(cudaGetLastError());
}

void hc_act(const float* lo, int ld, int T, float* a, cudaStream_t s) {
  hc_act_kernel<<<blocks(int64_t(T) * M::kHcRank, 256), 256, 0, s>>>(lo, ld, T, a);
  Q27_CUDA(cudaGetLastError());
}

void hc_mix(const float* xn, const float* gate, int T, float* mixed, cudaStream_t s) {
  hc_mix_kernel<<<blocks(int64_t(T) * kD, 256), 256, 0, s>>>(xn, gate, T, mixed);
  Q27_CUDA(cudaGetLastError());
}

void hc_combine(float* h, const float* y, const float* lo, int ld, int T, cudaStream_t s) {
  hc_combine_kernel<<<blocks(int64_t(T) * kHD, 256), 256, 0, s>>>(h, y, lo, ld, T);
  Q27_CUDA(cudaGetLastError());
}

void ple_rows(const int32_t* ids, int T, int32_t* prev, const PleIds& p, int32_t* rows, cudaStream_t s) {
  if (T == 0) return;
  ple_rows_kernel<<<blocks(T, 128), 128, 0, s>>>(ids, T, prev, p, rows);
  Q27_CUDA(cudaGetLastError());
  ple_prev_kernel<<<1, 1, 0, s>>>(ids, T, prev);
  Q27_CUDA(cudaGetLastError());
}

void ple_score(const float* key, const float* query, int T, float* score, cudaStream_t s) {
  ple_score_kernel<<<T * M::kHc, 256, 0, s>>>(key, query, T, score);
  Q27_CUDA(cudaGetLastError());
}

void ple_gate(const float* value, const float* score, int T, float* gated, cudaStream_t s) {
  ple_gate_kernel<<<blocks(int64_t(T) * kHD, 256), 256, 0, s>>>(value, score, T, gated);
  Q27_CUDA(cudaGetLastError());
}

void ple_out(float* h, const float* gated, const float* normed, float* hist, const float* w, int T, cudaStream_t s) {
  ple_out_kernel<<<blocks(int64_t(T) * kHD, 256), 256, 0, s>>>(h, gated, normed, hist, w, T);
  Q27_CUDA(cudaGetLastError());
  ple_hist_kernel<<<blocks(kHD, 256), 256, 0, s>>>(normed, hist, T);
  Q27_CUDA(cudaGetLastError());
}

void gdn_conv(const float* qkv, int ld, float* state, const float* w, int T, float* conv, cudaStream_t s) {
  gdn_conv_kernel<<<blocks(int64_t(T) * M::kConvDim, 256), 256, 0, s>>>(qkv, ld, state, w, T, conv);
  Q27_CUDA(cudaGetLastError());
  gdn_state_kernel<<<blocks(M::kConvDim, 256), 256, 0, s>>>(qkv, ld, state, T);
  Q27_CUDA(cudaGetLastError());
}

void gdn_split(const float* conv, const float* ba, int ld, const float* a, const float* dt, int T, float* q, float* k,
               float* v, float* g, float* beta, cudaStream_t s) {
  gdn_split_kernel<<<dim3(T, M::kKHeads + M::kVHeads), 256, 0, s>>>(conv, ba, ld, a, dt, q, k, v, g, beta);
  Q27_CUDA(cudaGetLastError());
}

void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, int T, float eps, float* out,
                  cudaStream_t s) {
  gdn_out_norm_kernel<<<dim3(T, M::kVHeads), M::kVDim, 0, s>>>(o, z, ldz, w, eps, out);
  Q27_CUDA(cudaGetLastError());
}

void norm_rope(const float* x, int64_t ldx, int hstride, int H, int D, const float* w, int T, int pos0, float eps,
               float* out, cudaStream_t s) {
  Q27_CHECK(D % 32 == 0 && D <= 256 && D >= M::kRotaryDim, "norm_rope: D");
  norm_rope_kernel<<<dim3(T, H), D, 0, s>>>(x, ldx, hstride, H, D, w, pos0, eps, out);
  Q27_CUDA(cudaGetLastError());
}

void kv_store(const float* k, const float* v, int ldv, int T, int pos0, __half* kc, __half* vc, cudaStream_t s) {
  kv_store_kernel<<<blocks(int64_t(T) * M::kKvHeads * M::kHeadDim, 256), 256, 0, s>>>(k, v, ldv, T, pos0, kc, vc);
  Q27_CUDA(cudaGetLastError());
}

void idx_store(const float* k, int T, int pos0, float* raw, const float* w, float eps, float* pooled,
               cudaStream_t s) {
  idx_raw_kernel<<<blocks(int64_t(T) * M::kIdxDim, 256), 256, 0, s>>>(k, T, pos0, raw);
  Q27_CUDA(cudaGetLastError());
  const int g0 = pos0 / M::kGroup, g1 = (pos0 + T) / M::kGroup;
  if (g1 > g0) {
    idx_pool_kernel<<<g1 - g0, M::kIdxDim, 0, s>>>(raw, g0, w, eps, pooled);
    Q27_CUDA(cudaGetLastError());
  }
}

namespace {
constexpr size_t kSelWsBytes = size_t(64) << 20;
}

size_t qsa_select_ws_bytes(int T, int L) {
  const size_t row = (size_t(L / M::kGroup) + 1) * 4;
  return std::max(row, std::min(size_t(T) * row, kSelWsBytes));
}

void qsa_select(const float* q, const float* pooled, int T, int pos0, int32_t* sel, int32_t* nsel, float* ws,
                cudaStream_t s) {
  if (T == 0) return;
  const int64_t stride = (pos0 + T) / M::kGroup + 1;  // floats per row (groups of the longest row, and one)
  const int rows = int(std::max<int64_t>(1, std::min<int64_t>(T, int64_t(kSelWsBytes) / (stride * 4))));
  for (int t0 = 0; t0 < T; t0 += rows) {
    const int n = std::min(rows, T - t0);
    qsa_select_kernel<<<n, kSelThreads, 0, s>>>(q, pooled, t0, pos0, sel, nsel, ws, stride);
    Q27_CUDA(cudaGetLastError());
  }
}

void qsa_attention(const float* q, const float* qg, int ldg, const __half* kc, const __half* vc, const int32_t* sel,
                   const int32_t* nsel, int T, int pos0, float* out, cudaStream_t s) {
  if (T == 0) return;
  qsa_attention_kernel<<<dim3(T, M::kKvHeads), 256, 0, s>>>(q, qg, ldg, kc, vc, sel, nsel, pos0, out);
  Q27_CUDA(cudaGetLastError());
}

void moe_route(const float* logits, int T, int32_t* ids, float* w, cudaStream_t s) {
  if (T == 0) return;
  moe_route_kernel<<<T, M::kExperts, 0, s>>>(logits, ids, w);
  Q27_CUDA(cudaGetLastError());
}

void gather_q8_1(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
                 cudaStream_t s) {
  if (n == 0) return;
  gather_q8_1_kernel<<<blocks(int64_t(n) * (K / 16 + K / 32), 256), 256, 0, s>>>(q, ds, map, n, K, dq, dds);
  Q27_CUDA(cudaGetLastError());
}

void moe_combine(const float* y, const int32_t* slot, const float* w, const float* sh, const float* sg, int T,
                 float* out, cudaStream_t s) {
  moe_combine_kernel<<<blocks(int64_t(T) * kD, 256), 256, 0, s>>>(y, slot, w, sh, sg, T, out);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::qw4

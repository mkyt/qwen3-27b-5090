// GGUF block weights (Phase G): the tiled layout and the skinny GEMM (decode and verify, M = 1..64 tokens) on
// q8_1 activations (q8_1.cuh).
//
// Layout (gg_tile): rows in groups of 16, and per group the tiles of 256 input values, one after the other:
// tile (group, chunk) = 16 units of U bytes, unit r the 256 values of row 16 group + r. A unit is the row's
// ggml blocks of those values with every value bit kept; some types are rearranged so that every field is
// word-aligned (kernels.h GgType): Q6_K / Q3_K get two zero bytes of padding, Q8_0 / IQ4_NL (blocks of 32) put
// the 8 blocks' f16 scales first and their codes after.
//
// Skinny GEMM: a warp owns 16 rows (the mma A operand), streams its tiles through a ring in shared memory and
// decodes, per k-step of 32, its lane's A fragment (rows g / g + 8, values 4t.. and 16 + 4t..) into int8 words:
// `mma.sync m16n8k32 s8` for the types with a scale per 32 values, the same words in two m16n8k16 for those with a
// scale per 16 (Q6_K, Q3_K). The int32 products start from 0 at every k-step and enter the fp32 accumulator as
// acc += (s_row * d_tok) * dot - m_row * S_tok (S = d * sum of the token's codes: a K-quant's minimum). A
// (row, token)'s arithmetic does not depend on M, and the K split depends only on (N, K), so a token's outputs are
// the same in every batch (speculative verify rows equal decode rows).
#include <cuda_fp16.h>

#include <algorithm>

#include "common.h"
#include "kernels.h"
#include "launch.cuh"
#include "q8_1.cuh"

namespace q27 {

bool gg_supported(int ggml_type) {
  switch (ggml_type) {
    case int(GgType::kQ3K): case int(GgType::kQ4K): case int(GgType::kQ5K): case int(GgType::kQ6K):
    case int(GgType::kQ8_0): case int(GgType::kIQ4NL): case int(GgType::kIQ4XS):
      return true;
  }
  return false;
}

int64_t gg_tiled_bytes(GgType t, int64_t N, int64_t K) { return N * (K / 256) * gg_unit_bytes(t); }

namespace {

constexpr int kChunk = 256;  // input values per unit
constexpr int kL2Chunks = 0;  // chunks per warp prefetched to L2 before the PDL wait (8 was 3-6% slower back to back)
constexpr int kStages = 3;
constexpr int kMaxM = 64;

// ---------------------------------------------------------------- tiling (load time)

__global__ void gg_tile_kernel(const uint8_t* src, GgType type, int rows, int chunks, int64_t src_row_bytes,
                               uint8_t* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // (row, chunk)
  if (i >= int64_t(rows) * chunks) return;
  const int row = int(i / chunks), c = int(i % chunks);
  const int U = gg_unit_bytes(type), S = gg_source_bytes(type);
  const uint8_t* s = src + row * src_row_bytes + int64_t(c) * S;
  uint8_t* d = dst + ((int64_t(row / 16) * chunks + c) * 16 + row % 16) * U;
  if (type == GgType::kQ8_0 || type == GgType::kIQ4NL) {
    const int bb = type == GgType::kQ8_0 ? 34 : 18, nq = bb - 2;
    for (int b = 0; b < 8; b++) {
      d[2 * b] = s[bb * b], d[2 * b + 1] = s[bb * b + 1];
      for (int j = 0; j < nq; j++) d[16 + nq * b + j] = s[bb * b + 2 + j];
    }
    return;
  }
  for (int j = 0; j < S; j++) d[j] = s[j];
  for (int j = S; j < U; j++) d[j] = 0;
}

// ---------------------------------------------------------------- decoders

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ float ldh(const uint8_t* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}

// A row's fragment for one k-step: values 4t..4t+3 (w0) and 16 + 4t.. (w1) of the 32, as int8; the scale of the
// first and second 16 (equal for the types with a scale per 32) and the minimum (K-quants; else 0).
struct Frag {
  uint32_t w0, w1;
  float s0, s1, m;
};

template <GgType kT>
constexpr bool kPer16 = kT == GgType::kQ6K || kT == GgType::kQ3K;
template <GgType kT>
constexpr bool kHasMin = kT == GgType::kQ4K || kT == GgType::kQ5K;

// get_scale_min_k4 of sub-block j (0..7) of the 12 packed bytes q.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
  if (j < 4) {
    sc = q[j] & 63, m = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// IQ4 codes: the table's values of the 4 low nibbles (x) and the 4 high nibbles (y) of q (llama.cpp's
// get_int_from_table_16).
__device__ __forceinline__ int2 iq4_lookup(uint32_t q) {
  constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;  // kvalues_iq4nl
  uint32_t tmp[2];
  const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t sh = 16 * i;
    const uint32_t lo = __byte_perm(t0, t1, q >> sh), hi = __byte_perm(t2, t3, q >> sh);
    tmp[i] = __byte_perm(lo, hi, sel >> sh);
  }
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

template <GgType kT>
__device__ __forceinline__ Frag decode(const uint8_t* unit, int u, int t) {
  Frag f;
  f.m = 0.f;
  if constexpr (kT == GgType::kQ4K || kT == GgType::kQ5K) {
    const int sh = 4 * (u & 1);
    const uint8_t* qs = unit + (kT == GgType::kQ4K ? 16 : 48) + 32 * (u >> 1);
    f.w0 = (ld32(qs + 4 * t) >> sh) & 0x0F0F0F0Fu;
    f.w1 = (ld32(qs + 16 + 4 * t) >> sh) & 0x0F0F0F0Fu;
    if constexpr (kT == GgType::kQ5K) {
      f.w0 |= ((ld32(unit + 16 + 4 * t) >> u) & 0x01010101u) << 4;
      f.w1 |= ((ld32(unit + 32 + 4 * t) >> u) & 0x01010101u) << 4;
    }
    int sc, m;
    scale_min_k4(u, unit + 4, sc, m);
    f.s0 = f.s1 = ldh(unit) * float(sc);
    f.m = ldh(unit + 2) * float(m);
  } else if constexpr (kT == GgType::kQ6K) {
    const int n = u >> 2, k = u & 3;
    const uint8_t* ql = unit + 64 * n + 32 * (k & 1);
    const uint8_t* qh = unit + 128 + 32 * n;
    const int shl = 4 * (k >> 1), shh = 2 * k;
    f.w0 = __vsub4(((ld32(ql + 4 * t) >> shl) & 0x0F0F0F0Fu) | (((ld32(qh + 4 * t) >> shh) & 0x03030303u) << 4),
                   0x20202020u);
    f.w1 = __vsub4(
        ((ld32(ql + 16 + 4 * t) >> shl) & 0x0F0F0F0Fu) | (((ld32(qh + 16 + 4 * t) >> shh) & 0x03030303u) << 4),
        0x20202020u);
    const float d = ldh(unit + 208);
    f.s0 = d * float(int8_t(unit[192 + 2 * u]));
    f.s1 = d * float(int8_t(unit[193 + 2 * u]));
  } else if constexpr (kT == GgType::kQ3K) {
    const int n = u >> 2, j = u & 3;
    const uint8_t* q = unit + 32 + 32 * n;
    const int hb = 4 * n + j;
    f.w0 = __vsub4(((ld32(q + 4 * t) >> (2 * j)) & 0x03030303u) | (((ld32(unit + 4 * t) >> hb) & 0x01010101u) << 2),
                   0x04040404u);
    f.w1 = __vsub4(
        ((ld32(q + 16 + 4 * t) >> (2 * j)) & 0x03030303u) | (((ld32(unit + 16 + 4 * t) >> hb) & 0x01010101u) << 2),
        0x04040404u);
    // the 16 6-bit scales (ggml's aux words), bytes 2u and 2u + 1
    const uint32_t a0 = ld32(unit + 96), a1 = ld32(unit + 100), tmp = ld32(unit + 104);
    constexpr uint32_t k1 = 0x03030303u, k2 = 0x0F0F0F0Fu;
    uint32_t aux;
    switch (u >> 1) {
      case 0: aux = (a0 & k2) | (((tmp >> 0) & k1) << 4); break;
      case 1: aux = (a1 & k2) | (((tmp >> 2) & k1) << 4); break;
      case 2: aux = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4); break;
      default: aux = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4); break;
    }
    const int b = 2 * (u & 1);
    const float d = ldh(unit + 108);
    f.s0 = d * float(int(int8_t(aux >> (8 * b))) - 32);
    f.s1 = d * float(int(int8_t(aux >> (8 * b + 8))) - 32);
  } else if constexpr (kT == GgType::kIQ4XS || kT == GgType::kIQ4NL) {
    const uint8_t* qs = unit + (kT == GgType::kIQ4XS ? 8 : 16) + 16 * u;
    const int2 v = iq4_lookup(ld32(qs + 4 * t));
    f.w0 = uint32_t(v.x), f.w1 = uint32_t(v.y);
    if constexpr (kT == GgType::kIQ4XS) {
      const int sh = *reinterpret_cast<const uint16_t*>(unit + 2);
      const int ls = ((unit[4 + u / 2] >> (4 * (u % 2))) & 0xF) | (((sh >> (2 * u)) & 3) << 4);
      f.s0 = f.s1 = ldh(unit) * float(ls - 32);
    } else {
      f.s0 = f.s1 = ldh(unit + 2 * u);
    }
  } else {  // Q8_0
    const uint8_t* qs = unit + 16 + 32 * u;
    f.w0 = ld32(qs + 4 * t), f.w1 = ld32(qs + 16 + 4 * t);
    f.s0 = f.s1 = ldh(unit + 2 * u);
  }
  return f;
}

__device__ __forceinline__ void mma_s8_k32(int* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %10, %10, %10};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
__device__ __forceinline__ void mma_s8_k16(int* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

__device__ __forceinline__ void cp_async16(uint32_t smem, const uint8_t* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

struct GgParams {
  int M, N, K, chunks, chunks_per_split, splits;
  const int8_t* a;    // [M][K]
  const float2* ds;   // [M][K / 32]
  const uint8_t* w;   // tiled
  const float* c;
  float beta;
  float* d;
  float* part;        // [splits][M][N] when splits > 1
};

// kG groups of 8 tokens (M <= 8 kG). Shared memory: the warps' weight rings, then the CTA's ring of activation
// chunks (every warp of the CTA takes the same chunks): per stage kMp tokens x 256 codes (rows kActRow bytes apart:
// the 8 tokens of a fragment hit distinct banks) and their 8 (d, S) pairs.
constexpr int kActRow = 256 + 16;
// Up to 16 tokens: 4 warps (64 rows) and 3 stages, two or more CTAs per SM. More tokens: the activation chunks take
// most of the shared memory, so the rings have 2 stages and a CTA of 8 warps (128 rows) shares them where that fits.
template <GgType kT, int kG>
constexpr int gg_stages() { return kG > 2 ? 2 : kStages; }
template <GgType kT, int kG, int kW>
constexpr int gg_smem_w() {
  return gg_stages<kT, kG>() * (kW * 16 * gg_unit_bytes(kT) + 8 * kG * (kActRow + 64));
}
template <GgType kT, int kG>
constexpr int gg_warps() { return kG > 2 && gg_smem_w<kT, kG, 8>() <= 99 * 1024 ? 8 : 4; }
template <GgType kT, int kG>
constexpr int gg_smem() { return gg_smem_w<kT, kG, gg_warps<kT, kG>()>(); }

template <GgType kT, int kG>
__global__ void __launch_bounds__(gg_warps<kT, kG>() * 32) gg_skinny_kernel(GgParams p) {
  constexpr int kWarps = gg_warps<kT, kG>();
  constexpr int U = gg_unit_bytes(kT);
  constexpr int kTile = 16 * U;  // bytes per warp and chunk (a multiple of 16)
  constexpr int kS = gg_stages<kT, kG>();
  constexpr int kMp = 8 * kG;
  constexpr int kActBytes = kMp * kActRow, kDsBytes = kMp * 64;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int group = blockIdx.x * kWarps + warp;  // 16-row group
  const int split = blockIdx.y;
  const int c0 = split * p.chunks_per_split, c1 = min(p.chunks, c0 + p.chunks_per_split);
  const int n = c1 - c0;
  const bool live = group * 16 < p.N;
  const uint8_t* wsrc = p.w + (int64_t(live ? group : 0) * p.chunks + c0) * kTile;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t ring = sbase + warp * kS * kTile;
  const uint32_t aring = sbase + kWarps * kS * kTile;           // kS x kActBytes
  const uint32_t dring = aring + kS * kActBytes;                // kS x kDsBytes
  const int kb = p.K / kQ8Block;  // ds per token
  auto issue_w = [&](int ch) {
    if (live && ch < n) {
      const uint8_t* s = wsrc + int64_t(ch) * kTile;
      const uint32_t dst = ring + (ch % kS) * kTile;
      for (int i = lane; i < kTile / 16; i += 32) cp_async16(dst + 16 * i, s + 16 * i);
    }
  };
  auto issue_a = [&](int ch) {
    if (ch < n) {
      const int c = c0 + ch;
      const uint32_t ad = aring + (ch % kS) * kActBytes, dd = dring + (ch % kS) * kDsBytes;
      for (int i = threadIdx.x; i < 16 * p.M; i += kWarps * 32) {  // 16 pieces of 16 codes per token
        const int tok = i / 16, piece = i % 16;
        cp_async16(ad + tok * kActRow + 16 * piece, reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * p.K +
                                                        int64_t(c) * kChunk + 16 * piece);
      }
      for (int i = threadIdx.x; i < 4 * p.M; i += kWarps * 32) {  // 4 pieces of 2 pairs per token
        const int tok = i / 4, piece = i % 4;
        cp_async16(dd + tok * 64 + 16 * piece,
                   reinterpret_cast<const uint8_t*>(p.ds + int64_t(tok) * kb + int64_t(c) * 8) + 16 * piece);
      }
    }
  };
#pragma unroll
  for (int i = 0; i < kS - 1; i++) {
    issue_w(i);
    cp_async_commit();
  }
  // While the previous kernels finish, pull this warp's next chunks into L2 (the ring holds kS - 1).
  if (live)
    for (int i = lane; i < min(n - (kS - 1), kL2Chunks) * (kTile / 128); i += 32)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(wsrc + int64_t(kS - 1) * kTile + int64_t(i) * 128));
  pdl_trigger();
  pdl_wait();  // (the activations come from the previous kernel)
#pragma unroll
  for (int i = 0; i < kS - 1; i++) {
    issue_a(i);
    cp_async_commit();
  }

  float acc[kG][4];
#pragma unroll
  for (int gi = 0; gi < kG; gi++) acc[gi][0] = acc[gi][1] = acc[gi][2] = acc[gi][3] = 0.f;

  for (int ch = 0; ch < n; ch++) {
    cp_async_wait<kS - 2>();
    __syncthreads();  // this chunk is in for every thread; the slot refilled below was read in the previous one
    issue_w(ch + kS - 1);
    issue_a(ch + kS - 1);
    cp_async_commit();
    const uint8_t* tile = smem + (warp * kS + ch % kS) * kTile;
    const uint8_t* r0 = tile + g * U;
    const uint8_t* r1 = tile + (g + 8) * U;
    const uint8_t* act = smem + kWarps * kS * kTile + (ch % kS) * kActBytes;
    const float2* dsc = reinterpret_cast<const float2*>(smem + kWarps * kS * kTile + kS * kActBytes + (ch % kS) * kDsBytes);
#pragma unroll 2
    for (int u = 0; u < kChunk / 32; u++) {
      const Frag f0 = decode<kT>(r0, u, t), f1 = decode<kT>(r1, u, t);
#pragma unroll
      for (int gi = 0; gi < kG; gi++) {
        if (8 * gi >= p.M) break;  // (uniform; tokens past M carry garbage into discarded outputs)
        const uint8_t* xb = act + (8 * gi + g) * kActRow + 32 * u + 4 * t;
        const uint32_t b[2] = {ld32(xb), ld32(xb + 16)};
        // this lane's tokens: 8 gi + 2t and + 1 (accumulators j = 0 / 2 and 1 / 3)
        const float2 da = dsc[(8 * gi + 2 * t) * 8 + u], db = dsc[(8 * gi + 2 * t + 1) * 8 + u];
        if constexpr (kPer16<kT>) {
          int lo[4], hi[4];
          mma_s8_k16(lo, f0.w0, f1.w0, b[0]);
          mma_s8_k16(hi, f0.w1, f1.w1, b[1]);
          acc[gi][0] = fmaf(f0.s1 * da.x, float(hi[0]), fmaf(f0.s0 * da.x, float(lo[0]), acc[gi][0]));
          acc[gi][1] = fmaf(f0.s1 * db.x, float(hi[1]), fmaf(f0.s0 * db.x, float(lo[1]), acc[gi][1]));
          acc[gi][2] = fmaf(f1.s1 * da.x, float(hi[2]), fmaf(f1.s0 * da.x, float(lo[2]), acc[gi][2]));
          acc[gi][3] = fmaf(f1.s1 * db.x, float(hi[3]), fmaf(f1.s0 * db.x, float(lo[3]), acc[gi][3]));
        } else {
          const uint32_t a[4] = {f0.w0, f1.w0, f0.w1, f1.w1};
          int c[4];
          mma_s8_k32(c, a, b);
          acc[gi][0] = fmaf(f0.s0 * da.x, float(c[0]), acc[gi][0]);
          acc[gi][1] = fmaf(f0.s0 * db.x, float(c[1]), acc[gi][1]);
          acc[gi][2] = fmaf(f1.s0 * da.x, float(c[2]), acc[gi][2]);
          acc[gi][3] = fmaf(f1.s0 * db.x, float(c[3]), acc[gi][3]);
          if constexpr (kHasMin<kT>) {
            acc[gi][0] = fmaf(-f0.m, da.y, acc[gi][0]);
            acc[gi][1] = fmaf(-f0.m, db.y, acc[gi][1]);
            acc[gi][2] = fmaf(-f1.m, da.y, acc[gi][2]);
            acc[gi][3] = fmaf(-f1.m, db.y, acc[gi][3]);
          }
        }
      }
    }
  }
  cp_async_wait<0>();
  if (!live) return;
  // acc: (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)
#pragma unroll
  for (int gi = 0; gi < kG; gi++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int row = group * 16 + g + 8 * (j / 2), tok = 8 * gi + 2 * t + j % 2;
      if (tok >= p.M) continue;
      const int64_t i = int64_t(tok) * p.N + row;
      if (p.splits > 1) {
        p.part[int64_t(split) * p.M * p.N + i] = acc[gi][j];
      } else {
        float v = acc[gi][j];
        if (p.c) v = fmaf(p.beta, p.c[i], v);
        p.d[i] = v;
      }
    }
}

// The splits' partials in split order, then + beta * c.
__global__ void gg_reduce_kernel(GgParams p) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n = int64_t(p.M) * p.N;
  if (i >= n) return;
  float v = 0.f;
  for (int s = 0; s < p.splits; s++) v += __ldcg(p.part + s * n + i);
  if (p.c) v = fmaf(p.beta, p.c[i], v);
  p.d[i] = v;
}

template <GgType kT, int kG>
void launch_g(const GgParams& p, dim3 grid, cudaStream_t s) {
  constexpr int smem = gg_smem<kT, kG>();
  static_assert(smem <= 99 * 1024, "gg_skinny_kernel: shared memory");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_skinny_kernel<kT, kG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)set;
  const dim3 g(unsigned((p.N / 16 + gg_warps<kT, kG>() - 1) / gg_warps<kT, kG>()), grid.y);
  launch_pdl(gg_skinny_kernel<kT, kG>, g, dim3(gg_warps<kT, kG>() * 32), smem, s, p);
}

template <GgType kT>
void launch_type(const GgParams& p, dim3 grid, cudaStream_t s) {
  const int groups = (p.M + 7) / 8;
  switch (groups) {
#define Q27_GG_CASE(G) \
  case G: launch_g<kT, G>(p, grid, s); break;
    Q27_GG_CASE(1) Q27_GG_CASE(2) Q27_GG_CASE(3) Q27_GG_CASE(4) Q27_GG_CASE(5) Q27_GG_CASE(6) Q27_GG_CASE(7)
    Q27_GG_CASE(8)
#undef Q27_GG_CASE
  }
}

}  // namespace

void gg_tile(const uint8_t* src, GgType type, int rows, int K, int64_t src_row_bytes, uint8_t* dst, cudaStream_t s) {
  Q27_CHECK(rows % 16 == 0 && K % kChunk == 0, "gg_tile: rows must be a multiple of 16, K of 256");
  const int chunks = K / kChunk;
  const int64_t n = int64_t(rows) * chunks;
  gg_tile_kernel<<<unsigned((n + 255) / 256), 256, 0, s>>>(src, type, rows, chunks, src_row_bytes, dst);
  Q27_CUDA(cudaGetLastError());
}

int gg_splits(int N, int K) {
  const int tiles = (N + 63) / 64, chunks = K / kChunk;  // (64 rows: the CTAs of up to 16 tokens)
  int splits = std::clamp((680 + tiles - 1) / tiles, 1, chunks);
  const int per = (chunks + splits - 1) / splits;
  return (chunks + per - 1) / per;
}

void skinny_gg(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
               float beta, float* d, void* ws, size_t ws_bytes, cudaStream_t s) {
  if (M == 0) return;
  Q27_CHECK(M <= kMaxM && N % 16 == 0 && K % kChunk == 0, "skinny_gg: M <= 64, N a multiple of 16, K of 256");
  GgParams p{};
  p.M = M, p.N = N, p.K = K, p.chunks = K / kChunk;
  p.splits = gg_splits(N, K);
  p.chunks_per_split = (p.chunks + p.splits - 1) / p.splits;
  p.a = a, p.ds = ds, p.w = w, p.c = c, p.beta = beta, p.d = d;
  p.part = static_cast<float*>(ws);
  Q27_CHECK(p.splits == 1 || size_t(p.splits) * M * N * sizeof(float) <= ws_bytes, "skinny_gg: workspace too small");
  const dim3 grid(1, p.splits);  // (x: per kG, launch_g)
  switch (type) {
    case GgType::kQ3K: launch_type<GgType::kQ3K>(p, grid, s); break;
    case GgType::kQ4K: launch_type<GgType::kQ4K>(p, grid, s); break;
    case GgType::kQ5K: launch_type<GgType::kQ5K>(p, grid, s); break;
    case GgType::kQ6K: launch_type<GgType::kQ6K>(p, grid, s); break;
    case GgType::kQ8_0: launch_type<GgType::kQ8_0>(p, grid, s); break;
    case GgType::kIQ4NL: launch_type<GgType::kIQ4NL>(p, grid, s); break;
    case GgType::kIQ4XS: launch_type<GgType::kIQ4XS>(p, grid, s); break;
  }
  Q27_CUDA(cudaGetLastError());
  if (p.splits > 1) {
    const int64_t n = int64_t(M) * N;
    launch_pdl(gg_reduce_kernel, dim3(unsigned((n + 255) / 256)), dim3(256), 0, s, p);
    Q27_CUDA(cudaGetLastError());
  }
}

}  // namespace q27

// GGUF block weights (Phase G): the tiled layout and the skinny GEMM (decode and verify, M = 1..64 tokens) on
// q8_1 activations (q8_1.cuh).
//
// Layout (gg_tile): rows in groups of 16, and per group the tiles of 256 input values, one after the other:
// tile (group, chunk) = 16 units of U bytes, unit r the 256 values of row 16 group + r. A unit is the row's
// ggml blocks of those values with every value bit kept; some types are rearranged so that every field is
// word-aligned (kernels.h GgType): Q6_K / Q3_K get two zero bytes of padding, Q8_0 / IQ4_NL (blocks of 32) put
// the 8 blocks' f16 scales first and their codes after.
//
// Skinny GEMM (3..64 tokens; 1..2: gg_vec_kernel, the same outputs): a warp owns 16 rows (the mma A operand), streams its tiles through a ring in shared memory and
// decodes, per k-step of 32, its lane's A fragment (rows g / g + 8, values 4t.. and 16 + 4t..) into int8 words:
// `mma.sync m16n8k32 s8` for the types with a scale per 32 values, the same words in two m16n8k16 for those with a
// scale per 16 (Q6_K, Q3_K). The int32 products start from 0 at every k-step and enter the fp32 accumulator as
// acc += (s_row * d_tok) * dot - m_row * S_tok (S = d * sum of the token's codes: a K-quant's minimum). A
// (row, token)'s arithmetic does not depend on M, and the K split depends only on (N, K), so a token's outputs are
// the same in every batch (speculative verify rows equal decode rows).
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>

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
// Up to 8 tokens: 4 warps (64 rows) and 3 stages, two or more CTAs per SM. More tokens: the activation chunks take
// more of the shared memory, so the rings have 2 stages and a CTA of 8 warps (128 rows) shares them where that fits
// (16 tokens: 13.0 -> 12.6 ms over the model's GEMMs). The k-steps of a chunk are unrolled (the decoders' scale
// fields and shifts become constants: 11.5 -> 11.3 ms at 1 token, 14.0 -> 13.0 at 16).
template <GgType kT, int kG>
constexpr int gg_stages() { return kG > 1 ? 2 : kStages; }
template <GgType kT, int kG, int kW>
constexpr int gg_smem_w() {
  return gg_stages<kT, kG>() * (kW * 16 * gg_unit_bytes(kT) + 8 * kG * (kActRow + 64));
}
template <GgType kT, int kG>
constexpr int gg_warps() { return kG > 1 && gg_smem_w<kT, kG, 8>() <= 99 * 1024 ? 8 : 4; }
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
#pragma unroll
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

// ---------------------------------------------------------------- few-token GEMV (decode, M = 1..kVecMax)
//
// One lane per row (a warp: 32 rows, two 16-row groups), dp4a on the row's 32 values per sub-block. A lane holds its
// row's unit of the next chunk in registers while it works on this one (no shared memory for the weights: the
// occupancy is set by the registers). The CTA's activations for its K range are staged in shared memory once
// (every lane reads the same words: broadcasts). The int32 dot of a sub-block is the mma's, and the fp32 updates
// are skinny's in the same order (sub-blocks in K order within the split, the same K split and reduce), so the
// outputs are skinny's bit for bit: a token's outputs still do not depend on M.
constexpr int kVecMax = 2;
constexpr int kVecWarps = 2;

// A row's sub-block u from its unit in registers (w: the unit's words): the 32 codes as int8 words in K order and
// skinny's scales (decode<kT>: s0 / s1 for the two 16s, m the minimum).
struct RowFrag {
  uint32_t q[8];
  float s0, s1, m;
};
template <int U>
__device__ __forceinline__ uint32_t wb(const uint32_t (&w)[U / 4], int off) {  // byte off
  return (w[off >> 2] >> (8 * (off & 3))) & 0xFFu;
}
template <int U>
__device__ __forceinline__ float wh(const uint32_t (&w)[U / 4], int off) {  // f16 at even off
  return __half2float(__ushort_as_half(uint16_t(w[off >> 2] >> (16 * ((off >> 1) & 1)))));
}
template <GgType kT>
__device__ __forceinline__ RowFrag decode_row(const uint32_t (&w)[gg_unit_bytes(kT) / 4], int u) {
  constexpr int U = gg_unit_bytes(kT);
  RowFrag f;
  f.m = 0.f;
  if constexpr (kT == GgType::kQ4K || kT == GgType::kQ5K) {
    const int sh = 4 * (u & 1);
    const int qs = (kT == GgType::kQ4K ? 16 : 48) + 32 * (u >> 1);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      f.q[t] = (w[(qs + 4 * t) / 4] >> sh) & 0x0F0F0F0Fu;
      f.q[4 + t] = (w[(qs + 16 + 4 * t) / 4] >> sh) & 0x0F0F0F0Fu;
      if constexpr (kT == GgType::kQ5K) {
        f.q[t] |= ((w[(16 + 4 * t) / 4] >> u) & 0x01010101u) << 4;
        f.q[4 + t] |= ((w[(32 + 4 * t) / 4] >> u) & 0x01010101u) << 4;
      }
    }
    int sc, m;
    if (u < 4) {
      sc = int(wb<U>(w, 4 + u)) & 63, m = int(wb<U>(w, 8 + u)) & 63;
    } else {
      sc = (int(wb<U>(w, 8 + u)) & 0xF) | ((int(wb<U>(w, u)) >> 6) << 4);
      m = (int(wb<U>(w, 8 + u)) >> 4) | ((int(wb<U>(w, 4 + u)) >> 6) << 4);
    }
    f.s0 = f.s1 = wh<U>(w, 0) * float(sc);
    f.m = wh<U>(w, 2) * float(m);
  } else if constexpr (kT == GgType::kQ6K) {
    const int n = u >> 2, k = u & 3;
    const int ql = 64 * n + 32 * (k & 1), qh = 128 + 32 * n;
    const int shl = 4 * (k >> 1), shh = 2 * k;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      f.q[t] = __vsub4(((w[(ql + 4 * t) / 4] >> shl) & 0x0F0F0F0Fu) | (((w[(qh + 4 * t) / 4] >> shh) & 0x03030303u) << 4),
                       0x20202020u);
      f.q[4 + t] = __vsub4(
          ((w[(ql + 16 + 4 * t) / 4] >> shl) & 0x0F0F0F0Fu) | (((w[(qh + 16 + 4 * t) / 4] >> shh) & 0x03030303u) << 4),
          0x20202020u);
    }
    const float d = wh<U>(w, 208);
    f.s0 = d * float(int8_t(wb<U>(w, 192 + 2 * u)));
    f.s1 = d * float(int8_t(wb<U>(w, 193 + 2 * u)));
  } else if constexpr (kT == GgType::kQ3K) {
    const int n = u >> 2, j = u & 3;
    const int q = 32 + 32 * n, hb = 4 * n + j;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      f.q[t] = __vsub4(((w[(q + 4 * t) / 4] >> (2 * j)) & 0x03030303u) | (((w[t] >> hb) & 0x01010101u) << 2), 0x04040404u);
      f.q[4 + t] = __vsub4(
          ((w[(q + 16 + 4 * t) / 4] >> (2 * j)) & 0x03030303u) | (((w[4 + t] >> hb) & 0x01010101u) << 2), 0x04040404u);
    }
    const uint32_t a0 = w[24], a1 = w[25], tmp = w[26];
    constexpr uint32_t k1 = 0x03030303u, k2 = 0x0F0F0F0Fu;
    uint32_t aux;
    switch (u >> 1) {
      case 0: aux = (a0 & k2) | (((tmp >> 0) & k1) << 4); break;
      case 1: aux = (a1 & k2) | (((tmp >> 2) & k1) << 4); break;
      case 2: aux = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4); break;
      default: aux = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4); break;
    }
    const int b = 2 * (u & 1);
    const float d = wh<U>(w, 108);
    f.s0 = d * float(int(int8_t(aux >> (8 * b))) - 32);
    f.s1 = d * float(int(int8_t(aux >> (8 * b + 8))) - 32);
  } else if constexpr (kT == GgType::kIQ4XS || kT == GgType::kIQ4NL) {
    const int qs = (kT == GgType::kIQ4XS ? 8 : 16) + 16 * u;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int2 v = iq4_lookup(w[(qs + 4 * t) / 4]);
      f.q[t] = uint32_t(v.x), f.q[4 + t] = uint32_t(v.y);
    }
    if constexpr (kT == GgType::kIQ4XS) {
      const int sh = int(w[0] >> 16);
      const int ls = ((int(wb<U>(w, 4 + u / 2)) >> (4 * (u % 2))) & 0xF) | (((sh >> (2 * u)) & 3) << 4);
      f.s0 = f.s1 = wh<U>(w, 0) * float(ls - 32);
    } else {
      f.s0 = f.s1 = wh<U>(w, 2 * u);
    }
  } else {  // Q8_0
    const int qs = 16 + 32 * u;
#pragma unroll
    for (int i = 0; i < 8; i++) f.q[i] = w[qs / 4 + i];
    f.s0 = f.s1 = wh<U>(w, 2 * u);
  }
  return f;
}

template <GgType kT>
__device__ __forceinline__ void load_unit(uint32_t (&w)[gg_unit_bytes(kT) / 4], const uint8_t* p) {
  constexpr int U = gg_unit_bytes(kT);
  if constexpr (U % 16 == 0) {
#pragma unroll
    for (int i = 0; i < U / 16; i++) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p) + i);
      w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
    }
  } else if constexpr (U % 8 == 0) {
#pragma unroll
    for (int i = 0; i < U / 8; i++) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(p) + i);
      w[2 * i] = v.x, w[2 * i + 1] = v.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < U / 4; i++) w[i] = __ldg(reinterpret_cast<const uint32_t*>(p) + i);
  }
}

__device__ __forceinline__ int dp4a(uint32_t a, uint32_t b, int c) { return __dp4a(int(a), int(b), c); }

// A lane's row unit from shared memory (the widest conflict-free load for U: rows U bytes apart).
template <GgType kT>
__device__ __forceinline__ void lds_unit(uint32_t (&w)[gg_unit_bytes(kT) / 4], const uint8_t* p) {
  constexpr int U = gg_unit_bytes(kT);
  if constexpr (U % 16 == 0) {
#pragma unroll
    for (int i = 0; i < U / 16; i++) {
      const uint4 v = reinterpret_cast<const uint4*>(p)[i];
      w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
    }
  } else if constexpr (U % 8 == 0) {
#pragma unroll
    for (int i = 0; i < U / 8; i++) {
      const uint2 v = reinterpret_cast<const uint2*>(p)[i];
      w[2 * i] = v.x, w[2 * i + 1] = v.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < U / 4; i++) w[i] = reinterpret_cast<const uint32_t*>(p)[i];
  }
}

constexpr int kVecStages = 3;

// Grid (P, splits): a warp owns pairs of 16-row groups (32 rows, a row per lane) k = its index, + P kVecWarps, ...
// and streams their tiles for the split's chunks, one task after another, through its own ring (kVecStages slots of
// the two tiles); no barrier after the start. Shared memory: the K range's activations [kM][n * 256] codes and
// [kM][n * 8] (d, S) pairs, staged once, then the warps' rings.
template <GgType kT, int kM>
__global__ void __launch_bounds__(kVecWarps * 32) gg_vec_kernel(GgParams p) {
  constexpr int U = gg_unit_bytes(kT);
  constexpr int kSlot = 32 * U;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int split = blockIdx.y;
  const int c0 = split * p.chunks_per_split, c1 = min(p.chunks, c0 + p.chunks_per_split);
  const int n = c1 - c0;
  const int pairs = p.N / 32, wg = blockIdx.x * kVecWarps + warp, stride = gridDim.x * kVecWarps;
  const int tasks = wg < pairs ? (pairs - wg + stride - 1) / stride : 0;
  const int steps = tasks * n;
  const int codes = n * kChunk;
  const int act_bytes = (kM * codes + kM * n * 64 + 15) / 16 * 16;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t ring = sbase + act_bytes + warp * kVecStages * kSlot;
  auto issue = [&](int s) {
    if (s < steps) {
      const int k = wg + (s / n) * stride, c = c0 + s % n;
      const uint8_t* t0 = p.w + (int64_t(2 * k) * p.chunks + c) * (16 * U);
      const uint8_t* t1 = t0 + int64_t(p.chunks) * (16 * U);
      const uint32_t dst = ring + (s % kVecStages) * kSlot;
      for (int i = lane; i < 2 * U; i += 32)  // 2 tiles of U 16-byte pieces
        cp_async16(dst + 16 * i, (i < U ? t0 : t1 - 16 * U) + 16 * i);
    }
  };
#pragma unroll
  for (int i = 0; i < kVecStages - 1; i++) {
    issue(i);
    cp_async_commit();
  }
  pdl_trigger();
  pdl_wait();
  const int kb = p.K / kQ8Block;
  for (int i = threadIdx.x; i < kM * (codes / 16); i += kVecWarps * 32) {
    const int tok = i / (codes / 16), piece = i % (codes / 16);
    cp_async16(sbase + tok * codes + 16 * piece,
               reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * p.K + int64_t(c0) * kChunk + 16 * piece);
  }
  for (int i = threadIdx.x; i < kM * (n * 4); i += kVecWarps * 32) {  // 4 pieces of 2 pairs per token-chunk
    const int tok = i / (n * 4), piece = i % (n * 4);
    cp_async16(sbase + kM * codes + tok * n * 64 + 16 * piece,
               reinterpret_cast<const uint8_t*>(p.ds + int64_t(tok) * kb + int64_t(c0) * 8) + 16 * piece);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  const uint8_t* act = smem;
  const float2* dsc = reinterpret_cast<const float2*>(smem + kM * codes);
  const uint8_t* mine = smem + act_bytes + warp * kVecStages * kSlot + (lane / 16) * 16 * U + (lane % 16) * U;
  float acc[kM];
#pragma unroll
  for (int i = 0; i < kM; i++) acc[i] = 0.f;
  for (int s = 0; s < steps; s++) {
    cp_async_wait<kVecStages - 2>();
    __syncwarp();  // step s is in for the warp; the slot refilled below was read in step s - 1
    issue(s + kVecStages - 1);
    cp_async_commit();
    uint32_t w[U / 4];
    lds_unit<kT>(w, mine + (s % kVecStages) * kSlot);
    const int ch = s % n;
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const RowFrag f = decode_row<kT>(w, u);
#pragma unroll
      for (int tk = 0; tk < kM; tk++) {
        const uint4* xa = reinterpret_cast<const uint4*>(act + tk * codes + ch * kChunk + 32 * u);
        const uint4 x0 = xa[0], x1 = xa[1];
        const float2 da = dsc[tk * n * 8 + ch * 8 + u];
        if constexpr (kPer16<kT>) {
          int lo = 0, hi = 0;
          lo = dp4a(f.q[0], x0.x, lo), lo = dp4a(f.q[1], x0.y, lo), lo = dp4a(f.q[2], x0.z, lo), lo = dp4a(f.q[3], x0.w, lo);
          hi = dp4a(f.q[4], x1.x, hi), hi = dp4a(f.q[5], x1.y, hi), hi = dp4a(f.q[6], x1.z, hi), hi = dp4a(f.q[7], x1.w, hi);
          acc[tk] = fmaf(f.s1 * da.x, float(hi), fmaf(f.s0 * da.x, float(lo), acc[tk]));
        } else {
          int c = 0;
          c = dp4a(f.q[0], x0.x, c), c = dp4a(f.q[1], x0.y, c), c = dp4a(f.q[2], x0.z, c), c = dp4a(f.q[3], x0.w, c);
          c = dp4a(f.q[4], x1.x, c), c = dp4a(f.q[5], x1.y, c), c = dp4a(f.q[6], x1.z, c), c = dp4a(f.q[7], x1.w, c);
          acc[tk] = fmaf(f.s0 * da.x, float(c), acc[tk]);
          if constexpr (kHasMin<kT>) acc[tk] = fmaf(-f.m, da.y, acc[tk]);
        }
      }
    }
    if (ch == n - 1) {
      const int k = wg + (s / n) * stride, row = 32 * k + lane;
#pragma unroll
      for (int tk = 0; tk < kM; tk++) {
        if (tk >= p.M) break;
        const int64_t i = int64_t(tk) * p.N + row;
        if (p.splits > 1) {
          p.part[int64_t(split) * p.M * p.N + i] = acc[tk];
        } else {
          float v = acc[tk];
          if (p.c) v = fmaf(p.beta, p.c[i], v);
          p.d[i] = v;
        }
      }
#pragma unroll
      for (int tk = 0; tk < kM; tk++) acc[tk] = 0.f;
    }
  }
  cp_async_wait<0>();
}

template <GgType kT, int kM>
bool launch_vec(const GgParams& p, cudaStream_t s) {
  constexpr int U = gg_unit_bytes(kT);
  if (p.N % 32) return false;
  const int n = p.chunks_per_split;
  const int act = (kM * n * (kChunk + 64) + 15) / 16 * 16;
  const int smem = act + kVecWarps * kVecStages * 32 * U;
  if (smem > 99 * 1024) return false;
  static bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_vec_kernel<kT, kM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    return true;
  }();
  (void)set;
  const int pairs = p.N / 32;
  const int P = (pairs + kVecWarps - 1) / kVecWarps;  // a task per warp
  launch_pdl(gg_vec_kernel<kT, kM>, dim3(unsigned(P), unsigned(p.splits)), dim3(kVecWarps * 32), smem, s, p);
  return true;
}

template <GgType kT>
bool launch_vec_type(const GgParams& p, cudaStream_t s) {
  switch (p.M) {
#define Q27_GV_CASE(M) \
  case M: return launch_vec<kT, M>(p, s);
    Q27_GV_CASE(1) Q27_GV_CASE(2)
#undef Q27_GV_CASE
  }
  return false;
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

// ---------------------------------------------------------------- dequantization (load time)

// One thread per (row, chunk of 256) of GGUF rows as in the file (src may be mapped host memory): the chunk's
// blocks are rearranged into a unit (gg_tile's) in local memory, then decoded: s * q - m as ggml dequantizes, as
// BF16 (out may be mapped host memory too).
template <GgType kT>
__global__ void gg_dequant_kernel(const uint8_t* src, int rows, int chunks, int64_t src_row_bytes, bf16* out) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(rows) * chunks) return;
  const int row = int(i / chunks), c = int(i % chunks);
  constexpr int U = gg_unit_bytes(kT), S = gg_source_bytes(kT);
  uint32_t words[U / 4];
  uint8_t* d = reinterpret_cast<uint8_t*>(words);
  const uint8_t* sp = src + row * src_row_bytes + int64_t(c) * S;
  if constexpr (kT == GgType::kQ8_0 || kT == GgType::kIQ4NL) {
    constexpr int bb = kT == GgType::kQ8_0 ? 34 : 18, nq = bb - 2;
    for (int b = 0; b < 8; b++) {
      d[2 * b] = sp[bb * b], d[2 * b + 1] = sp[bb * b + 1];
      for (int j = 0; j < nq; j++) d[16 + nq * b + j] = sp[bb * b + 2 + j];
    }
  } else {
    for (int j = 0; j < S; j++) d[j] = sp[j];
    for (int j = S; j < U; j++) d[j] = 0;
  }
  bf16* o = out + int64_t(row) * chunks * kChunk + c * kChunk;
  for (int u = 0; u < 8; u++)
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const Frag f = decode<kT>(d, u, t);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int q0 = int(int8_t(f.w0 >> (8 * j))), q1 = int(int8_t(f.w1 >> (8 * j)));
        o[32 * u + 4 * t + j] = __float2bfloat16(f.s0 * float(q0) - f.m);
        o[32 * u + 16 + 4 * t + j] = __float2bfloat16(f.s1 * float(q1) - f.m);
      }
    }
}

// ---------------------------------------------------------------- many-token GEMM (prefill)
//
// A CTA owns 128 rows (8 groups of 16) x 128 tokens: 8 warps, 4 along the rows (32 each: two m16 tiles) x 2 along the
// tokens (64 each: eight n8 tiles). The weights move a chunk (256 values) at a time through 2 slots of shared memory:
// the next chunk is fetched when this one starts, a whole chunk ahead. The activations move in stages of kAK values
// (128, or 64 for the widest units) through a ring of kAS: per stage 128 tokens x kAK codes (16-byte pieces
// XOR-swizzled by token so that ldmatrix is conflict-free) and their (d, S) pairs [sub-block][token] (the 2 tokens of
// a lane are one 16-byte load). When a chunk starts, the CTA decodes its rows' scales once into a table (rows g and
// g + 8 of a group side by side). Per k-step a warp decodes its 4 rows' codes (decode<kT>, as skinny), and runs them
// against its 8 token tiles, software-pipelined by pairs of tiles (the products of one pair, then the epilogue of the
// one before). A (row, token)'s arithmetic is that of skinny_gg without a K split, in K order (independent of M and of
// the tile).
// Speed (M = 2048, 400 W): 250-290 TOPS for the 4- and 5-bit types (Q6_K ~190), a quarter of the s8 peak. The
// limit is the instructions per mma: every k-step's int32 products need, per output, a conversion, the product of
// the two scales and an FMA (and another FMA for a K-quant's minimum): ~24 instructions per m16n8k32, at ~50% issue.
// (Copies alone: ~680 TOPS; the same kernel without copies: 320-370.)
constexpr int kMRows = 128, kMToks = 128;
constexpr int kWM = 2;                    // warps along the tokens (4 along the rows)
constexpr int kMWarps = 4 * kWM;
constexpr int kWT = kMToks / kWM, kNT = kWT / 8;  // a warp's tokens and n8 tiles
template <GgType kT>
constexpr int gm_wbytes() { return 2 * kMRows * gg_unit_bytes(kT); }
constexpr int gm_abytes(int ak) { return kMToks * ak + (ak / 32) * kMToks * 8; }
constexpr int kSmemMax = 99 * 1024;
constexpr int kScaleBytes = kMRows * 8 * 8;  // the chunk's (row, sub-block) scales: float2 each
template <GgType kT>
constexpr int gm_ak() { return gm_wbytes<kT>() + kScaleBytes + 2 * gm_abytes(128) <= kSmemMax ? 128 : 64; }
template <GgType kT>
constexpr int gm_as() {
  return gm_wbytes<kT>() + kScaleBytes + 3 * gm_abytes(gm_ak<kT>()) <= kSmemMax ? 3 : 2;
}
template <GgType kT>
constexpr int gm_smem() { return gm_wbytes<kT>() + kScaleBytes + gm_as<kT>() * gm_abytes(gm_ak<kT>()); }

__device__ __forceinline__ void cp_async8(uint32_t smem, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem), "l"(g));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// 16-byte piece p of token row r in a stage of kAK codes per row.
template <int kAK>
__device__ __forceinline__ int gm_swz(int r, int p) {
  return kAK == 128 ? p ^ (r & 7) : p ^ ((r >> 1) & 3);
}

template <GgType kT>
__global__ void __launch_bounds__(kMWarps * 32, 1) gg_many_kernel(GgParams p) {
  constexpr int U = gg_unit_bytes(kT);
  constexpr int kWSlot = kMRows * U;
  constexpr int kAK = gm_ak<kT>(), kAS = gm_as<kT>(), kR = kChunk / kAK, kSub = kAK / 32;
  constexpr int kAStage = gm_abytes(kAK), kCodes = kMToks * kAK;
  static_assert(kAS - 1 <= kR, "gg_many_kernel: the weight slot is refilled a chunk ahead");
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int wn = warp % 4, wm = warp / 4;
  const int group0 = blockIdx.x * (kMRows / 16), m0 = blockIdx.y * kMToks;
  const int chunks = p.chunks, kb = p.K / kQ8Block;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t aring = sbase + 2 * kWSlot + kScaleBytes;
  // scale table: entry ((u * 8 + group) * 8 + r % 8) * 2 + r / 8 for row r of a group: rows g and g + 8 are one
  // 16-byte load. (s, m) for the types with a scale per 32, (s0, s1) for those with one per 16.
  float2* stab = reinterpret_cast<float2*>(smem + 2 * kWSlot);
  auto issue_w = [&](int c) {
    if (c >= chunks) return;
    const uint32_t dst = sbase + (c % 2) * kWSlot;
    for (int i = threadIdx.x; i < 8 * U; i += kMWarps * 32) {  // 8 groups x 16 U bytes
      const int gi = i / U, piece = i % U;
      if ((group0 + gi) * 16 >= p.N) continue;
      cp_async16(dst + gi * 16 * U + 16 * piece, p.w + (int64_t(group0 + gi) * chunks + c) * 16 * U + 16 * piece);
    }
  };
  auto issue_a = [&](int h) {
    if (h >= chunks * kR) return;
    const int64_t k0 = int64_t(h) * kAK;
    const uint32_t dst = aring + (h % kAS) * kAStage;
    for (int i = threadIdx.x; i < kMToks * (kAK / 16); i += kMWarps * 32) {
      const int r = i / (kAK / 16), piece = i % (kAK / 16);
      const int tok = min(m0 + r, p.M - 1);  // (rows past M: copies of the last token, outputs discarded)
      cp_async16(dst + r * kAK + 16 * gm_swz<kAK>(r, piece),
                 reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * p.K + k0 + 16 * piece);
    }
    for (int i = threadIdx.x; i < kMToks * kSub; i += kMWarps * 32) {
      const int r = i / kSub, j = i % kSub;
      const int tok = min(m0 + r, p.M - 1);
      cp_async8(dst + kCodes + (j * kMToks + r) * 8, p.ds + int64_t(tok) * kb + k0 / 32 + j);
    }
  };

  issue_w(0);
  pdl_trigger();
  pdl_wait();
  issue_a(0);
  cp_async_commit();
#pragma unroll
  for (int i = 1; i < kAS - 1; i++) {
    issue_a(i);
    cp_async_commit();
  }

  float acc[2][kNT][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < kNT; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

  const int H = chunks * kR;
  for (int h = 0; h < H; h++) {
    cp_async_wait<kAS - 2>();
    __syncthreads();
    if (h % kR == 0) issue_w(h / kR + 1);
    issue_a(h + kAS - 1);
    cp_async_commit();
    const uint8_t* wt = smem + ((h / kR) % 2) * kWSlot + (2 * wn) * 16 * U;
    const uint32_t ast = aring + (h % kAS) * kAStage;
    const uint8_t* dsp = smem + 2 * kWSlot + kScaleBytes + (h % kAS) * kAStage + kCodes;
    if (h % kR == 0) {  // the chunk's scales (every thread is past the previous chunk)
      const uint8_t* wc = smem + ((h / kR) % 2) * kWSlot;
      for (int i = threadIdx.x; i < kMRows * 8; i += kMWarps * 32) {
        const int u = i / kMRows, r = i % kMRows;
        const Frag f = decode<kT>(wc + r * U, u, 0);
        stab[((u * 8 + r / 16) * 8 + r % 8) * 2 + (r % 16) / 8] = make_float2(f.s0, kPer16<kT> ? f.s1 : f.m);
      }
      __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < kSub; u++) {
      const int ug = (h % kR) * kSub + u;  // sub-block within the chunk
      Frag f[2][2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        f[mt][0] = decode<kT>(wt + mt * 16 * U + g * U, ug, t);
        f[mt][1] = decode<kT>(wt + mt * 16 * U + (g + 8) * U, ug, t);
        const float4 sc = *reinterpret_cast<const float4*>(stab + ((ug * 8 + 2 * wn + mt) * 8 + g) * 2);
        f[mt][0].s0 = sc.x, f[mt][1].s0 = sc.z;
        if constexpr (kPer16<kT>) f[mt][0].s1 = sc.y, f[mt][1].s1 = sc.w;
        else f[mt][0].m = sc.y, f[mt][1].m = sc.w;
      }
      // Software-pipelined over the step's n8 pairs: the products of pair np, then the epilogue of pair np - 1
      // (the tensor pipe and the FMA pipe overlap, and no epilogue waits on its mma).
      int ci[2][2][2][4], ch[2][2][2][4];  // [buffer][mt][q]; ch: the second 16 of the types with a scale per 16
#pragma unroll
      for (int np = 0; np <= kNT / 2; np++) {
        if (np < kNT / 2) {
          uint32_t b[4];  // n8 tile 2 np: b[0], b[1]; 2 np + 1: b[2], b[3]
          const int mi = lane / 8, r = wm * kWT + (2 * np + mi / 2) * 8 + lane % 8;
          ldsm_x4(b, ast + r * kAK + 16 * gm_swz<kAK>(r, 2 * u + mi % 2));
#pragma unroll
          for (int q = 0; q < 2; q++)
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
              if constexpr (kPer16<kT>) {
                mma_s8_k16(ci[np % 2][mt][q], f[mt][0].w0, f[mt][1].w0, b[2 * q]);
                mma_s8_k16(ch[np % 2][mt][q], f[mt][0].w1, f[mt][1].w1, b[2 * q + 1]);
              } else {
                const uint32_t a[4] = {f[mt][0].w0, f[mt][1].w0, f[mt][0].w1, f[mt][1].w1};
                const uint32_t bb[2] = {b[2 * q], b[2 * q + 1]};
                mma_s8_k32(ci[np % 2][mt][q], a, bb);
              }
            }
        }
        if (np == 0) continue;
        const int pp = np - 1;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int nt = 2 * pp + q;
          const float4 dd = *reinterpret_cast<const float4*>(dsp + (u * kMToks + wm * kWT + nt * 8 + 2 * t) * 8);
          const float2 da = make_float2(dd.x, dd.y), db = make_float2(dd.z, dd.w);
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            const Frag& f0 = f[mt][0];
            const Frag& f1 = f[mt][1];
            float* a4 = acc[mt][nt];
            const int* c = ci[pp % 2][mt][q];
            if constexpr (kPer16<kT>) {
              const int* hi = ch[pp % 2][mt][q];
              a4[0] = fmaf(f0.s1 * da.x, float(hi[0]), fmaf(f0.s0 * da.x, float(c[0]), a4[0]));
              a4[1] = fmaf(f0.s1 * db.x, float(hi[1]), fmaf(f0.s0 * db.x, float(c[1]), a4[1]));
              a4[2] = fmaf(f1.s1 * da.x, float(hi[2]), fmaf(f1.s0 * da.x, float(c[2]), a4[2]));
              a4[3] = fmaf(f1.s1 * db.x, float(hi[3]), fmaf(f1.s0 * db.x, float(c[3]), a4[3]));
            } else {
              a4[0] = fmaf(f0.s0 * da.x, float(c[0]), a4[0]);
              a4[1] = fmaf(f0.s0 * db.x, float(c[1]), a4[1]);
              a4[2] = fmaf(f1.s0 * da.x, float(c[2]), a4[2]);
              a4[3] = fmaf(f1.s0 * db.x, float(c[3]), a4[3]);
              if constexpr (kHasMin<kT>) {
                a4[0] = fmaf(-f0.m, da.y, a4[0]);
                a4[1] = fmaf(-f0.m, db.y, a4[1]);
                a4[2] = fmaf(-f1.m, da.y, a4[2]);
                a4[3] = fmaf(-f1.m, db.y, a4[3]);
              }
            }
          }
        }
      }
    }
  }
  cp_async_wait<0>();
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < kNT; nt++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int row = (group0 + 2 * wn + mt) * 16 + g + 8 * (j / 2);
        const int tok = m0 + wm * kWT + nt * 8 + 2 * t + j % 2;
        if (row >= p.N || tok >= p.M) continue;
        const int64_t i = int64_t(tok) * p.N + row;
        float v = acc[mt][nt][j];
        if (p.c) v = fmaf(p.beta, p.c[i], v);
        p.d[i] = v;
      }
}

template <GgType kT>
void launch_many(const GgParams& p, cudaStream_t s) {
  constexpr int smem = gm_smem<kT>();
  static_assert(smem <= kSmemMax, "gg_many_kernel: shared memory");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_many_kernel<kT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)set;
  const dim3 grid(unsigned((p.N + kMRows - 1) / kMRows), unsigned((p.M + kMToks - 1) / kMToks));
  launch_pdl(gg_many_kernel<kT>, grid, dim3(kMWarps * 32), smem, s, p);
}

}  // namespace

void gg_tile(const uint8_t* src, GgType type, int rows, int K, int64_t src_row_bytes, uint8_t* dst, cudaStream_t s) {
  Q27_CHECK(rows % 16 == 0 && K % kChunk == 0, "gg_tile: rows must be a multiple of 16, K of 256");
  const int chunks = K / kChunk;
  const int64_t n = int64_t(rows) * chunks;
  gg_tile_kernel<<<unsigned((n + 255) / 256), 256, 0, s>>>(src, type, rows, chunks, src_row_bytes, dst);
  Q27_CUDA(cudaGetLastError());
}

// Tokens up to which skinny_gg takes the dp4a kernel (Q27_GG_VEC_MAX, 0 = never).
static int vec_max() {
  static const int m = [] {
    const char* e = getenv("Q27_GG_VEC_MAX");
    return e ? std::clamp(atoi(e), 0, kVecMax) : kVecMax;
  }();
  return m;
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
  bool vec = false;
  if (M <= vec_max()) {
    switch (type) {
      case GgType::kQ3K: vec = launch_vec_type<GgType::kQ3K>(p, s); break;
      case GgType::kQ4K: vec = launch_vec_type<GgType::kQ4K>(p, s); break;
      case GgType::kQ5K: vec = launch_vec_type<GgType::kQ5K>(p, s); break;
      case GgType::kQ6K: vec = launch_vec_type<GgType::kQ6K>(p, s); break;
      case GgType::kQ8_0: vec = launch_vec_type<GgType::kQ8_0>(p, s); break;
      case GgType::kIQ4NL: vec = launch_vec_type<GgType::kIQ4NL>(p, s); break;
      case GgType::kIQ4XS: vec = launch_vec_type<GgType::kIQ4XS>(p, s); break;
    }
  }
  if (!vec) switch (type) {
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

void gg_dequant(GgType type, const uint8_t* src, int rows, int K, int64_t src_row_bytes, bf16* out, cudaStream_t s) {
  Q27_CHECK(K % kChunk == 0, "gg_dequant: K must be a multiple of 256");
  const int chunks = K / kChunk;
  const int64_t n = int64_t(rows) * chunks;
  if (n == 0) return;
  const dim3 g(unsigned((n + 127) / 128)), b(128);
  switch (type) {
#define Q27_GG_DQ(T) \
  case T: gg_dequant_kernel<T><<<g, b, 0, s>>>(src, rows, chunks, src_row_bytes, out); break;
    Q27_GG_DQ(GgType::kQ3K) Q27_GG_DQ(GgType::kQ4K) Q27_GG_DQ(GgType::kQ5K) Q27_GG_DQ(GgType::kQ6K)
    Q27_GG_DQ(GgType::kQ8_0) Q27_GG_DQ(GgType::kIQ4NL) Q27_GG_DQ(GgType::kIQ4XS)
#undef Q27_GG_DQ
  }
  Q27_CUDA(cudaGetLastError());
}

void gemm_gg(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
             float beta, float* d, cudaStream_t s) {
  if (M == 0) return;
  Q27_CHECK(N % 16 == 0 && K % kChunk == 0, "gemm_gg: N a multiple of 16, K of 256");
  GgParams p{};
  p.M = M, p.N = N, p.K = K, p.chunks = K / kChunk;
  p.a = a, p.ds = ds, p.w = w, p.c = c, p.beta = beta, p.d = d;
  switch (type) {
    case GgType::kQ3K: launch_many<GgType::kQ3K>(p, s); break;
    case GgType::kQ4K: launch_many<GgType::kQ4K>(p, s); break;
    case GgType::kQ5K: launch_many<GgType::kQ5K>(p, s); break;
    case GgType::kQ6K: launch_many<GgType::kQ6K>(p, s); break;
    case GgType::kQ8_0: launch_many<GgType::kQ8_0>(p, s); break;
    case GgType::kIQ4NL: launch_many<GgType::kIQ4NL>(p, s); break;
    case GgType::kIQ4XS: launch_many<GgType::kIQ4XS>(p, s); break;
  }
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27

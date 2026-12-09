// Launchers of all device kernels. Pointers are device pointers (or UVA pointers to mapped host
// memory where noted); all launches go to `stream` and are asynchronous.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace q27 {

using bf16 = __nv_bfloat16;

// FP8_NVFP4 (PK-7): K in FP8 (E4M3) and V in NVFP4.
enum class KvType : int { BF16 = 0, FP8 = 1, NVFP4 = 2, FP8_NVFP4 = 3 };
// The KV cache's layout follows the model type M (head_dim M::kHeadDim, M::kKvHeads heads per token; the attention
// kernels' kKvRowBytes / kKvPageStride): pages of kPageTokens tokens.
// Bytes of the cache per (token, KV head) of K (k = true) or V: BF16 / FP8 values, or NVFP4 (head_dim / 2 bytes of
// e2m1 + head_dim / 16 e4m3 scales).
template <class M>
constexpr size_t kv_row_bytes(KvType t, bool k = true) {
  if (t == KvType::FP8_NVFP4) t = k ? KvType::FP8 : KvType::NVFP4;
  return t == KvType::BF16 ? 2 * M::kHeadDim : t == KvType::FP8 ? M::kHeadDim : M::kHeadDim / 2 + M::kHeadDim / 16;
}
// The KV pool's slices per attention layer: K and V apart (2), or (FP8_NVFP4: the planes' rows differ) a page's K
// rows then its V rows in one slice (1). kv_slice_page_bytes: one page (kPageTokens tokens x M::kKvHeads) of a slice;
// kv_v_offset: where V starts in a page of the slice of K (FP8_NVFP4), or 0 (V has its own slice).
constexpr int kv_slices_per_layer(KvType t) { return t == KvType::FP8_NVFP4 ? 1 : 2; }
constexpr int kPageTokens = 64;  // tokens of a KV page
template <class M>
constexpr size_t kv_slice_page_bytes(KvType t) {
  return size_t(kPageTokens * M::kKvHeads) *
         (t == KvType::FP8_NVFP4 ? kv_row_bytes<M>(t, true) + kv_row_bytes<M>(t, false) : kv_row_bytes<M>(t));
}
template <class M>
constexpr size_t kv_v_offset(KvType t) {
  return t == KvType::FP8_NVFP4 ? size_t(kPageTokens * M::kKvHeads) * kv_row_bytes<M>(t, true) : 0;
}

// Batched speculative steps (P6-10): up to kMaxLanes sequences ("lanes") run one step together. Each lane verifies
// its own block of 2..16 rows (DFlash2: 8): the compute row buffers hold the lanes' rows packed, lane z in
// rows lr.row0[z] .. lr.row0[z + 1] - 1 (LaneRows, passed by value; with dev set, the kernels read the layout from
// that device copy instead, so a captured step runs any split of the same shape, see LaneRows::live). The batched
// kernels take the lane from a grid dimension (or the row) and its scalars at strided offsets (pos + z, ...); what
// differs per lane otherwise (states, page tables) comes as pointer arrays. What outlives a step (the anchor, the
// commit path, the grammar masks) sits in per-lane slots of kLaneSlot rows, independent of the layout.
constexpr int kMaxLanes = 8;      // MAX_SEQS 1..8 (Phase 7)
constexpr int kLaneSlot = 16;     // a lane's longest block (kSpecBlock)
constexpr int kMaxBatchRows = 64; // rows of a batched step (the skinny GEMMs)
// Rows of a batched step with MAX_SEQS = lanes: 8 per lane, at least the 32 of a tree verify (the GDN verify inputs
// are kept for that many rows anyway), at most kMaxBatchRows.
constexpr int batch_row_budget(int lanes) {
  return lanes > 1 ? (8 * lanes < 32 ? 32 : 8 * lanes > kMaxBatchRows ? kMaxBatchRows : 8 * lanes) : 0;
}
#if defined(__CUDACC__)
#define Q27_UNROLL _Pragma("unroll")
#else
#define Q27_UNROLL
#endif
// (Device code reads row0 at constant indices only, by selects: a dynamic index into a kernel parameter goes through
// the stack, which cost the batched attention kernel 9 us per call.)
struct alignas(16) LaneRows {
  int n = 0;                          // lanes
  uint8_t row0[kMaxLanes + 1] = {};   // lane z: rows row0[z] .. row0[z + 1] - 1; row0[n] = the total
  // (P3-39) The layout the kernels use, when set: a device copy (written before the step, e.g. by a memcpy node of
  // the step's graph) of a LaneRows with the same lanes, total and longest lane as this one (the host's values
  // still size the launches). Kernels read it once, by live(), into a local.
  const LaneRows* dev = nullptr;
#if defined(__CUDACC__)
  __device__ LaneRows live() const {
    if (!dev) return *this;
    const int4 v = *reinterpret_cast<const int4*>(dev);  // (n, then row0 from byte 4)
    LaneRows r;
    r.n = v.x;
    const uint32_t w[3] = {uint32_t(v.y), uint32_t(v.z), uint32_t(v.w)};
    Q27_UNROLL
    for (int j = 0; j <= kMaxLanes; j++) r.row0[j] = uint8_t(w[j / 4] >> (8 * (j % 4)));
    return r;
  }
#endif
  static LaneRows one(int T) {  // (a single sequence: one lane of T rows)
    LaneRows r;
    r.n = 1;
    for (int z = 1; z <= kMaxLanes; z++) r.row0[z] = uint8_t(T);
    return r;
  }
  void set(int nl, const int* rows) {
    n = nl, row0[0] = 0;
    for (int z = 0; z < kMaxLanes; z++) row0[z + 1] = uint8_t(row0[z] + (z < nl ? rows[z] : 0));
  }
  __host__ __device__ int at(int i) const {  // row0[i], 0 <= i <= kMaxLanes
    int r = row0[0];
    Q27_UNROLL
    for (int j = 1; j <= kMaxLanes; j++) r = i == j ? row0[j] : r;
    return r;
  }
  __host__ __device__ int first(int z) const { return at(z); }
  __host__ __device__ int rows(int z) const { return at(z + 1) - at(z); }
  __host__ __device__ int total() const { return at(n); }
  __host__ __device__ int max_rows() const {
    int m = 0;
    Q27_UNROLL
    for (int j = 0; j < kMaxLanes; j++) m = j < n && row0[j + 1] - row0[j] > m ? row0[j + 1] - row0[j] : m;
    return m;
  }
  __host__ __device__ int lane(int t) const {  // the lane of row t (< total())
    int z = 0;
    Q27_UNROLL
    for (int j = 1; j < kMaxLanes; j++) z += j < n && t >= row0[j];
    return z;
  }
  __host__ __device__ bool is_first(int t) const {  // row t is a block's first (the anchor)
    bool f = false;
    Q27_UNROLL
    for (int j = 0; j < kMaxLanes; j++) f |= j < n && row0[j] == t;
    return f;
  }
  // Drafted positions (block rows past the first): lane z's from pos0(z) on, in all lanes' order.
  __host__ __device__ int pos0(int z) const { return at(z) - z; }
  __host__ __device__ int lane_of_pos(int p) const {
    int z = 0;
    Q27_UNROLL
    for (int j = 1; j < kMaxLanes; j++) z += j < n && p >= row0[j] - j;
    return z;
  }
  bool operator==(const LaneRows& o) const {  // (the layouts; dev is not compared)
    if (n != o.n) return false;
    for (int z = 0; z <= n; z++)
      if (row0[z] != o.row0[z]) return false;
    return true;
  }
};
static_assert(offsetof(LaneRows, row0) == 4 && kMaxLanes + 1 <= 12, "LaneRows::live reads n and row0 as one int4");
struct SeqLanes {
  int n = 0;                                   // lanes (0: an unbatched call)
  const int32_t* pos = nullptr;                // [n] committed lengths
  const int32_t* rope_delta = nullptr;         // [n] rotary delta of the images
  const int32_t* page_table[kMaxLanes] = {};   // logical -> physical page of each lane
  LaneRows lr;                                 // the rows of each lane
};

// Quantized copy of an activation for the next GEMM (written by the op that produces it).
// kFp8Row: FP8 with a scale per row (token) from its absolute maximum (amax / 448: the dynamic per-token
// quantization of compressed-tensors FP8 checkpoints), written to `scale`; in_scale is not used.
// kQ8_1 (GGUF weights, q8_1.cuh): int8 codes [T][D] in q, `scale` the float2 pairs (d, d * sum q) per 32
// elements, [T][D / 32].
struct QuantOut {
  enum Kind : int { kNone = 0, kFp8 = 1, kFp4 = 2, kFp8Row = 3, kQ8_1 = 4 };
  Kind kind = kNone;
  float in_scale = 1.f;
  uint8_t* q = nullptr;   // fp8 [T][D] / packed e2m1 [T][D/2]
  uint8_t* sf = nullptr;  // NVFP4 only: swizzled scale factors
  float* scale = nullptr; // kFp8Row only: [T]
  int row2 = 0;           // kFp4: > 0 also writes the second term (W4A4x2: the quantization of what the first left,
                          // the same global scale) as row t + row2 of q / sf
};

// ---------------------------------------------------------------- elementwise (kernels.cu)

// out[t] = table[ids[t]] as fp32. `table` may be a UVA pointer to pinned host memory.
// mm (optional, images): ids >= vocab read row ids[t] - vocab of mm instead (also UVA).
void embed_gather(const bf16* table, const int32_t* ids, int T, int D, float* out, cudaStream_t s,
                  const bf16* mm = nullptr, int vocab = 0);
// RMSNorm over the last dim D: x / rms(x) * (1 + w) if zero_centered, else * w. In-place allowed.
void rmsnorm(const float* x, const bf16* w, int T, int D, float eps, bool zero_centered, float* out, cudaStream_t s);
// Dynamic NVFP4 quantization (modelopt / FlashInfer numerics, see reference/qwen27b/quant.py):
// q [M][K/2] packed e2m1 (low nibble = even column), sf in the CUTLASS SM1xx swizzled layout.
void quant_fp4(const float* x, int M, int K, float input_scale, uint8_t* q, uint8_t* sf, cudaStream_t s,
               int row2 = 0);  // row2 > 0: two terms, as QuantOut::row2
// A BF16 weight matrix [M][K] to NVFP4 (Weights::fp4_from_bf16), global = its weight_scale_2 (amax / 2688), the
// block scales searched for the smallest error. The scale factors of rows m0.. of a larger matrix start at
// sf + sf_bytes(m0, K / 16) when m0 is a multiple of 128.
void quant_fp4_weight(const bf16* w, int M, int K, float global, uint8_t* q, uint8_t* sf, cudaStream_t s);
// The largest |x| of n BF16 values, max-ed into *out (float bits as an unsigned: zero it first).
void amax_bf16(const bf16* x, int64_t n, unsigned* out, cudaStream_t s);
// Zero-centered RMSNorm over the hidden size (M::kHidden) per token, writing the fp32 result to `out` (may be
// null) and the quantized activation (same numerics as rmsnorm + quant_fp4 / quant_fp8).
// cap (optional): a BF16 copy of the input rows x (the residual stream), rows cap_ld elements apart.
// rstd (optional): the per-token 1 / rms ([T]), for linear_bf16_pair's RMSNorm form.
template <class M>
void rmsnorm_quant(const float* x, const bf16* w, int T, float eps, float* out, QuantOut q, cudaStream_t s,
                   bf16* cap = nullptr, int cap_ld = 0, float* rstd = nullptr);
// NVFP4 quantization of silu(gate) * up ([T][I], gate / up rows ld floats apart).
void silu_mul_quant_fp4(const float* gate, const float* up, int64_t ld, int T, int I, float input_scale, uint8_t* q,
                        uint8_t* sf, cudaStream_t s);
void silu_mul_quant_fp4(const bf16* gate, const bf16* up, int64_t ld, int T, int I, float input_scale, uint8_t* q,
                        uint8_t* sf, cudaStream_t s);
// The same from the [T][2 I] output of the interleaved gate | up weights (glu_row: gate and up in alternate blocks
// of 64 rows), with the gate's and the up's alphas applied here (the GEMM ran with alpha 1).
void silu_mul_quant_fp4_glu(const float* gu, int T, int I, float alpha_gate, float alpha_up, float input_scale,
                            uint8_t* q, uint8_t* sf, cudaStream_t s, int row2 = 0);
void silu_mul_quant_fp4_glu(const bf16* gu, int T, int I, float alpha_gate, float alpha_up, float input_scale,
                            uint8_t* q, uint8_t* sf, cudaStream_t s, int row2 = 0);
// x' = e4m3(x / input_scale), [n] elements.
void quant_fp8(const float* x, int64_t n, float input_scale, uint8_t* q, cudaStream_t s);
// Dynamic per-row FP8 (QuantOut::kFp8Row): scale[t] = amax(row t) / 448 (1 for an all-zero row),
// q[t] = e4m3(x[t] / scale[t]); x rows ld floats apart, q rows K bytes apart (K a multiple of 16).
void quant_fp8_rows(const float* x, int64_t ld, int T, int K, uint8_t* q, float* scale, cudaStream_t s);
// The same of silu(gate) * up ([T][I], gate / up rows ld floats apart): the down GEMM's input of an FP8 MLP.
void silu_mul_quant_fp8_rows(const float* gate, const float* up, int64_t ld, int T, int I, uint8_t* q, float* scale,
                             cudaStream_t s);
// q8_1 (QuantOut::kQ8_1) of x [T][K] (rows ld floats apart, K a multiple of 32): q [T][K] int8, ds [T][K / 32].
void quant_q8_1(const float* x, int64_t ld, int T, int K, int8_t* q, float2* ds, cudaStream_t s);
// The same of silu(gate) * up (gate / up rows ld floats apart): the down GEMM's input of a GGUF MLP.
// The same of the GDN output (48 value heads of 128, grouped order) in llama.cpp's tiled head order (head j * 16 + g
// of the output is grouped head g * 3 + j): the input of a GGUF ssm_out, whose columns are in that order.
void quant_q8_1_vtiled(const float* x, int64_t ld, int T, int8_t* q, float2* ds, cudaStream_t s);
void silu_mul_quant_q8_1(const float* gate, const float* up, int64_t ld, int T, int I, int8_t* q, float2* ds,
                         cudaStream_t s);
// out[r][k] = BF16(e4m3 w[r][k] * scale[r]) for an FP8 weight with per-row (output channel) scales: the input of
// quant_fp4_weight for an NVFP4 copy (the draft model's view of an FP8 lm_head).
void dequant_fp8_rows(const uint8_t* w, const float* scale, int rows, int K, bf16* out, cudaStream_t s);
// out = silu(gate) * up, [n] elements.
void silu_mul(const float* gate, const float* up, int64_t n, float* out, cudaStream_t s);
// out[t][n] = x[t] . w[n] for a small BF16 weight [N][K] (GDN in_proj_a / in_proj_b).
void linear_bf16(const float* x, const bf16* w, int T, int N, int K, float* out, cudaStream_t s);
// Two BF16 linear layers [N][K] on the same input: outa = x . wa^T, outb = x . wb^T ([T][N] each).
// T > 8 (N = 48): tensor cores, x as bf16 hi + lo (about 1e-5 relative to the fp32 dots).
// rstd / norm_w (when linear_bf16_pair_norm_ok(T)): x is the residual stream, the input RMSNorm(x) with the
// rstd from rmsnorm_quant, bit-identical to passing rmsnorm_quant's fp32 output (P5-17).
void linear_bf16_pair(const float* x, const bf16* wa, const bf16* wb, int T, int N, int K, float* outa, float* outb,
                      cudaStream_t s, const float* rstd = nullptr, const bf16* norm_w = nullptr);
bool linear_bf16_pair_norm_ok(int T);
// Debug timeline of the decode step (no-ops unless built with -DQ27_TRACE; see launch.cuh).
void trace_clear_launches();
void trace_step_begin(cudaStream_t s);
void trace_step_end(const char* path);
// *pos += T (the sequence position kept on the device, so that a captured decode step can advance it).
void add_pos(int32_t* pos, int T, cudaStream_t s);
// *pos += *n (speculative decoding: the number of tokens the accept step committed).
void add_pos_dev(int32_t* pos, const int32_t* n, cudaStream_t s);
// Exchanges two device buffers in place (16-byte aligned, bytes a multiple of 16): parking a sequence's
// state while resuming another one (Model::seq_swap).
void swap_bytes(void* a, void* b, size_t bytes, cudaStream_t s);
// The MLP's gate | up weights are stored interleaved (Weights::fp4_glu): blocks of 64 rows, gate and up in turn,
// so that a 128-row tile (and its 128-row scale atom) holds the gate and the up rows of the same 64 outputs
// (the fused prefill GEMM gemm_fp4_glu_mma reads one scale atom per tile instead of two half-used ones).
// Row r of the gate (half 0) or the up (half 1) is row glu_row(r, half); column c of the gate in the GEMM's
// output is gate_glu_offset(c) (the up 64 further).
__host__ __device__ inline int64_t glu_row(int64_t r, int half) { return (r / 64) * 128 + half * 64 + r % 64; }
__host__ __device__ inline int64_t gate_glu_offset(int64_t c) { return glu_row(c, 0); }
// Reorders row-major e4m3 scale factors [rows][kblocks] into the CUTLASS swizzled layout (glu_half 0 / 1: the
// rows of the gate / the up into the interleaved gate | up, dst its start).
void swizzle_sf(const uint8_t* src, int rows, int kblocks, uint8_t* dst, cudaStream_t s, int glu_half = -1);
// Byte offset of scale factor (row, kblock) in the swizzled layout (host and device).
__host__ __device__ inline int64_t sf_offset(int64_t row, int64_t kb, int64_t kblocks) {
  int64_t katoms = (kblocks + 3) / 4;
  return ((row / 128) * katoms + kb / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (kb % 4);
}
// Bytes of a swizzled scale-factor buffer for [rows][kblocks] (rows padded to 128, kblocks to 4).
inline int64_t sf_bytes(int64_t rows, int64_t kblocks) {
  return ((rows + 127) / 128) * 128 * ((kblocks + 3) / 4) * 4;
}

// ---------------------------------------------------------------- GEMM (prefill, gemm_mma.cu)

// D[M][N] = alpha * A[M][K] . B[N][K]^T + beta * C[M][N] (fp32, row-major; C may alias D or be null), on mma.sync
// (N and K multiples of 128).
void gemm_fp4(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* b, const uint8_t* b_sf,
              float alpha, const float* c, float beta, float* d, cudaStream_t s);
// The same with BF16 output (no C).
void gemm_fp4_bf16(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* b, const uint8_t* b_sf,
                   float alpha, bf16* d, cudaStream_t s);
void gemm_fp8(int M, int N, int K, const uint8_t* a, const uint8_t* b, float alpha, const float* c, float beta,
              float* d, cudaStream_t s);
// FP8 with per-row activation scales and per-output-channel weight scales (compressed-tensors FP8 "channel"
// weights, dynamic "token" activations): D = (A . B^T) * (wscale[n] * ascale[m]) + beta * C.
void gemm_fp8_scaled(int M, int N, int K, const uint8_t* a, const float* ascale, const uint8_t* b, const float* wscale,
                     const float* c, float beta, float* d, cudaStream_t s);
// The MLP's gate | up GEMM with silu(gate) * up NVFP4-quantized in the epilogue: gate_up is the [2 I][K]
// weight (gate rows, then up rows; scales likewise), q [M][I / 2] and q_sf (swizzled) the down GEMM's
// activations, quantized with the global scale out_scale (I a multiple of 128).
void gemm_fp4_glu(int M, int I, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* gate_up,
                  const uint8_t* gate_up_sf, float alpha_gate, float alpha_up, float out_scale, uint8_t* q,
                  uint8_t* q_sf, cudaStream_t s);
// BF16 x BF16 -> fp32 for many rows (N and K multiples of 8): D[M][N] = alpha * A[M][K] . W[N][K]^T + beta * C.
void gemm_bf16(int M, int N, int K, const bf16* a, const bf16* w, float alpha, const float* c, float beta, float* d,
               cudaStream_t s);

// ---------------------------------------------------------------- skinny GEMM (skinny.cu, decode)

// Per-output-channel alpha for fused projections: alpha[i] applies from column begin[i] on.
struct AlphaSegments {
  static constexpr int kMax = 4;
  int count = 1;
  int begin[kMax] = {0, 0, 0, 0};
  float alpha[kMax] = {1.f, 1.f, 1.f, 1.f};
  static AlphaSegments one(float a) {
    AlphaSegments s;
    s.alpha[0] = a;
    return s;
  }
};
// Same contract as gemm_fp4 / gemm_fp8 for M = 1..64 (N a multiple of 128). The workspace holds the
// split-K partials and per-tile counters; it must be zeroed once before the first call (the kernels
// leave the counters at zero).
// x2 > 0 (W4A4x2): a has M = 2 x2 rows, row t + x2 the second NVFP4 term of token t; d [x2][N] gets the sum of the
// two terms' products (+ c, beta 1), each product rounded, then (c + first) + second.
// a2row >= 0 (with x2 <= 64): the second term of token t is row a2row + t instead (a multiple of 128, its scales in
// the same swizzled array), still one pass over the weights; M = 2 x2.
void skinny_fp4(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* w, const uint8_t* w_sf,
                const AlphaSegments& alpha, const float* c, float beta, float* d, void* ws, size_t ws_bytes,
                cudaStream_t s, int x2 = 0, int a2row = -1);
void skinny_fp8(int M, int N, int K, const uint8_t* a, const uint8_t* w, const AlphaSegments& alpha, const float* c,
                float beta, float* d, void* ws, size_t ws_bytes, cudaStream_t s);
// Draft model weights quantized at load: d[t][n] = acc * wscale[n] * ascale[t] (per-output-channel weight
// scales, per-token activation scales of the dynamic quantization).
void skinny_fp8_scaled(int M, int N, int K, const uint8_t* a, const float* ascale, const uint8_t* w, const float* wscale,
                       float* d, void* ws, size_t ws_bytes, cudaStream_t s);
// The same with a residual (+ beta * C): the target's FP8 layers with per-channel scales (gemm_fp8_scaled).
void skinny_fp8_scaled(int M, int N, int K, const uint8_t* a, const float* ascale, const uint8_t* w, const float* wscale,
                       const float* c, float beta, float* d, void* ws, size_t ws_bytes, cudaStream_t s);
void skinny_fp4_scaled(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const float* ascale, const uint8_t* w,
                       const uint8_t* w_sf, const float* wscale, float* d, void* ws, size_t ws_bytes, cudaStream_t s);
// BF16 activations [M][K] x BF16 weights [N][K] (the draft model).
void skinny_bf16(int M, int N, int K, const bf16* a, const bf16* w, float alpha, const float* c, float beta, float* d,
                 void* ws, size_t ws_bytes, cudaStream_t s);

// ---------------------------------------------------------------- GGUF block weights (gguf.cu, Phase G)

// The ggml types of the supported blocks (their ggml type ids).
enum class GgType : int {
  kQ4_0 = 2, kQ4_1 = 3, kQ8_0 = 8, kQ2K = 10, kQ3K = 11, kQ4K = 12, kQ5K = 13, kQ6K = 14, kIQ2XXS = 16, kIQ2XS = 17,
  kIQ3XXS = 18, kIQ1S = 19, kIQ4NL = 20, kIQ3S = 21, kIQ2S = 22, kIQ4XS = 23, kIQ1M = 29
};
// Every supported type, for switches: X(type) per type.
#define Q27_GG_TYPES(X)                                                                                              \
  X(GgType::kQ4_0) X(GgType::kQ4_1) X(GgType::kQ8_0) X(GgType::kQ2K) X(GgType::kQ3K) X(GgType::kQ4K) X(GgType::kQ5K) \
  X(GgType::kQ6K) X(GgType::kIQ2XXS) X(GgType::kIQ2XS) X(GgType::kIQ3XXS) X(GgType::kIQ1S) X(GgType::kIQ4NL)       \
  X(GgType::kIQ3S) X(GgType::kIQ2S) X(GgType::kIQ4XS) X(GgType::kIQ1M)
bool gg_supported(int ggml_type);
// Bytes of a row's 256 values in the tiled layout (gguf.cu): padded to words, the blocks of 32 (Q8_0, IQ4_NL, Q4_0,
// Q4_1) with the 8 blocks' scales first, the i-quants with their f16 scale moved after the codes.
__host__ __device__ constexpr int gg_unit_bytes(GgType t) {
  switch (t) {
    case GgType::kQ4_0: return 144;
    case GgType::kQ4_1: return 160;
    case GgType::kQ8_0: return 272;
    case GgType::kQ2K: return 84;
    case GgType::kQ3K: return 112;
    case GgType::kQ4K: return 144;
    case GgType::kQ5K: return 176;
    case GgType::kQ6K: return 212;
    case GgType::kIQ2XXS: return 68;
    case GgType::kIQ2XS: return 76;
    case GgType::kIQ3XXS: return 100;
    case GgType::kIQ1S: return 52;
    case GgType::kIQ4NL: return 144;
    case GgType::kIQ3S: return 112;
    case GgType::kIQ2S: return 84;
    case GgType::kIQ4XS: return 136;
    case GgType::kIQ1M: return 56;
  }
  return 0;
}
// Bytes of 256 values in the GGUF file.
__host__ __device__ constexpr int gg_source_bytes(GgType t) {
  switch (t) {
    case GgType::kQ4_0: return 8 * 18;
    case GgType::kQ4_1: return 8 * 20;
    case GgType::kQ8_0: return 8 * 34;
    case GgType::kQ2K: return 84;
    case GgType::kQ3K: return 110;
    case GgType::kQ4K: return 144;
    case GgType::kQ5K: return 176;
    case GgType::kQ6K: return 210;
    case GgType::kIQ2XXS: return 66;
    case GgType::kIQ2XS: return 74;
    case GgType::kIQ3XXS: return 98;
    case GgType::kIQ1S: return 50;
    case GgType::kIQ4NL: return 8 * 18;
    case GgType::kIQ3S: return 110;
    case GgType::kIQ2S: return 82;
    case GgType::kIQ4XS: return 136;
    case GgType::kIQ1M: return 56;
  }
  return 0;
}
int64_t gg_tiled_bytes(GgType t, int64_t N, int64_t K);
// GGUF rows [rows][K] (src_row_bytes apart, on the device) into the tiled layout at dst (rows a multiple of 16:
// rows r0.. of a larger matrix go to dst + gg_tiled_bytes(t, r0, K) for r0 a multiple of 16).
void gg_tile(const uint8_t* src, GgType type, int rows, int K, int64_t src_row_bytes, uint8_t* dst, cudaStream_t s);
// D[M][N] = A . W^T (+ beta * C) for M = 1..64 q8_1 tokens (a [M][K] int8, ds [M][K / 32], kernels.h QuantOut::kQ8_1)
// and tiled GGUF weights w [N][K] (N a multiple of 16, K of 256). The K split depends on (N, K) only (gg_splits): a
// token's outputs do not depend on M. ws: the splits' partials, gg_splits(N, K) * M * N floats.
void skinny_gg(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
               float beta, float* d, void* ws, size_t ws_bytes, cudaStream_t s);
int gg_splits(int N, int K);
// Routed experts for few tokens (MoE decode), the expert of assignment a (token a / topk) read from eids[a] on the
// device: gate / up [E * I][K] (one type) -> hq [A][I] = q8_1(silu(gate . x) * (up . x)) (hds [A][I / 32]); down
// [E * N][K] -> y [A][N] = down . hq[a]. K split over up to 8 warps of a CTA; I and N multiples of 256, K <= 4096.
// tg / tu / tw (device tables [E], or null): expert e's tiled matrix at tg[e] instead of wg + e * its bytes, in VRAM
// or mapped host memory (the same arithmetic either way).
void gg_moe_gate_up(GgType type, int A, int topk, int I, int K, const int8_t* a, const float2* ds,
                    const int32_t* eids, const uint8_t* wg, const uint8_t* wu, int8_t* hq, float2* hds,
                    cudaStream_t s, const uint8_t* const* tg = nullptr, const uint8_t* const* tu = nullptr);
void gg_moe_down(GgType type, int A, int N, int K, const int8_t* a, const float2* ds, const int32_t* eids,
                 const uint8_t* w, float* y, cudaStream_t s, const uint8_t* const* tw = nullptr);
int gg_moe_vec_tiles(int A, int experts);
int gg_moe_vec_tile_rows();
void gg_moe_grouped_vec_gate_up(GgType type, int A, int experts, int I, int K, const int8_t* a, const float2* ds,
                                const int32_t* map, const int4* tiles, const uint8_t* wg, const uint8_t* wu,
                                int8_t* hq, float2* hds, cudaStream_t s, const uint8_t* const* tg = nullptr,
                                const uint8_t* const* tu = nullptr);
void gg_moe_grouped_vec_down(GgType type, int A, int experts, int N, int K, const int8_t* a, const float2* ds,
                             const int4* tiles, const uint8_t* w, float* y, cudaStream_t s,
                             const uint8_t* const* tw = nullptr);
// GGUF rows [rows][K] as in the file (src_row_bytes apart; src and out may be mapped host memory) decoded to BF16:
// gemm_gg with K split when its grid has few CTAs (the splits from M's tile count, N and K): ws holds the splits'
// partials (too small: no split). The result depends on M's tile count (128 rows), unlike gemm_gg's.
int gg_many_splits(int M, int N, int K);
void gemm_gg_split(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w,
                   const float* c, float beta, float* d, float* ws, size_t ws_bytes, cudaStream_t s);
// Routed experts, many tokens: one launch over every expert's group of rows. a / ds: the assignments' rows grouped by
// expert [A][K]; tiles: gg_moe_tiles(A, experts) entries {expert, first row, end row, 0} of at most
// gg_moe_tile_rows() rows each (expert -1: unused), built on the device; w: the experts [experts * N][K]; d [A][N].
// A (row, output)'s value is gemm_gg's (independent of the grouping).
int gg_moe_tiles(int A, int experts);
int gg_moe_tile_rows();
void gg_moe_grouped(GgType type, int A, int experts, int N, int K, const int8_t* a, const float2* ds, const int4* tiles,
                    const uint8_t* w, float* d, cudaStream_t s, const uint8_t* const* tw = nullptr);
// s * q - m as ggml dequantizes, rounded.
void gg_dequant(GgType type, const uint8_t* src, int rows, int K, int64_t src_row_bytes, bf16* out, cudaStream_t s);
// The same for any number of tokens (prefill): 128 x 128 tiles, no K split (a token's outputs do not depend on M
// either, but differ from skinny_gg's where that splits K). c may alias d.
void gemm_gg(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
             float beta, float* d, cudaStream_t s);

// W4A4x2 for the lm_head (skinny_a4x2.cu): d = alpha * (x0 + x1) . W^T with the two NVFP4 terms of quant_fp4x2
// (q [2 M][K / 2], q_sf [2 M][K / 16] row-major; row 2 tok + term) x NVFP4 weights [N][K] (skinny_fp4's layout);
// alpha = input_scale * the weight's global scale; M = 1..64, N a multiple of 128, K of 256.
void skinny_fp4_a4x2(int M, int N, int K, const uint8_t* q, const uint8_t* q_sf, const uint8_t* w,
                     const uint8_t* w_sf, float alpha, float* d, cudaStream_t s);
// Those two terms: x0 = the NVFP4 quantization of x, x1 = that of x - x0, with one global scale. With w, RMSNorm
// first (rmsnorm_quant's arithmetic, so x0 is bit for bit its activation).
void quant_fp4x2(const float* x, const bf16* w, int M, int K, float eps, float input_scale, uint8_t* q, uint8_t* sf,
                 cudaStream_t s);

// ---------------------------------------------------------------- GDN (gdn.cu)

// Causal depthwise conv (kernel 4) over [conv_state | qkv] + SiLU, l2norm of q and k per key head,
// q scaled by dk^-0.5, beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias).
// qkv [T][10240] raw projection output (rows ld floats apart); conv_state [10240][3] fp32 (oldest first),
// updated in place. Outputs: q, k [T][16][128], v [T][48][128], g, beta [T][48].
template <class M>
void gdn_prep(const float* qkv, int ld, float* conv_state, const bf16* conv_w, const float* a, const float* b,
              const bf16* A_log, const bf16* dt_bias, int T, float* q, float* k, float* v, float* g, float* beta,
              cudaStream_t s);
// Gated delta rule, token by token. state [48][128 (dk)][128 (dv)] fp32, updated in place; o [T][48][128].
template <class M>
void gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                   float* state, float* o, cudaStream_t s);
// The same in chunks of 64 positions with tensor cores (gdn.cu; bf16 operands, fp32 state). pos0: the
// position of token 0 (chunks sit at multiples of 64, so prefills cut at multiples of 64 match uncut
// ones bit for bit). v is overwritten. ws: gdn_chunk_ws_bytes(T) bytes.
constexpr int kGdnChunk = 64;
template <class M>
size_t gdn_chunk_ws_bytes(int T);
template <class M>
void gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                 float* state, float* o, void* ws, cudaStream_t s);
// Decode (one token), same results as linear_bf16_pair + gdn_prep + gdn_recurrent + gdn_gated_norm:
// gdn_decode_prep: conv (+ state shift), q / k l2norm, a / b from the normed hidden state h [5120];
// gdn_decode: g, beta, the delta rule on `state`, gated RMSNorm with z into out (+ FP8 copy q8).
template <class M>
void gdn_decode_prep(const float* qkv, float* conv_state, const bf16* conv_w, const float* h, const bf16* wa,
                     const bf16* wb, float* q, float* k, float* v, float* a, float* b, cudaStream_t s);
template <class M>
void gdn_decode(const float* q, const float* k, const float* v, const float* a, const float* b, const bf16* A_log,
                const bf16* dt_bias, float* state, const float* z, const bf16* norm_w, float eps, float* out,
                uint8_t* q8, float in_scale, cudaStream_t s);
// out[t][h*128 + j] = o / rms(o) * w * silu(z) per value head (o, out: [T][48][128]; z rows ldz apart).
// q8 (optional): also e4m3(out / in_scale) for the out_proj GEMM.
template <class M>
void gdn_gated_norm(const float* o, const float* z, int ldz, const bf16* w, int T, float eps, float* out,
                    cudaStream_t s, uint8_t* q8 = nullptr, float in_scale = 1.f);
// Speculative verify of T <= 32 tree nodes (see gdn.cu): the decode kernels' arithmetic per token along
// each node's path, without advancing the states; the tokens the previous verify committed are
// replayed first. Per-row inputs of one layer live in two buffers selected by the step parity *par.
constexpr int kVerifyMaxT = 32;  // verify rows (nodes of the draft tree, see spec.h)
struct SpecTree;
struct GdnSpec {
  float* raw[2];  // [32][10240] raw conv inputs (by verify row)
  float* k[2];    // [32][16][128] normalized keys
  float* v[2];    // [32][48][128]
  float* ab[2];   // [32][96]: a (48) then b (48)
  const int32_t* par;      // current step parity
  const int32_t* ncommit;  // tokens committed by the previous verify (replayed now)
  const int32_t* cpath;    // their rows in the previous verify, in path order
  float* conv_state;       // [10240][3] of the layer (committed by gdn_verify, after its PDL wait)
  float* st[2];            // the layer's recurrent state in the two buffers: the verify reads st[*sbuf]
  const int32_t* sbuf;     // and writes the replayed state to the other (path CTAs may still be reading)
  const SpecTree* tree;    // the current draft tree (rows: nodes)
  int paths;               // tree paths launched (the tree's npaths is at most this)
  // Batched chain verify (lanes > 0, P6-10): lane z's rows lr.first(z) .. (lr.rows(z) of them) in every row
  // buffer (raw / k / v / ab included), its scalars at par + z, ncommit + z, cpath + kLaneSlot * z, tree + z,
  // and its states lconv[z] / lst[z]. The previous verify's rows of the lane (the commit replayed now) start at
  // prow0[z] of the other parity's raw / k / v / ab (its layout may differ; written by spec_advance_lanes).
  // A lane's commit is replayed in place (one state buffer: every CTA reads and writes only its own columns, so
  // nothing else reads it meanwhile); sbuf / st are not used.
  int lanes = 0;
  float* lconv[kMaxLanes] = {};
  float* lst[kMaxLanes] = {};
  LaneRows lr;
  const int32_t* prow0 = nullptr;
};
template <class M>
void gdn_verify_prep(const float* qkv, int ld, int T, float* conv_state, const bf16* conv_w, const float* h,
                     const bf16* wa, const bf16* wb, float* q, const GdnSpec& sp, cudaStream_t s);
template <class M>
void gdn_verify(const float* q, int T, const bf16* A_log, const bf16* dt_bias, float* state, const float* z, int ldz,
                const bf16* norm_w, float eps, float* out, uint8_t* q8, float in_scale, const GdnSpec& sp,
                cudaStream_t s);

// ---------------------------------------------------------------- attention (attention.cu)

struct KvLayer {
  void* k;  // [pages][64][M::kKvHeads][M::kHeadDim] of bf16 or e4m3 (FP8_NVFP4: pages kv_slice_page_bytes apart, V at k + kv_v_offset)
  void* v;
};

// For T new tokens at positions pos0..pos0+T-1 (pos0 = *pos_dev): q_norm + RoPE on q (from qg [T][24][512], first half
// of each head, rows ldq floats apart), k_norm + RoPE on k [T][4][256], then K/V (rows of k / v ldkv apart) are
// written to the paged cache. q_out [T][24][256] fp32.
// tree (optional, speculative verify): row t is the tree node t, rotated at position pos0 + its depth.
// Images (M-RoPE, P4-12): rope.delta (optional, device int) is added to the rotary position of every row
// (tokens after images sit at index + delta); rope.mpos (optional, [T][3] device ints) gives the (t, h, w)
// positions of each row instead (interleaved sections: frequency i takes axis i % 3).
struct RopePos {
  const int32_t* delta = nullptr;
  const int32_t* mpos = nullptr;
};
template <class M>
void attn_prep(const float* qg, int ldq, const float* k, const float* v, int ldkv, const bf16* q_norm,
               const bf16* k_norm, int T, const int32_t* pos_dev, KvLayer kv, KvType kv_type,
               const int32_t* page_table, float* q_out, cudaStream_t s, const SpecTree* tree = nullptr,
               RopePos rope = {});
// Causal attention of the T queries over the cache positions 0..pos0+T-1, multiplied by
// sigmoid(gate) (the second half of each head in qg). out [T][24*256] fp32. The workspace holds the
// partials of the key splits (attention_prefill_ws_bytes(T)). NVFP4 KV (P7-8): with a stage of
// attention_prefill_stage_bytes(pos0 + T, v_only) bytes, the context is rounded to E4M3 there once per call:
// mode 3 (the default with a stage) stages V and runs Q K^T on the FP4 MMA; mode 2 stages K and V for the
// FP8 KV kernel (the rows of the per-CTA conversion, which it falls back to with a V-only stage).
// QJET_ATTN_FP4_STAGE=0 (read per call) converts per CTA (mode 2).
template <class M>
void attention(const float* q, const float* qg, int T, int pos0, KvLayer kv, KvType kv_type,
               const int32_t* page_table, float* out, void* ws, size_t ws_bytes, cudaStream_t s,
               void* stage = nullptr, size_t stage_bytes = 0);
template <class M>
size_t attention_prefill_ws_bytes(int T);
template <class M>
size_t attention_prefill_stage_bytes(int keys, bool v_only);
bool attention_prefill_stage_on();
// QJET_ATTN_FP8 (read per call); unset or empty: 3 for NVFP4 KV with a stage (staged), else 2.
int attention_prefill_mode(KvType kv_type, bool staged);
// Same result for T <= kDecodeMaxT new tokens at *pos_dev, split over the keys (flash-decoding). The
// launch depends only on T, so it can be captured in a CUDA graph. The split count does not depend on
// T and each token splits its own keys 0..pos0+t, so a token's result is the same as when it is
// decoded alone (speculative verify). The workspace holds T * 24 * splits * 258 floats
// (splits = min(128, 2 * SMs / 4)); kAttnDecodeWsBytes is enough. qg rows are ldq floats apart.
// q8 (optional): also e4m3(out / in_scale) for the o_proj GEMM.
constexpr int kDecodeMaxT = 32;
constexpr int kDecodeMaxSplits = 128;
// tree (optional, speculative verify): row t is node t of the draft tree; it sees the committed keys
// and its ancestors (stored at slots pos0 + node) as if its path were decoded alone.
constexpr size_t kAttnDecodeWsBytes = size_t(kDecodeMaxT) * 24 * kDecodeMaxSplits * 258 * 4;
template <class M>
void attention_decode(const float* q, const float* qg, int ldq, int T, const int32_t* pos_dev, KvLayer kv,
                      KvType kv_type, const int32_t* page_table, float* out, void* ws, size_t ws_bytes,
                      cudaStream_t s, uint8_t* q8 = nullptr, float in_scale = 1.f, const SpecTree* tree = nullptr);
// Batched chain verify (P6-10): lanes.n blocks (lane z: rows lanes.lr.first(z) .., its position, page table and
// rotary delta), each computed exactly as attn_prep / attention_decode of that lane alone.
template <class M>
void attn_prep_lanes(const float* qg, int ldq, const float* k, const float* v, int ldkv, const bf16* q_norm,
                     const bf16* k_norm, const SeqLanes& lanes, KvLayer kv, KvType kv_type, float* q_out,
                     cudaStream_t s);
template <class M>
void attention_decode_lanes(const float* q, const float* qg, int ldq, const SeqLanes& lanes, KvLayer kv,
                            KvType kv_type, float* out, void* ws, size_t ws_bytes, cudaStream_t s,
                            uint8_t* q8 = nullptr, float in_scale = 1.f);
// Whether the lanes of a batched verify may have different rows (the FP8-MMA verify of FP8 / NVFP4 KV; read per call,
// QJET_ATTN_TC_F8). Otherwise every lane has 8.
template <class M>
bool attention_lanes_vary(KvType kv_type);
// After a speculative step: the KV of the accepted path (rows cpath[0..*ncommit) of the tree, stored at
// slots pos + row) moves to pos + i in all nlayers attention layers (layers_dev: device array).
template <class M>
void kv_commit(KvLayer* layers_dev, int nlayers, KvType kv_type, const int32_t* page_table, const int32_t* pos_dev,
               const int32_t* ncommit, const int32_t* cpath, cudaStream_t s);

// ---------------------------------------------------------------- sampling (sampling.cu)

// Per row: log-softmax, then the k most likely tokens (descending). k <= 64.
void logsoftmax_topk(const float* logits, int T, int V, int k, int32_t* ids, float* logp, cudaStream_t s);
// Presence / frequency penalties (OpenAI's, on the logits before the temperature): a token's logit
// -= presence * (c > 0) + frequency * c, c its count in the sequence's output so far (counts[vocab],
// which the samplers keep up to date) and, in a verify row, on the row's draft path. They are applied
// to the 64 highest logits, and top_k is taken from those afterwards.
struct Penalty {
  uint32_t* counts = nullptr;  // nullptr: no penalties
  float presence = 0.f, frequency = 0.f;
};
// Samples one token per row from softmax(logits / temperature) restricted to top_k (1..64), min_p (the
// tokens at least min_p times as likely as the top one) and top_p. temperature <= 0 means greedy.
// `keys` holds one draw key per row (spec.h's sample_key: the request's seed and the token's sequence index; the same
// key draws the same token from the same distribution). pen (optional): penalties first, and the token is counted.
// Log-probabilities of output tokens (OpenAI logprobs): the raw distribution of the row a token came from
// (log-softmax of the logits, before the temperature, the penalties and the cuts), the token's own value and the
// row's n most likely entries (n = the request's top_logprobs). One per step (up to 16 tokens: a speculative step).
constexpr int kMaxTopLogprobs = 20;
constexpr int kLogprobTokens = 16;  // (kSpecBlock)
struct Logprobs {
  int32_t n;    // tokens
  int32_t top;  // top entries per token
  float lp[kLogprobTokens];
  int32_t top_id[kLogprobTokens][kMaxTopLogprobs];
  float top_lp[kLogprobTokens][kMaxTopLogprobs];
};
// Where sample() puts the logprobs of its token (T = 1): n top entries (n < 0: none), the row's raw sorted list
// through scratch tv / ti [kMaxTopLogprobs], the result to *out (mapped host memory).
struct LogprobSink {
  int n = -1;
  float* tv = nullptr;
  int32_t* ti = nullptr;
  Logprobs* out = nullptr;
};
void sample(const float* logits, int T, int V, float temperature, int top_k, float top_p, const uint64_t* keys,
            int32_t* out, cudaStream_t s, float min_p = 0.f, Penalty pen = {}, LogprobSink lp = {});
// Grammar masks (structured output): row r of logits [rows][V] (lr.total() rows) gets -inf at the tokens whose bit is
// 0 in row r of mask ([rows][words] bitmasks, bit t % 32 of word t / 32: token t allowed), when the bit of its lane
// (lr.lane(r)) is set in lanes (other lanes' rows are left).
void mask_logits(float* logits, int V, const uint32_t* mask, int words, const LaneRows& lr, uint32_t lanes,
                 cudaStream_t s);
// Logit bias (OpenAI logit_bias): a sequence's sparse list of (token, value) added to its rows' logits before the
// grammar mask, the top-k and the penalties (so the logprobs include it, as OpenAI's do). In device memory, so a
// captured step reads the values of the sequence it runs.
constexpr int kMaxBias = 300;  // (OpenAI's limit)
// min_tokens (vLLM's): the end-of-sequence ids eos[] get -inf in a row whose token would be at a sequence position
// below eos_before (0: none).
struct alignas(16) BiasList {  // (a multiple of 16 bytes: swap_bytes)
  int32_t n;
  int32_t ids[kMaxBias];
  float vals[kMaxBias];
  int32_t eos[2];
  int32_t eos_before;
};
// Row r of logits [rows][V] (lr.total() rows, lane z = lr.lane(r)) gets list[z]'s values (nullptr: the lane's rows
// are left). Its token's position: *pos[z] (the sequence's length: a decode or prompt row), or with depth[z] (verify
// row j of lane z is tree node j, *pos[z] the anchor's position) *pos[z] + depth[z][j] + 1.
struct BiasLanes {
  const BiasList* list[kMaxLanes] = {};
  const int32_t* pos[kMaxLanes] = {};
  const int8_t* depth[kMaxLanes] = {};
};
void bias_logits(float* logits, int V, const BiasLanes& bl, const LaneRows& lr, cudaStream_t s);
// counts[ids[i]] += delta for i < n (the penalty counts of a sequence's output).
void count_tokens(uint32_t* counts, const int32_t* ids, int n, int delta, cudaStream_t s);

}  // namespace q27

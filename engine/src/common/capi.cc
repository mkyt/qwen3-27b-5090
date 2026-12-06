// The model-independent part of the C ABI: the last error, videos (no model needed) and the wrappers of the shared
// kernels that do not depend on a model type, for the unit tests (q27t_*). Each model's library adds its engine and
// the wrappers of its model-templated kernels (models/<model>/capi.cc).
#include <algorithm>
#include <cstring>
#include <vector>

#include "capi.h"
#include "kernels.h"
#include "spec.h"
#include "video.h"

using namespace q27;
using namespace q27::capi;

namespace q27::capi {

thread_local std::string g_error;
float g_last_us = 0.f;

// Whether the process's CUDA context is lost: after a fault, or a reset of a GPU engine by the driver (a job that
// hung), every call returns the sticky error, the creation of a stream too. (No device or driver: nothing to lose.)
bool cuda_lost() {
  cudaStream_t s;
  cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  if (e == cudaSuccess) {
    e = cudaStreamSynchronize(s);
    cudaStreamDestroy(s);
  }
  return e != cudaSuccess && e != cudaErrorNoDevice && e != cudaErrorInsufficientDriver &&
         e != cudaErrorInitializationError && e != cudaErrorStartupFailure && e != cudaErrorMemoryAllocation;
}

}  // namespace q27::capi

extern "C" {

const char* q27_last_error() { return g_error.c_str(); }
float q27t_last_us() { return g_last_us; }

// ---------------------------------------------------------------- videos

// Videos: the container's video track (no CUDA): out [6] = codec (VideoCodec), width, height (upright: a rotated
// video's turned), frames, frames
// per second, frames an edit list leaves out at the start. -3: the file cannot be used (q27_last_error).
int q27_video_probe(const uint8_t* data, int64_t n, double* out) {
  return guard([&] {
    const VideoTrack t = video_demux(data, size_t(n));
    const double v[6] = {double(t.codec), double(t.display_width()), double(t.display_height()), double(t.frames()),
                         t.fps, double(t.skip_front)};
    std::memcpy(out, v, sizeof v);
  });
}

// Device memory decoding a video's frames from `first` on to out_w x out_h takes (video_memory; the parser on the
// CPU, no decoder): out [4] = bytes, sessions, bytes per session, decode surfaces. -3: the file cannot be used.
int q27_video_memory(const uint8_t* data, int64_t n, int out_w, int out_h, int sessions, int first, double* out) {
  return guard([&] {
    const VideoMemory v = video_memory(data, size_t(n), out_w, out_h, sessions, first);
    const double r[4] = {double(v.bytes), double(v.sessions), double(v.per_session), double(v.surfaces)};
    std::memcpy(out, r, sizeof r);
  });
}

// Frames want[n_want] (ascending) of a video, decoded on NVDEC and resized on the GPU to out_w x out_h (0: their
// size; PIL's bicubic), as RGB [h][w][3] uint8 into out (host), one after another. sessions: parallel decoders
// (0: one per NVDEC engine). stats [5] = frames presented, pictures decoded, sessions, setup ms, total ms.
// -4: the decode failed and took the CUDA context with it; only a new process can use the GPU again.
int q27_video_frames(const uint8_t* data, int64_t n, const int32_t* want, int n_want, int out_w, int out_h, int sessions,
                     uint8_t* out, double* stats) {
  const int rc = guard([&] {
    const VideoDecodeStats st = video_frames(data, size_t(n), std::vector<int>(want, want + n_want), out_w, out_h, out,
                                             sessions);
    const double v[5] = {double(st.presented), double(st.decoded), double(st.sessions), st.setup_ms, st.total_ms};
    std::memcpy(stats, v, sizeof v);
  });
  return rc == -1 && cuda_lost() ? -4 : rc;
}

// ---------------------------------------------------------------- kernels (tests)

int q27t_rmsnorm(const float* x, const bf16* w, int T, int D, float eps, int zc, float* out) {
  return kernel([&] { rmsnorm(x, w, T, D, eps, zc != 0, out, ts()); });
}
int q27t_embed_gather(const bf16* table, const int32_t* ids, int T, int D, float* out) {
  return kernel([&] { embed_gather(table, ids, T, D, out, ts()); });
}
int q27t_quant_fp4(const float* x, int M, int K, float input_scale, uint8_t* q, uint8_t* sf) {
  return kernel([&] { quant_fp4(x, M, K, input_scale, q, sf, ts()); });
}
int q27t_quant_fp8(const float* x, int64_t n, float input_scale, uint8_t* q) {
  return kernel([&] { quant_fp8(x, n, input_scale, q, ts()); });
}
int q27t_silu_mul(const float* g, const float* u, int64_t n, float* out) {
  return kernel([&] { silu_mul(g, u, n, out, ts()); });
}
int q27t_linear_bf16(const float* x, const bf16* w, int T, int N, int K, float* out) {
  return kernel([&] { linear_bf16(x, w, T, N, K, out, ts()); });
}
int q27t_silu_mul_quant_fp4(const float* g, const float* u, int64_t ld, int T, int I, float in_scale, uint8_t* q,
                            uint8_t* sf) {
  return kernel([&] { silu_mul_quant_fp4(g, u, ld, T, I, in_scale, q, sf, ts()); });
}
int q27t_silu_mul_quant_fp4_bf16(const bf16* g, const bf16* u, int64_t ld, int T, int I, float in_scale, uint8_t* q,
                                 uint8_t* sf) {
  return kernel([&] { silu_mul_quant_fp4(g, u, ld, T, I, in_scale, q, sf, ts()); });
}
int q27t_silu_mul_quant_fp4_glu(const float* gu, int T, int I, float ag, float au, float in_scale, uint8_t* q,
                                uint8_t* sf) {
  return kernel([&] { silu_mul_quant_fp4_glu(gu, T, I, ag, au, in_scale, q, sf, ts()); });
}
int q27t_silu_mul_quant_fp4_glu_bf16(const bf16* gu, int T, int I, float ag, float au, float in_scale, uint8_t* q,
                                     uint8_t* sf) {
  return kernel([&] { silu_mul_quant_fp4_glu(gu, T, I, ag, au, in_scale, q, sf, ts()); });
}
int q27t_gemm_fp4_bf16(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* b, const uint8_t* b_sf,
                       float alpha, bf16* d) {
  return kernel([&] { gemm_fp4_bf16(M, N, K, a, a_sf, b, b_sf, alpha, d, ts()); });
}
int q27t_linear_bf16_pair(const float* x, const bf16* wa, const bf16* wb, int T, int N, int K, float* oa, float* ob) {
  return kernel([&] { linear_bf16_pair(x, wa, wb, T, N, K, oa, ob, ts()); });
}
int q27t_swizzle_sf(const uint8_t* src, int rows, int kblocks, uint8_t* dst) {
  return kernel([&] { swizzle_sf(src, rows, kblocks, dst, ts()); });
}
int q27t_swizzle_sf_glu(const uint8_t* src, int rows, int kblocks, uint8_t* dst, int half) {
  return kernel([&] { swizzle_sf(src, rows, kblocks, dst, ts(), half); });
}
int64_t q27t_sf_bytes(int64_t rows, int64_t kblocks) { return sf_bytes(rows, kblocks); }
int q27t_gemm_fp4(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* b, const uint8_t* b_sf,
                  float alpha, const float* c, float beta, float* d) {
  return kernel([&] { gemm_fp4(M, N, K, a, a_sf, b, b_sf, alpha, c, beta, d, ts()); });
}
int q27t_gemm_fp4_glu(int M, int I, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* gate_up,
                      const uint8_t* gate_up_sf, float alpha_gate, float alpha_up, float out_scale, uint8_t* q,
                      uint8_t* q_sf) {
  return kernel([&] { gemm_fp4_glu(M, I, K, a, a_sf, gate_up, gate_up_sf, alpha_gate, alpha_up, out_scale, q, q_sf, ts()); });
}
int q27t_gemm_fp8(int M, int N, int K, const uint8_t* a, const uint8_t* b, float alpha, const float* c, float beta,
                  float* d) {
  return kernel([&] { gemm_fp8(M, N, K, a, b, alpha, c, beta, d, ts()); });
}
int q27t_gemm_fp8_scaled(int M, int N, int K, const uint8_t* a, const float* ascale, const uint8_t* b,
                         const float* wscale, const float* c, float beta, float* d) {
  return kernel([&] { gemm_fp8_scaled(M, N, K, a, ascale, b, wscale, c, beta, d, ts()); });
}
int q27t_skinny_fp8_scaled(int M, int N, int K, const uint8_t* a, const float* ascale, const uint8_t* w,
                           const float* wscale, const float* c, float beta, float* d, void* ws, size_t ws_bytes) {
  return kernel([&] { skinny_fp8_scaled(M, N, K, a, ascale, w, wscale, c, beta, d, ws, ws_bytes, ts()); });
}
int q27t_quant_fp8_rows(const float* x, int64_t ld, int T, int K, uint8_t* q, float* scale) {
  return kernel([&] { quant_fp8_rows(x, ld, T, K, q, scale, ts()); });
}
int q27t_silu_mul_quant_fp8_rows(const float* g, const float* u, int64_t ld, int T, int I, uint8_t* q, float* scale) {
  return kernel([&] { silu_mul_quant_fp8_rows(g, u, ld, T, I, q, scale, ts()); });
}
int q27t_quant_q8_1(const float* x, int64_t ld, int T, int K, int8_t* q, float2* ds) {
  return kernel([&] { quant_q8_1(x, ld, T, K, q, ds, ts()); });
}
int q27t_silu_mul_quant_q8_1(const float* g, const float* u, int64_t ld, int T, int I, int8_t* q, float2* ds) {
  return kernel([&] { silu_mul_quant_q8_1(g, u, ld, T, I, q, ds, ts()); });
}
int q27t_gg_tile(const uint8_t* src, int type, int rows, int K, int64_t src_row_bytes, uint8_t* dst) {
  return kernel([&] { gg_tile(src, GgType(type), rows, K, src_row_bytes, dst, ts()); });
}
int q27t_gemm_gg(int type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
                float beta, float* d) {
  return kernel([&] { gemm_gg(GgType(type), M, N, K, a, ds, w, c, beta, d, ts()); });
}
int q27t_gg_dequant(int type, const uint8_t* src, int rows, int K, int64_t src_row_bytes, bf16* out) {
  return kernel([&] { gg_dequant(GgType(type), src, rows, K, src_row_bytes, out, ts()); });
}
int q27t_quant_q8_1_vtiled(const float* x, int64_t ld, int T, int8_t* q, float2* ds) {
  return kernel([&] { quant_q8_1_vtiled(x, ld, T, q, ds, ts()); });
}
int64_t q27t_gg_tiled_bytes(int type, int64_t N, int64_t K) { return gg_tiled_bytes(GgType(type), N, K); }
int q27t_skinny_gg(int type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
                   float beta, float* d, void* ws, size_t ws_bytes) {
  return kernel([&] { skinny_gg(GgType(type), M, N, K, a, ds, w, c, beta, d, ws, ws_bytes, ts()); });
}
int q27t_dequant_fp8_rows(const uint8_t* w, const float* scale, int rows, int K, bf16* out) {
  return kernel([&] { dequant_fp8_rows(w, scale, rows, K, out, ts()); });
}
int q27t_skinny_fp4(int M, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* w, const uint8_t* w_sf,
                    float alpha, const float* c, float beta, float* d, void* ws, size_t ws_bytes) {
  return kernel([&] { skinny_fp4(M, N, K, a, a_sf, w, w_sf, AlphaSegments::one(alpha), c, beta, d, ws, ws_bytes, ts()); });
}
// W4A4x2 activations (Q27_ACT_A4X2): T tokens, the second term of token t at row a2row + t of a (a_sf swizzled for
// all rows); d = c + alpha * first + alpha * second (c may be null).
int q27t_skinny_fp4_x2(int T, int N, int K, const uint8_t* a, const uint8_t* a_sf, const uint8_t* w, const uint8_t* w_sf,
                       float alpha, const float* c, float* d, void* ws, size_t ws_bytes, int a2row) {
  return kernel([&] {
    skinny_fp4(2 * T, N, K, a, a_sf, w, w_sf, AlphaSegments::one(alpha), c, c ? 1.f : 0.f, d, ws, ws_bytes, ts(), T, a2row);
  });
}
int q27t_skinny_fp8(int M, int N, int K, const uint8_t* a, const uint8_t* w, float alpha, const float* c, float beta,
                    float* d, void* ws, size_t ws_bytes) {
  return kernel([&] { skinny_fp8(M, N, K, a, w, AlphaSegments::one(alpha), c, beta, d, ws, ws_bytes, ts()); });
}
// Microbenchmark: average time (us) of `iters` calls, cycling through `nbuf` weight copies spaced
// w_stride / sf_stride bytes apart (to defeat L2). fp4 != 0: skinny_fp4, else skinny_fp8; many != 0: the many-row
// GEMM (gemm_fp4 / gemm_fp8) instead.
int q27t_bench_gemm(int fp4, int many, int M, int N, int K, const uint8_t* a, const uint8_t* a_sf,
                    const uint8_t* w, const uint8_t* w_sf, int64_t w_stride, int64_t sf_stride, int nbuf, int iters,
                    float* d, void* ws, size_t ws_bytes, float* us) {
  return kernel([&] {
    cudaEvent_t e0, e1;
    Q27_CUDA(cudaEventCreate(&e0));
    Q27_CUDA(cudaEventCreate(&e1));
    auto run = [&](int i) {
      const uint8_t* wi = w + (i % nbuf) * w_stride;
      const uint8_t* si = w_sf ? w_sf + (i % nbuf) * sf_stride : nullptr;
      if (fp4 && many) gemm_fp4(M, N, K, a, a_sf, wi, si, 1.f, nullptr, 0.f, d, ts());
      else if (many) gemm_fp8(M, N, K, a, wi, 1.f, nullptr, 0.f, d, ts());
      else if (fp4) skinny_fp4(M, N, K, a, a_sf, wi, si, AlphaSegments::one(1.f), nullptr, 0.f, d, ws, ws_bytes, ts());
      else skinny_fp8(M, N, K, a, wi, AlphaSegments::one(1.f), nullptr, 0.f, d, ws, ws_bytes, ts());
    };
    for (int i = 0; i < std::max(nbuf, iters); i++) run(i);  // warm-up (clocks, L2 state)
    Q27_CUDA(cudaEventRecord(e0, ts()));
    for (int i = 0; i < iters; i++) run(i);
    Q27_CUDA(cudaEventRecord(e1, ts()));
    Q27_CUDA(cudaEventSynchronize(e1));
    float ms = 0;
    Q27_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    *us = 1000.f * ms / iters;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  });
}
// The same for skinny_gg (tiled GGUF weights, nbuf copies w_stride bytes apart), gemm_gg for M > 64.
int q27t_bench_gg(int type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, int64_t w_stride,
                  int nbuf, int iters, float* d, void* ws, size_t ws_bytes, float* us) {
  return kernel([&] {
    cudaEvent_t e0, e1;
    Q27_CUDA(cudaEventCreate(&e0));
    Q27_CUDA(cudaEventCreate(&e1));
    auto run = [&](int i) {
      if (M > 64) gemm_gg(GgType(type), M, N, K, a, ds, w + (i % nbuf) * w_stride, nullptr, 0.f, d, ts());
      else skinny_gg(GgType(type), M, N, K, a, ds, w + (i % nbuf) * w_stride, nullptr, 0.f, d, ws, ws_bytes, ts());
    };
    for (int i = 0; i < std::max(nbuf, iters); i++) run(i);
    // replayed as one CUDA graph, as the engine's decode steps run (no per-launch host cost)
    Q27_CUDA(cudaStreamSynchronize(ts()));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Q27_CUDA(cudaStreamBeginCapture(ts(), cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < iters; i++) run(i);
    Q27_CUDA(cudaStreamEndCapture(ts(), &graph));
    Q27_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    Q27_CUDA(cudaGraphLaunch(exec, ts()));
    Q27_CUDA(cudaEventRecord(e0, ts()));
    Q27_CUDA(cudaGraphLaunch(exec, ts()));
    Q27_CUDA(cudaEventRecord(e1, ts()));
    Q27_CUDA(cudaEventSynchronize(e1));
    float ms = 0;
    Q27_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    *us = 1000.f * ms / iters;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  });
}
int q27t_skinny_bf16(int M, int N, int K, const bf16* a, const bf16* w, float* d, void* ws, size_t ws_bytes) {
  return kernel([&] { skinny_bf16(M, N, K, a, w, 1.f, nullptr, 0.f, d, ws, ws_bytes, ts()); });
}
int q27t_skinny_fp4_a4x2(int M, int N, int K, const uint8_t* q, const uint8_t* q_sf, const uint8_t* w,
                         const uint8_t* w_sf, float alpha, float* d) {
  return kernel([&] { skinny_fp4_a4x2(M, N, K, q, q_sf, w, w_sf, alpha, d, ts()); });
}
int q27t_quant_fp4x2(const float* x, const bf16* w, int M, int K, float eps, float input_scale, uint8_t* q,
                     uint8_t* sf) {
  return kernel([&] { quant_fp4x2(x, w, M, K, eps, input_scale, q, sf, ts()); });
}
int q27t_gemm_bf16(int M, int N, int K, const bf16* a, const bf16* w, float* d) {
  return kernel([&] { gemm_bf16(M, N, K, a, w, 1.f, nullptr, 0.f, d, ts()); });
}
// The general form (C, beta).
int q27t_gemm_bf16_ex(int M, int N, int K, const bf16* a, const bf16* w, float alpha, const float* c, float beta,
                      float* d) {
  return kernel([&] { gemm_bf16(M, N, K, a, w, alpha, c, beta, d, ts()); });
}
int q27t_topk_rows(const float* logits, int T, int V, int k, float* vals, int32_t* ids) {
  return kernel([&] { topk_rows(logits, T, V, k, vals, ids, ts()); });
}
int q27t_logsoftmax_topk(const float* logits, int T, int V, int k, int32_t* ids, float* logp) {
  return kernel([&] { logsoftmax_topk(logits, T, V, k, ids, logp, ts()); });
}
int q27t_sample(const float* logits, int T, int V, float temperature, int top_k, float top_p, const float* uniform,
                int32_t* out, float min_p, uint32_t* counts, float presence, float frequency) {
  return kernel([&] {
    sample(logits, T, V, temperature, top_k, top_p, uniform, out, ts(), min_p, Penalty{counts, presence, frequency});
  });
}

}  // extern "C"

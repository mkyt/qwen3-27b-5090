// The shared delta-rule kernels (common/gdn.cuh) instantiated for Qwen4-35B-A3B: only the chunked and the recurrent
// rule (the pre / post processing is Qwen4's own, kernels.cu: sigmoid output gate, tiled value heads, GGUF weights).
#include "gdn.cuh"
#include "ops.h"
#include "qwen4.h"

namespace q27 {
template void gdn_recurrent<Qwen4_35B_A3B>(const float*, const float*, const float*, const float*, const float*, int,
                                           float*, float*, cudaStream_t);
template void gdn_recurrent_to<Qwen4_35B_A3B>(const float*, const float*, const float*, const float*, const float*,
                                              int, int64_t, const float*, float*, int64_t, int, float*, cudaStream_t);
template size_t gdn_chunk_ws_bytes<Qwen4_35B_A3B>(int);
template void gdn_chunked<Qwen4_35B_A3B>(const float*, const float*, float*, const float*, const float*, int, int,
                                         float*, float*, void*, cudaStream_t);

namespace {
using M4 = Qwen4_35B_A3B;
__global__ void __launch_bounds__(256) gdn_recurrent_lanes_kernel(const float* q, const float* k, const float* v,
                                                                  const float* g, const float* beta, qw4::GdnLanes L,
                                                                  float* o) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.z;
  const int64_t r = L.r0[z];
  gdn_recurrent_body<M4, true>(q + r * M4::kKHeads * M4::kKDim, k + r * M4::kKHeads * M4::kKDim,
                               v + r * M4::kVHeads * M4::kVDim, g + r * M4::kVHeads, beta + r * M4::kVHeads, L.k[z],
                               L.ssm[z], nullptr, o + r * M4::kVHeads * M4::kVDim);
}
__global__ void __launch_bounds__(256) gdn_recurrent_commit_lanes_kernel(const float* q, const float* k, const float* v,
                                                                         const float* g, const float* beta,
                                                                         int64_t in_stride, int64_t stride, int layers,
                                                                         qw4::CommitSsmLanes L) {
  pdl_trigger();
  pdl_wait();
  const int layer = blockIdx.z % layers, z = blockIdx.z / layers;
  const int64_t tk = int64_t(layer) * in_stride + L.r0[z];
  float* st = L.ssm[z] + int64_t(layer) * stride;
  gdn_recurrent_body<M4, false>(q + tk * M4::kKHeads * M4::kKDim, k + tk * M4::kKHeads * M4::kKDim,
                                v + tk * M4::kVHeads * M4::kVDim, g + tk * M4::kVHeads, beta + tk * M4::kVHeads, L.m[z],
                                st, st, nullptr);
}
}  // namespace

void qw4::gdn_recurrent_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                              const GdnLanes& L, float* o, cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(gdn_recurrent_lanes_kernel, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q, k, v, g, beta,
             L, o);
  Q27_CUDA(cudaGetLastError());
}

void qw4::gdn_recurrent_commit_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                                     int64_t in_stride, int64_t stride, int layers, const CommitSsmLanes& L,
                                     cudaStream_t s) {
  if (L.n == 0 || layers == 0) return;
  launch_pdl(gdn_recurrent_commit_lanes_kernel, dim3(M4::kVHeads, M4::kVDim / kCols, layers * L.n), dim3(256), 0, s, q,
             k, v, g, beta, in_stride, stride, layers, L);
  Q27_CUDA(cudaGetLastError());
}
}  // namespace q27

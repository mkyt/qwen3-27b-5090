// RMSNorm of the hidden state fused with the next GEMM's activation quantization: a kernel template on the model
// type M (its hidden size). Explicit instantiations: Q27_INSTANTIATE_NORM(M) inside namespace q27, in the one
// translation unit of the model's library that includes this file (models/<model>/norm.cu): it holds definitions.
#pragma once

#include <cuda_fp8.h>

#include "common.h"
#include "kernels.h"
#include "kernels_dev.cuh"
#include "launch.cuh"
#include "q8_1.cuh"

namespace q27 {
namespace {

// Block per token, one thread per 16 elements of the hidden state: zero-centered RMSNorm, then
// optionally the fp32 result and the quantized activation for the next GEMM. kRows: QuantOut::kFp8Row (its own
// instantiation: the block-wide maximum stays out of the other kinds' code).
template <class M, bool kRows, bool kX2 = false>
__global__ void rmsnorm_quant_kernel(const float* x, const bf16* w, float eps, float* out, QuantOut qo, bf16* cap,
                                     int cap_ld, float* rstd) {
  pdl_trigger();
  constexpr int D = M::kHidden;
  const int t = blockIdx.x, kb = threadIdx.x;
  uint4 wraw[2];  // the weights (16 bf16) are loaded before the PDL wait
  wraw[0] = __ldg(reinterpret_cast<const uint4*>(w + kb * 16));
  wraw[1] = __ldg(reinterpret_cast<const uint4*>(w + kb * 16 + 8));
  const bf16* wv = reinterpret_cast<const bf16*>(wraw);
  pdl_wait();
  float v[16];
  load16(x + int64_t(t) * D + kb * 16, v);
  if (cap) {
    uint32_t packed[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      __nv_bfloat162 b2 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
      packed[j] = *reinterpret_cast<uint32_t*>(&b2);
    }
    uint4* o = reinterpret_cast<uint4*>(cap + int64_t(t) * cap_ld + kb * 16);
    o[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    o[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  float r = rsqrtf(block_sum(ss) / D + eps);
  if (rstd && kb == 0) rstd[t] = r;
#pragma unroll
  for (int j = 0; j < 16; j++) v[j] = v[j] * r * (1.f + __bfloat162float(wv[j]));
  if (out) {
    float4* o = reinterpret_cast<float4*>(out + int64_t(t) * D + kb * 16);
#pragma unroll
    for (int j = 0; j < 4; j++) o[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
  }
  if constexpr (kRows) {
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(v[j]));
    const float rs = fp8_row_scale(block_max(am));
    if (kb == 0) qo.scale[t] = rs;
    store_fp8x16(v, rs, qo.q + int64_t(t) * D + kb * 16);
  } else if (qo.kind == QuantOut::kFp4) {
    if constexpr (kX2)
      quant_block16_x2(v, qo.in_scale, t, kb, D, qo.q, qo.sf, qo.row2);
    else
      quant_block16(v, qo.in_scale, t, kb, D, qo.q, qo.sf);
  } else if (qo.kind == QuantOut::kQ8_1) {
    quant_q8_1_16(v, reinterpret_cast<int8_t*>(qo.q) + int64_t(t) * D + kb * 16,
                  reinterpret_cast<float2*>(qo.scale) + int64_t(t) * (D / kQ8Block) + kb / 2, kb % 2 == 0);
  } else if (qo.kind == QuantOut::kFp8) {
    uint32_t packed[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 16; j++) packed[j / 4] |= uint32_t(to_fp8(v[j], qo.in_scale)) << (8 * (j % 4));
    *reinterpret_cast<uint4*>(qo.q + int64_t(t) * D + kb * 16) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  }
}

}  // namespace

template <class M>
void rmsnorm_quant(const float* x, const bf16* w, int T, float eps, float* out, QuantOut q, cudaStream_t s, bf16* cap,
                   int cap_ld, float* rstd) {
  if (T == 0) return;
  if (q.kind == QuantOut::kFp8Row)
    launch_pdl(rmsnorm_quant_kernel<M, true>, dim3(T), dim3(M::kHidden / 16), 0, s, x, w, eps, out, q, cap, cap_ld, rstd);
  else if (q.kind == QuantOut::kFp4 && q.row2 > 0)
    launch_pdl(rmsnorm_quant_kernel<M, false, true>, dim3(T), dim3(M::kHidden / 16), 0, s, x, w, eps, out, q, cap, cap_ld,
               rstd);
  else
    launch_pdl(rmsnorm_quant_kernel<M, false>, dim3(T), dim3(M::kHidden / 16), 0, s, x, w, eps, out, q, cap, cap_ld, rstd);
  Q27_CUDA(cudaGetLastError());
}

#define Q27_INSTANTIATE_NORM(M) \
template void rmsnorm_quant<M>(const float*, const bf16*, int, float, float*, QuantOut, cudaStream_t, bf16*, int, \
    float*);

}  // namespace q27

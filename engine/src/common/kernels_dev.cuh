// Device helpers of the elementwise kernels (kernels.cu) and of the model-templated norm (norm.cuh): block
// reductions, 16-element loads, NVFP4 / FP8 quantization of a thread's 16 values. Internal linkage: each translation
// unit that includes this file has its own copy.
#pragma once

#include <cuda_fp8.h>

#include "kernels.h"

namespace q27 {
namespace {

constexpr int kThreads = 256;

__device__ float block_sum(float v) {
  __shared__ float red[32];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();  // red may still be read by a previous call
  if (lane == 0) red[warp] = v;
  __syncthreads();
  int nw = blockDim.x / 32;
  v = lane < nw ? red[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ float block_max(float v) {
  __shared__ float red[32];
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();  // red may still be read by a previous call
  if (lane == 0) red[warp] = v;
  __syncthreads();
  int nw = blockDim.x / 32;
  v = lane < nw ? red[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// The scale of a row of the dynamic per-token FP8 quantization (QuantOut::kFp8Row) from its absolute maximum.
__device__ __forceinline__ float fp8_row_scale(float amax) { return amax > 0.f ? amax / 448.f : 1.f; }

__device__ uint8_t cvt_e2m1x2(float even, float odd) {
  uint16_t r;
  asm("{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(odd), "f"(even));
  return uint8_t(r);
}


// NVFP4 quantization of one 16-element block (row m, k-block kb) of a [M][K] activation.
__constant__ float kE2m1Values[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ void quant_block16(const float* v, float input_scale, int m, int kb, int K, uint8_t* q, uint8_t* sf) {
  int kblocks = K / 16;
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
  float gs = 1.f / input_scale;
  __nv_fp8_storage_t sfq = __nv_cvt_float_to_fp8(gs * amax / 6.f, __NV_SATFINITE, __NV_E4M3);
  float sff = float(__half(__nv_cvt_fp8_to_halfraw(sfq, __NV_E4M3)));
  float inv = sff != 0.f ? gs / sff : 0.f;
  uint32_t packed[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; j++) packed[j / 4] |= uint32_t(cvt_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * (j % 4));
  *reinterpret_cast<uint2*>(q + int64_t(m) * (K / 2) + kb * 8) = make_uint2(packed[0], packed[1]);
  sf[sf_offset(m, kb, kblocks)] = sfq;
}

// The same block in two terms (W4A4x2): the first exactly as quant_block16, then the quantization of what it left
// (same global scale) as row m + row2 (skinny_a4x2.cu's quant_fp4x2 arithmetic).
// The values of two e2m1 codes (low nibble: .x), exact in f16 (hardware conversion: a table in constant memory
// serializes when a warp's codes differ).
__device__ __forceinline__ float2 e2m1x2_to_float2(uint8_t codes) {
  uint32_t r;
  asm("{ .reg .b8 lo;\n  cvt.u8.u16 lo, %1;\n  cvt.rn.f16x2.e2m1x2 %0, lo; }\n" : "=r"(r) : "h"(uint16_t(codes)));
  return __half22float2(*reinterpret_cast<const __half2*>(&r));
}

__device__ void quant_block16_x2(const float* in, float input_scale, int m, int kb, int K, uint8_t* q, uint8_t* sf,
                                 int row2) {
  const int kblocks = K / 16;
  const float gs = 1.f / input_scale;
  // What the first term leaves is v - c * sff / gs: the division by gs (the same for every element) as a multiply
  // by its reciprocal and one FMA correction (Markstein), the correctly rounded quotient without 16 divisions.
  const float rgs = __frcp_rn(gs);
  float v[16];
#pragma unroll
  for (int j = 0; j < 16; j++) v[j] = in[j];
#pragma unroll
  for (int term = 0; term < 2; term++) {
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
    const __nv_fp8_storage_t sfq = __nv_cvt_float_to_fp8(gs * amax / 6.f, __NV_SATFINITE, __NV_E4M3);
    const float sff = float(__half(__nv_cvt_fp8_to_halfraw(sfq, __NV_E4M3)));
    const float inv = sff != 0.f ? gs / sff : 0.f;
    uint32_t packed[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint8_t codes = cvt_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv);
      packed[j / 4] |= uint32_t(codes) << (8 * (j % 4));
      if (term == 0) {
        const float2 c = e2m1x2_to_float2(codes);
        const float n0 = c.x * sff, n1 = c.y * sff;  // (exact: e2m1 times e4m3)
        float q0 = n0 * rgs, q1 = n1 * rgs;
        q0 = __fmaf_rn(__fmaf_rn(-q0, gs, n0), rgs, q0);
        q1 = __fmaf_rn(__fmaf_rn(-q1, gs, n1), rgs, q1);
        v[2 * j] -= q0;
        v[2 * j + 1] -= q1;
      }
    }
    const int64_t row = m + (term ? row2 : 0);
    *reinterpret_cast<uint2*>(q + row * (K / 2) + kb * 8) = make_uint2(packed[0], packed[1]);
    sf[sf_offset(row, kb, kblocks)] = sfq;
  }
}

__device__ __forceinline__ void load16(const bf16* p, float* v) {
  const uint4* src = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const uint4 t = src[j];
    const uint32_t w[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
      v[8 * j + 2 * k] = f.x, v[8 * j + 2 * k + 1] = f.y;
    }
  }
}

__device__ __forceinline__ void load16(const float* p, float* v) {
  const float4* src = reinterpret_cast<const float4*>(p);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float4 t = src[j];
    v[4 * j] = t.x, v[4 * j + 1] = t.y, v[4 * j + 2] = t.z, v[4 * j + 3] = t.w;
  }
}

__device__ __forceinline__ uint8_t to_fp8(float x, float s) {
  return __nv_cvt_float_to_fp8(x / s, __NV_SATFINITE, __NV_E4M3);
}

// 16 values as e4m3(v / s) into 16 bytes at q (16-byte aligned).
__device__ __forceinline__ void store_fp8x16(const float* v, float s, uint8_t* q) {
  uint32_t packed[4] = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 16; j++) packed[j / 4] |= uint32_t(to_fp8(v[j], s)) << (8 * (j % 4));
  *reinterpret_cast<uint4*>(q) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

// One thread per 16-element block.

}  // namespace
}  // namespace q27

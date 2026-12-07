// KV cache values (KvType, kernels.h) shared by the models' attention kernels: E4M3 (FP8) values and NVFP4 rows of
// head_dim M::kHeadDim (head_dim / 2 bytes of e2m1 codes, dim 2i in the low nibble of byte i, then head_dim / 16 e4m3
// scales, one per 16 dims, x = e2m1 * scale, no global scale). E4M3 and e2m1 * e4m3 are exact in f16 (and E4M3 in
// BF16), so a kernel can convert a row to f16 / BF16 and run its 16-bit arithmetic on the same values.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "kernels.h"

namespace q27 {
namespace {

template <class T>
__device__ T to_kv(float x);
template <>
__device__ bf16 to_kv<bf16>(float x) {
  return __float2bfloat16(x);
}
template <>
__device__ uint8_t to_kv<uint8_t>(float x) {
  return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ float from_kv(bf16 x) { return __bfloat162float(x); }
__device__ float from_kv(uint8_t x) { return float(__half(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3))); }
__device__ float from_kv(__half x) { return __half2float(x); }
template <>
__device__ __half to_kv<__half>(float x) {
  return __float2half_rn(x);
}

__device__ __forceinline__ uint8_t cvt_e2m1x2(float even, float odd) {
  uint16_t r;
  asm("{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(odd), "f"(even));
  return uint8_t(r);
}
// Writes dim d (thread d of 256) of one NVFP4 row: the 16 dims of a scale block are 16 adjacent lanes.
template <class M>
__device__ __forceinline__ void store_fp4(uint8_t* row, float x, int d) {
  float a = fabsf(x);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  const __nv_fp8_storage_t sfq = __nv_cvt_float_to_fp8(a / 6.f, __NV_SATFINITE, __NV_E4M3);
  const float sf = float(__half(__nv_cvt_fp8_to_halfraw(sfq, __NV_E4M3)));
  const float inv = sf != 0.f ? 1.f / sf : 0.f;
  const float odd = __shfl_xor_sync(0xffffffffu, x, 1);
  if (d % 2 == 0) row[d / 2] = cvt_e2m1x2(x * inv, odd * inv);
  if (d % 16 == 0) row[M::kHeadDim / 2 + d / 16] = sfq;
}
// 32 NVFP4 values (16 bytes of codes w) with the scales of their two 16-dim blocks -> 16 f16 pairs.
// e2m1 * e4m3 has at most 5 significant bits and fits f16: exact (the NVFP4 cache feeds f16 MMAs).
__device__ __forceinline__ void fp4x32_to_f16(const uint32_t* w, uint32_t scales, uint32_t* out) {
  __half2 sc[2];
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const __half h = __half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(scales >> (8 * b)), __NV_E4M3));
    sc[b] = __halves2half2(h, h);
  }
#pragma unroll
  for (int i = 0; i < 16; i++) {
    uint32_t h;
    asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"((w[i / 4] >> (8 * (i % 4))) & 0xffu));
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h), sc[i / 8]);
    out[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
}
// 8 dims d0 .. d0 + 7 (d0 % 8 == 0) of an NVFP4 row as floats.
template <class M>
__device__ __forceinline__ void load8_fp4(const uint8_t* row, int d0, float* x) {
  const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(row + d0 / 2));
  const float sf = float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(__ldg(row + M::kHeadDim / 2 + d0 / 16)), __NV_E4M3)));
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t h;
    asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"((w >> (8 * i)) & 0xffu));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    x[2 * i] = f.x * sf, x[2 * i + 1] = f.y * sf;
  }
}
// 8 dims d0 .. d0 + 7 (d0 % 8 == 0) of an NVFP4 row as f16 (exact), 4 half2 words.
template <class M>
__device__ __forceinline__ uint4 load8_fp4_h(const uint8_t* row, int d0) {
  const uint32_t w = *reinterpret_cast<const uint32_t*>(row + d0 / 2);
  const __half h = __half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(row[M::kHeadDim / 2 + d0 / 16]), __NV_E4M3));
  const __half2 sc = __halves2half2(h, h);
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t c;
    asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(c) : "r"((w >> (8 * i)) & 0xffu));
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&c), sc);
    o[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
// 8 E4M3 values (two words) as f16 (exact), 4 half2 words.
__device__ __forceinline__ uint4 fp8x8_to_f16(uint2 w) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint16_t b = uint16_t(((i < 2 ? w.x : w.y) >> (16 * (i % 2))) & 0xffffu);
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(b), __NV_E4M3);
    o[i] = uint32_t(h.x) | (uint32_t(h.y) << 16);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

}  // namespace
}  // namespace q27

// q8_1 activations for GGUF block weights (Phase G): llama.cpp's quantize_q8_1 on CUDA. Per block of 32
// elements d = amax / 127, q = roundf(x / d) (halves away from zero, 0 for an all-zero block); the GEMMs use
// d rounded to f16 (block_q8_1's ds.x). ds[t][b] = (d16, d16 * sum q): the second is what a K-quant's
// minimum multiplies (dmin * m * sum of the block's dequantized activations). reference/qwen27b/quant.py
// quant_act_q8_1 has the same values.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace q27 {

constexpr int kQ8Block = 32;

// 16 elements of one thread; the block's other 16 are in the thread lane ^ 1 (the even lane holds the first
// half; both lanes must call this, as every lane of the warp: full-warp shuffles). q: this thread's 16 bytes; ds:
// the block's pair, written by the even lane (q null: nothing written).
__device__ __forceinline__ void quant_q8_1_16(const float* v, int8_t* q, float2* ds, bool even) {
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(v[j]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  const float d = am / 127.f;
  int sum = 0;
  uint32_t packed[4] = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int c = am == 0.f ? 0 : int(roundf(v[j] / d));
    sum += c;
    packed[j / 4] |= uint32_t(uint8_t(int8_t(c))) << (8 * (j % 4));
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  if (!q) return;
  *reinterpret_cast<uint4*>(q) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  if (even) {
    const float d16 = __half2float(__float2half_rn(d));
    *ds = make_float2(d16, d16 * float(sum));
  }
}

}  // namespace q27

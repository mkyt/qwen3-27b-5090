// Projection weights on the GPU in the formats the GEMM kernels take: FP8, NVFP4 (scale factors in the CUTLASS SM1xx
// swizzled layout) and GGUF blocks (tiled). A model's loader fills them (models/<model>/weights.cc).
#pragma once

#include <cstdint>

#include "kernels.h"

namespace q27 {

struct LinearFp8 {
  const uint8_t* w = nullptr;  // e4m3 [out][in]
  float w_scale = 0.f, in_scale = 0.f;
  int out = 0, in = 0;
  AlphaSegments alpha;  // in_scale * w_scale per output range (several for a fused projection)
  // Per-output-channel weight scales [out] (compressed-tensors FP8 "channel" weights, e.g. unsloth's and Red Hat's
  // checkpoints): the activations are then quantized per token at run time (QuantOut::kFp8Row) and w_scale,
  // in_scale are unused (alpha 1).
  const float* w_scales = nullptr;
};

struct LinearFp4 {
  const uint8_t* w = nullptr;   // packed e2m1 [out][in/2]
  const uint8_t* sf = nullptr;  // e4m3 scale factors, swizzled
  float w_scale2 = 0.f, in_scale = 0.f;
  int out = 0, in = 0;
  AlphaSegments alpha;  // in_scale * w_scale2 per output range
};

// GGUF block weights (Phase G) in the tiled layout (kernels.h gg_tile); the input is q8_1 (QuantOut::kQ8_1).
struct LinearGg {
  const uint8_t* w = nullptr;
  GgType type = GgType::kQ8_0;
  int out = 0, in = 0;
  bool vtiled = false;  // GDN ssm_out: the input columns are in llama.cpp's tiled value-head order
};

// A projection of the GDN / attention layers: FP8 (the nvidia checkpoint), NVFP4 (allfp4 checkpoints) or GGUF blocks.
struct LinearQ {
  LinearFp8 f8;
  LinearFp4 f4;
  LinearGg g;
  bool fp4 = false;
  bool dyn = false;  // FP8 with per-channel scales: the input is quantized per token (f8.w_scales)
  bool gg = false;   // GGUF blocks (g)
  float in_scale() const { return fp4 ? f4.in_scale : f8.in_scale; }
  int out() const { return gg ? g.out : fp4 ? f4.out : f8.out; }
  bool static8() const { return !fp4 && !dyn && !gg; }  // FP8 with a calibrated input scale (the producer may quantize)
};

}  // namespace q27

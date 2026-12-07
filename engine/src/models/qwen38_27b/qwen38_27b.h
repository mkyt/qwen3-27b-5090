// Qwen3.8-27B: the model type, its dimensions as the template argument of the shared kernels.
#pragma once

#include "common.h"

namespace q27 {

// Qwen3.8-27B (text). The loader checks config.json against these values.
struct Qwen38_27B {
  static constexpr int kHidden = 5120;
  static constexpr int kVocab = 248320;
  static constexpr int kLayers = 64;
  static constexpr int kInter = 17408;     // MLP intermediate
  static constexpr int kHeads = 24;        // attention query heads
  static constexpr int kKvHeads = 4;
  static constexpr int kHeadDim = 256;
  static constexpr int kRotaryDim = 64;    // partial RoPE: the first 64 dims of each head
  static constexpr float kRopeTheta = 1e7f;
  static constexpr float kEps = 1e-6f;
  static constexpr int kKHeads = 16;       // GDN key heads
  static constexpr int kVHeads = 48;       // GDN value heads
  static constexpr int kKDim = 128;
  static constexpr int kVDim = 128;
  static constexpr int kConvK = 4;
  static constexpr int kConvDim = 2 * kKHeads * kKDim + kVHeads * kVDim;  // 10240 = q | k | v
  static constexpr int kAttnEvery = 4;     // layer i is full attention when i % 4 == 3
  static constexpr bool is_attn(int layer) { return layer % kAttnEvery == kAttnEvery - 1; }
  static constexpr int kAttnLayers = kLayers / kAttnEvery;  // 16
  static constexpr int kGdnLayers = kLayers - kAttnLayers;  // 48
  static constexpr int kImagePad = 248056;  // <|image_pad|> (config.json image_token_id)
  static constexpr int kEndOfText = 248044;  // <|endoftext|>
  static constexpr int kImEnd = 248046;      // <|im_end|>
};

// The 27B's own host code (forward, loader, drafts, C API) names its dimensions unqualified through this namespace.
// Shared kernels take a model type instead.
namespace dims {
using M27 = Qwen38_27B;
constexpr int kHidden = M27::kHidden;
constexpr int kVocab = M27::kVocab;
constexpr int kLayers = M27::kLayers;
constexpr int kInter = M27::kInter;
constexpr int kHeads = M27::kHeads;
constexpr int kKvHeads = M27::kKvHeads;
constexpr int kHeadDim = M27::kHeadDim;
constexpr int kRotaryDim = M27::kRotaryDim;
constexpr float kRopeTheta = M27::kRopeTheta;
constexpr float kEps = M27::kEps;
constexpr int kKHeads = M27::kKHeads;
constexpr int kVHeads = M27::kVHeads;
constexpr int kKDim = M27::kKDim;
constexpr int kVDim = M27::kVDim;
constexpr int kConvK = M27::kConvK;
constexpr int kConvDim = M27::kConvDim;
constexpr int kAttnEvery = M27::kAttnEvery;
constexpr bool is_attn(int layer) { return M27::is_attn(layer); }
constexpr int kAttnLayers = M27::kAttnLayers;
constexpr int kGdnLayers = M27::kGdnLayers;
constexpr int kImagePad = M27::kImagePad;
constexpr int kEndOfText = M27::kEndOfText;
constexpr int kImEnd = M27::kImEnd;
}  // namespace dims

}  // namespace q27

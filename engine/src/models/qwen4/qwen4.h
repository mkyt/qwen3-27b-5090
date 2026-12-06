// Qwen4 (architecture qwen4exp): the model type of Qwen4-35B-A3B, its dimensions as the template argument of the
// shared kernels. See reference/qwen4/model.py for the computation.
#pragma once

#include <cstdint>

#include "common.h"

namespace q27 {

// Qwen4-35B-A3B (text). The loader checks the GGUF metadata against these values.
struct Qwen4_35B_A3B {
  static constexpr int kHidden = 2048;
  static constexpr int kVocab = 248320;
  static constexpr int kLayers = 40;        // (the GGUF's block_count 41 includes the MTP layer)
  static constexpr int kHc = 4;             // hyper-connection streams: the residual is kHc x kHidden
  static constexpr int kHcRank = 256;       // low rank of the gated residual
  static constexpr int kHcDown = kHcRank + kHc;  // down (256) | inject (4) rows of hc_*_down_inject
  static constexpr int kHcDownPad = 288;    // ... padded to a multiple of 32 (the dp4a GEMV of the GGUF GEMMs)
  // Sparse attention (QSA)
  static constexpr int kHeads = 16;
  static constexpr int kKvHeads = 2;
  static constexpr int kHeadDim = 256;
  static constexpr int kRotaryDim = 64;
  static constexpr float kRopeTheta = 1e7f;
  static constexpr float kEps = 1e-6f;
  static constexpr int kIdxHeads = 4;       // indexer query heads (one key head)
  static constexpr int kIdxDim = 128;
  static constexpr int kIdxTopK = 2048;     // cells selected (in groups of kGroup)
  static constexpr int kGroup = 4;          // indexer keys are pooled over groups of 4 tokens
  static constexpr int kSelGroups = kIdxTopK / kGroup;  // 512
  // Gated DeltaNet
  static constexpr int kKHeads = 16;
  static constexpr int kVHeads = 32;
  static constexpr int kKDim = 128;
  static constexpr int kVDim = 128;
  static constexpr int kConvK = 4;
  static constexpr int kConvDim = 2 * kKHeads * kKDim + kVHeads * kVDim;  // 8192 = q | k | v
  static constexpr int kAttnEvery = 4;      // layer i is sparse attention when i % 4 == 3
  static constexpr bool is_attn(int layer) { return layer % kAttnEvery == kAttnEvery - 1; }
  static constexpr int kAttnLayers = kLayers / kAttnEvery;  // 10
  static constexpr int kGdnLayers = kLayers - kAttnLayers;  // 30
  // MoE
  static constexpr int kExperts = 256;
  static constexpr int kExpertsUsed = 8;
  static constexpr int kExpertInter = 512;
  static constexpr int kSharedInter = 512;
  // n-gram embedding (PLE), added to the residual before layer kPleLayer
  static constexpr int kPleLayer = 1;
  static constexpr int kPleNgram = 3;       // 2- and 3-grams (also the dilation of the PLE conv)
  static constexpr int kPleHeadsPerNgram = 8;
  static constexpr int kPleHeads = 16;
  static constexpr int kPleHeadDim = 128;   // kPleHeads * kPleHeadDim = kHidden
  static constexpr int kPleConvK = 4;
  static constexpr int kPleHist = (kPleConvK - 1) * kPleNgram;  // 9 past positions of the dilated conv
  static constexpr int kPleEos = 248044;    // <|endoftext|>: n-grams do not reach across it
  static constexpr int64_t kPleRows = 160003584;
  static constexpr int kPleSeed = 1234;
  static constexpr int64_t kPleVocabBase = 10000000;
};

}  // namespace q27

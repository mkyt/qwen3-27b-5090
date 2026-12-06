// The shared full-attention layers kernels (common/attention.cuh) instantiated for Qwen3.8-27B.
#include "attention.cuh"
#include "qwen38_27b.h"

namespace q27 {
Q27_INSTANTIATE_ATTENTION(Qwen38_27B)
}  // namespace q27

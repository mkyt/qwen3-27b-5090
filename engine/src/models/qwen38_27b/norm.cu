// The shared RMSNorm + activation quantization kernels (common/norm.cuh) instantiated for Qwen3.8-27B.
#include "norm.cuh"
#include "qwen38_27b.h"

namespace q27 {
Q27_INSTANTIATE_NORM(Qwen38_27B)
}  // namespace q27

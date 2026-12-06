// The shared delta-rule kernels (common/gdn.cuh) instantiated for Qwen4-35B-A3B: only the chunked and the recurrent
// rule (the pre / post processing is Qwen4's own, kernels.cu: sigmoid output gate, tiled value heads, GGUF weights).
#include "gdn.cuh"
#include "qwen4.h"

namespace q27 {
template void gdn_recurrent<Qwen4_35B_A3B>(const float*, const float*, const float*, const float*, const float*, int,
                                           float*, float*, cudaStream_t);
template void gdn_recurrent_to<Qwen4_35B_A3B>(const float*, const float*, const float*, const float*, const float*,
                                              int, int64_t, const float*, float*, int64_t, int, float*, cudaStream_t);
template size_t gdn_chunk_ws_bytes<Qwen4_35B_A3B>(int);
template void gdn_chunked<Qwen4_35B_A3B>(const float*, const float*, float*, const float*, const float*, int, int,
                                         float*, float*, void*, cudaStream_t);
}  // namespace q27

// Shared helpers: error checking, logging.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include "check.h"

namespace q27 {

// The KV page pool cannot hold the running sequence's next positions (every cached checkpoint already
// evicted). Thrown before anything is launched, so the sequence is unchanged and the call can be
// retried once other sequences gave pages back (the C API returns -2).
struct KvFull : std::runtime_error {
  using std::runtime_error::runtime_error;
};
#if defined(__GNUC__)
void log(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#else
void log(const char* fmt, ...);
#endif

// Environment switches of the shared code (engine/src/common) are named QJET_*; model-specific ones keep the model's
// prefix (Qwen3.8-27B: Q27_). qjet_env returns the variable `name` (QJET_<x>), else its old name Q27_<x> (or `legacy`
// when given) with a one-time deprecation warning on stderr, else nullptr. Thread-safe; the lookup is a getenv or two.
const char* qjet_env(const char* name, const char* legacy = nullptr);

#define Q27_CUDA(call)                                                                        \
  do {                                                                                        \
    cudaError_t err_ = (call);                                                                \
    if (err_ != cudaSuccess)                                                                  \
      ::q27::fail(std::string(#call " failed: ") + cudaGetErrorString(err_) + " at " __FILE__ \
                  ":" + std::to_string(__LINE__));                                            \
  } while (0)

// Model types (Phase M): the shared kernels take the model's dimensions as a template argument, a struct of static
// constexpr members, so each model's kernels are compiled for its sizes (no runtime dimensions: unrolling, shared
// memory sizes and tiles stay compile-time). Model-specific variants go in `if constexpr` or specializations. The
// types live with their models (models/<model>/<model>.h); each model library instantiates the shared kernel
// templates (common/*.cuh) for its own type.

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }
inline int64_t round_up(int64_t a, int64_t b) { return ceil_div(a, b) * b; }

}  // namespace q27

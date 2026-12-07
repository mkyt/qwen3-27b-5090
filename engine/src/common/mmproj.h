// The vision tower of a llama.cpp mmproj GGUF (projector qwen3vl_merger): Qwen3.8-27B's and Qwen4-35B-A3B's (the
// same tower, vision.h; the merger's output is the language model's hidden size). The tensors are laid out in one
// device region and one pinned host region (the kHost weight matrices), so that a model plans them in its own pools
// (mmproj_bytes) or allocates them, and reads them in later (load_mmproj).
#pragma once

#include <string>

#include "vision.h"

namespace q27 {

// The mmproj GGUF of a model GGUF: QJET_MMPROJ, else the first mmproj*.gguf by name (mmproj-BF16 before -F16 / -F32)
// next to the model GGUF or in its parent directory. Fails when there is none.
std::string mmproj_file(const std::string& model_gguf);

// Checks an mmproj GGUF's header (the projector, the tower's dimensions, the merger's output out_hidden) and the
// types and sizes of its tensors, without reading them; fails with why not.
void mmproj_check(const std::string& path, int out_hidden);

struct MmprojBytes {
  size_t dev = 0;   // the small tensors, and the weight matrices but with kHost (BF16, or e4m3 + row scales)
  size_t host = 0;  // the weight matrices with kHost (BF16), else 0
};
MmprojBytes mmproj_bytes(int out_hidden, VisionMode mode);

// Reads the tower of path into dev and host (regions of mmproj_bytes; host pinned, read by the device through UVA)
// and points w at them: BF16 matrices as the GGUF has them, the F32 vectors rounded to BF16 (they are BF16 values
// widened), the patch embedding's two temporal halves interleaved into the checkpoint's [1152][3][2][16][16].
// kFp8 quantizes the matrices on the device through a small temporary. Synchronous.
void load_mmproj(const std::string& path, int out_hidden, VisionMode mode, void* dev, void* host, VisionWeights& w,
                 cudaStream_t s);

}  // namespace q27

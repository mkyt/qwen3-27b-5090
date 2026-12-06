// Reads tensors from a (sharded) safetensors checkpoint with pread, into caller-provided host memory. A path ending
// in ".gguf" opens a GGUF file (llama.cpp's format, v2 / v3) instead: its tensors by their GGUF names, dtype "GGML"
// with the ggml type id in `ggml`, the shape row-major (the reverse of GGUF's), and no config.json (gguf_meta() has the
// file's scalar metadata).
#pragma once

#include <map>
#include <string>
#include <vector>

#include "json.h"

namespace q27 {

struct TensorInfo {
  std::string dtype;            // "BF16", "F32", "F8_E4M3", "U8", ...
  std::vector<int64_t> shape;
  int fd = -1;                  // shard file
  int64_t offset = 0;           // absolute byte offset in the shard file
  int64_t nbytes = 0;
  int64_t file_size = 0;        // checked before a read; plans may use header-only files
  int ggml = -1;                // GGUF: the ggml type id
  int64_t row_bytes = 0;        // GGUF: bytes of a row (the last dimension) in its blocks

  int64_t numel() const;
};

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& dir);
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  const Json& config() const { return config_; }
  bool gguf() const { return gguf_; }
  const Json& gguf_meta() const { return meta_; }
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

  // Reads the whole tensor into dst (info(name).nbytes bytes).
  void read(const std::string& name, void* dst) const;
  // Reads a byte range of the tensor.
  void read_range(const std::string& name, int64_t begin, int64_t len, void* dst) const;
  // Advises the OS to drop a read range from the page cache (Linux; a no-op elsewhere): for data copied into memory
  // the process keeps (e.g. a pinned table), so that it does not take the RAM twice.
  void drop_cache(const std::string& name, int64_t begin, int64_t len) const;
  // The same for every tensor (after a load that keeps its own copies).
  void drop_cache_all() const;

 private:
  std::string dir_;
  Json config_;
  bool gguf_ = false;
  Json meta_;  // GGUF: key -> number / string / bool (arrays are skipped)
  void open_gguf(const std::string& path);
  std::vector<int> fds_;
  std::map<std::string, TensorInfo> tensors_;
};

}  // namespace q27

#include "mmproj.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <vector>

#include "check.h"
#include "common.h"
#include "fs.h"
#include "safetensors.h"

namespace q27 {

namespace {

constexpr int kGgmlF32 = 0, kGgmlBf16 = 30;
constexpr size_t kAlign = 256;
constexpr size_t kQuantTmp = size_t(8) << 20;  // (kFp8: the BF16 rows on the device at a time)

size_t align_up(size_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

uint16_t f32_to_bf16(float f) {  // (round to nearest even; the mmproj's F32 tensors are BF16 values widened)
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// The tower's tensors in the order they are laid out: a vector (F32 or BF16 -> BF16 on the device), a matrix (BF16
// [out][in]), or the patch embedding (two F32 halves).
enum class Kind { kVec, kMat, kPatch };
struct Item {
  Kind kind;
  std::string name;
  int out, in;  // (a vector: out values)
  const bf16** vec;
  VisionMat* mat;
};

std::vector<Item> items(int out_hidden, VisionWeights& V) {
  using namespace vdims;
  std::vector<Item> it;
  auto vec = [&](const std::string& n, int64_t len, const bf16** dst) { it.push_back({Kind::kVec, n, int(len), 1, dst, nullptr}); };
  auto mat = [&](const std::string& n, int out, int in, VisionMat& m) { it.push_back({Kind::kMat, n, out, in, nullptr, &m}); };
  it.push_back({Kind::kPatch, "v.patch_embd.weight", kHidden, kPatchDim, nullptr, &V.patch});
  vec("v.patch_embd.bias", kHidden, &V.patch_b);
  vec("v.position_embd.weight", int64_t(kPosSide) * kPosSide * kHidden, &V.pos);
  for (int i = 0; i < kDepth; i++) {
    const std::string b = "v.blk." + std::to_string(i) + ".";
    VisionBlock& B = V.blocks[i];
    vec(b + "ln1.weight", kHidden, &B.ln1_w), vec(b + "ln1.bias", kHidden, &B.ln1_b);
    mat(b + "attn_qkv.weight", 3 * kHidden, kHidden, B.qkv), vec(b + "attn_qkv.bias", 3 * kHidden, &B.qkv_b);
    mat(b + "attn_out.weight", kHidden, kHidden, B.proj), vec(b + "attn_out.bias", kHidden, &B.proj_b);
    vec(b + "ln2.weight", kHidden, &B.ln2_w), vec(b + "ln2.bias", kHidden, &B.ln2_b);
    mat(b + "ffn_up.weight", kInter, kHidden, B.fc1), vec(b + "ffn_up.bias", kInter, &B.fc1_b);
    mat(b + "ffn_down.weight", kHidden, kInter, B.fc2), vec(b + "ffn_down.bias", kHidden, &B.fc2_b);
  }
  vec("v.post_ln.weight", kHidden, &V.norm_w), vec("v.post_ln.bias", kHidden, &V.norm_b);
  mat("mm.0.weight", kMergedDim, kMergedDim, V.fc1), vec("mm.0.bias", kMergedDim, &V.fc1_b);
  mat("mm.2.weight", out_hidden, kMergedDim, V.fc2), vec("mm.2.bias", out_hidden, &V.fc2_b);
  return it;
}

// Where an item goes: offsets in the device / host regions (scale: kFp8's row scales).
struct Place {
  bool host = false;
  size_t off = 0, scale = 0;
};

std::vector<Place> layout(const std::vector<Item>& it, VisionMode mode, MmprojBytes& bytes) {
  std::vector<Place> out;
  for (const Item& x : it) {
    Place p;
    const size_t n = size_t(x.out) * x.in;
    if (x.kind == Kind::kVec || mode == VisionMode::kDevice) {
      p.off = bytes.dev, bytes.dev += align_up(n * 2);
    } else if (mode == VisionMode::kHost) {
      p.host = true, p.off = bytes.host, bytes.host += align_up(n * 2);
    } else {
      p.off = bytes.dev, bytes.dev += align_up(n);
      p.scale = bytes.dev, bytes.dev += align_up(size_t(x.out) * 4);
    }
    out.push_back(p);
  }
  return out;
}

void check_file(const SafeTensors& f, const std::string& path, int out_hidden) {
  using namespace vdims;
  Q27_CHECK(f.gguf(), path + ": not a GGUF file");
  const Json& m = f.gguf_meta();
  auto meta = [&](const std::string& k) {
    Q27_CHECK(m.has(k), path + ": no " + k);
    return m[k].as_int();
  };
  Q27_CHECK(m.has("clip.projector_type") && m["clip.projector_type"].as_str() == "qwen3vl_merger" &&
                meta("clip.vision.embedding_length") == kHidden && meta("clip.vision.block_count") == kDepth &&
                meta("clip.vision.attention.head_count") == kHeads &&
                meta("clip.vision.feed_forward_length") == kInter && meta("clip.vision.patch_size") == kPatchPixels &&
                meta("clip.vision.spatial_merge_size") == kMerge && meta("clip.vision.projection_dim") == out_hidden,
            path + ": not the vision tower of this model (projector qwen3vl_merger, 27 blocks 1152 wide, merger out " +
                std::to_string(out_hidden) + ")");
  VisionWeights V;
  for (const Item& x : items(out_hidden, V)) {
    const int64_t n = int64_t(x.out) * x.in;
    if (x.kind == Kind::kPatch) {
      for (const char* h : {"v.patch_embd.weight", "v.patch_embd.weight.1"}) {
        const TensorInfo& info = f.info(h);
        Q27_CHECK(info.ggml == kGgmlF32 && info.numel() == n / 2, std::string(h) + ": expected F32 [1152][3][16][16]");
      }
    } else if (x.kind == Kind::kVec) {
      const TensorInfo& info = f.info(x.name);
      Q27_CHECK(info.numel() == n && (info.ggml == kGgmlF32 || info.ggml == kGgmlBf16),
                x.name + ": expected F32 or BF16 of " + std::to_string(n) + " values");
    } else {
      const TensorInfo& info = f.info(x.name);
      Q27_CHECK(info.ggml == kGgmlBf16 && info.numel() == n && info.shape.size() == 2 && info.shape[0] == x.out,
                x.name + ": expected BF16 [" + std::to_string(x.out) + "][" + std::to_string(x.in) +
                    "] (the mmproj-BF16 GGUF)");
    }
  }
}

}  // namespace

std::string mmproj_file(const std::string& model_gguf) {
  namespace fs = std::filesystem;
  if (std::string e = env_path("QJET_MMPROJ"); !e.empty()) return e;
  const fs::path dir = fs_path(model_gguf).parent_path();
  for (const fs::path& d : {dir, dir.parent_path()}) {
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& f : fs::directory_iterator(d, ec)) {
      const std::string n = utf8_path(f.path().filename());
      if (n.rfind("mmproj", 0) == 0 && n.size() > 5 && n.substr(n.size() - 5) == ".gguf") found.push_back(utf8_path(f.path()));
    }
    std::sort(found.begin(), found.end());
    if (!found.empty()) return found[0];  // (mmproj-BF16 before mmproj-F16 / -F32)
  }
  fail(model_gguf + ": no mmproj*.gguf next to the model GGUF or in its parent directory (QJET_MMPROJ, or VISION=off)");
}

void mmproj_check(const std::string& path, int out_hidden) {
  SafeTensors f(path);
  check_file(f, path, out_hidden);
}

MmprojBytes mmproj_bytes(int out_hidden, VisionMode mode) {
  VisionWeights V;
  MmprojBytes b;
  layout(items(out_hidden, V), mode, b);
  return b;
}

void load_mmproj(const std::string& path, int out_hidden, VisionMode mode, void* dev, void* host, VisionWeights& V,
                 cudaStream_t s) {
  SafeTensors f(path);
  check_file(f, path, out_hidden);
  const std::vector<Item> it = items(out_hidden, V);
  MmprojBytes bytes;
  const std::vector<Place> pl = layout(it, mode, bytes);
  Q27_CHECK(dev && (bytes.host == 0 || host), "load_mmproj: missing regions");
  char* d = static_cast<char*>(dev);
  char* h = static_cast<char*>(host);
  V.mode = mode;
  void* tmp = nullptr;  // (kFp8)
  std::vector<uint16_t> buf;
  std::vector<float> f32;
  for (size_t k = 0; k < it.size(); k++) {
    const Item& x = it[k];
    const Place& p = pl[k];
    const size_t n = size_t(x.out) * x.in;
    buf.resize(n);
    if (x.kind == Kind::kPatch) {  // [1152][3][16][16] for each frame -> [1152][3][2][16][16] (channel, frame, row, col)
      constexpr int C = 3, P2 = vdims::kPatchPixels * vdims::kPatchPixels;
      f32.resize(n);
      f.read("v.patch_embd.weight", f32.data());
      f.read("v.patch_embd.weight.1", f32.data() + n / 2);
      for (int o = 0; o < x.out; o++)
        for (int c = 0; c < C; c++)
          for (int t = 0; t < 2; t++)
            for (int i = 0; i < P2; i++)
              buf[size_t(o) * x.in + (c * 2 + t) * P2 + i] = f32_to_bf16(f32[t * n / 2 + (size_t(o) * C + c) * P2 + i]);
    } else if (f.info(x.name).ggml == kGgmlF32) {
      f32.resize(n);
      f.read(x.name, f32.data());
      for (size_t i = 0; i < n; i++) buf[i] = f32_to_bf16(f32[i]);
    } else {
      f.read(x.name, buf.data());
    }
    if (x.kind == Kind::kVec) {
      Q27_CUDA(cudaMemcpy(d + p.off, buf.data(), n * 2, cudaMemcpyHostToDevice));
      *x.vec = reinterpret_cast<const bf16*>(d + p.off);
      continue;
    }
    VisionMat& m = *x.mat;
    m.out = x.out, m.in = x.in;
    if (mode == VisionMode::kHost) {
      memcpy(h + p.off, buf.data(), n * 2);
      m.w = reinterpret_cast<const bf16*>(h + p.off);
    } else if (mode == VisionMode::kDevice) {
      Q27_CUDA(cudaMemcpy(d + p.off, buf.data(), n * 2, cudaMemcpyHostToDevice));
      m.w = reinterpret_cast<const bf16*>(d + p.off);
    } else {  // rows of BF16 through the temporary -> e4m3 + the row's scale (each row on its own)
      if (!tmp) Q27_CUDA(cudaMalloc(&tmp, kQuantTmp));
      const int rows = std::max(1, int(kQuantTmp / (size_t(x.in) * 2)));
      uint8_t* q = reinterpret_cast<uint8_t*>(d + p.off);
      float* sc = reinterpret_cast<float*>(d + p.scale);
      for (int r0 = 0; r0 < x.out; r0 += rows) {
        const int nr = std::min(rows, x.out - r0);
        Q27_CUDA(cudaMemcpyAsync(tmp, buf.data() + size_t(r0) * x.in, size_t(nr) * x.in * 2, cudaMemcpyHostToDevice, s));
        vision_quant_fp8(static_cast<const bf16*>(tmp), nr, x.in, q + size_t(r0) * x.in, sc + r0, s);
        Q27_CUDA(cudaStreamSynchronize(s));
      }
      m.q = q, m.scale = sc;
    }
  }
  if (tmp) Q27_CUDA(cudaFree(tmp));
}

}  // namespace q27

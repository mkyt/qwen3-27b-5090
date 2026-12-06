// Images and videos of Qwen4 (Qwen4Model::mm_*): the vision tower of the mmproj GGUF (common/vision.cu, the same
// tower as Qwen3.8-27B's with a 2048-wide merger), the image table and the M-RoPE positions.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "common.h"
#include "fs.h"
#include "model.h"
#include "safetensors.h"

namespace q27 {

namespace {

constexpr int kGgmlF32 = 0, kGgmlBf16 = 30;

uint16_t f32_to_bf16(float f) {  // (round to nearest even; the mmproj's F32 vectors are BF16 values widened)
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// The mmproj GGUF: QWEN4_MMPROJ, else the one mmproj*.gguf next to the model GGUF or in its parent directory.
std::string mmproj_file(const std::string& model) {
  namespace fs = std::filesystem;
  std::string e = env_path("QWEN4_MMPROJ");
  if (!e.empty()) return e;
  const fs::path dir = fs_path(model).parent_path();
  for (const fs::path& d : {dir, dir.parent_path()}) {
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& f : fs::directory_iterator(d, ec)) {
      const std::string n = f.path().filename().string();
      if (n.rfind("mmproj", 0) == 0 && n.size() > 5 && n.substr(n.size() - 5) == ".gguf") found.push_back(f.path().string());
    }
    std::sort(found.begin(), found.end());
    if (!found.empty()) return found[0];  // (mmproj-BF16 before mmproj-F16 / -F32)
  }
  fail(model + ": no mmproj*.gguf next to the model GGUF or in its parent directory (QWEN4_MMPROJ, or VISION=off)");
}

}  // namespace

void Qwen4Model::load_vision(const std::string& model_gguf) {
  const char* e = getenv("VISION");  // (unset: off, as libq27; the server sets it, host by default)
  const std::string v = e ? e : "off";
  Q27_CHECK(v == "off" || v == "bf16" || v == "host" || v == "fp8" || v.empty(), "VISION: off, bf16, host or fp8");
  if (v == "off" || v.empty()) return;
  const VisionMode mode = v == "bf16" ? VisionMode::kDevice : v == "fp8" ? VisionMode::kFp8 : VisionMode::kHost;
  if (const char* p = getenv("IMAGE_MAX_PIXELS"); p && *p) image_max_pixels_ = atoi(p);
  if (const char* p = getenv("IMAGE_TOKENS"); p && *p) image_tokens_ = atoi(p);
  Q27_CHECK(image_max_pixels_ >= 65536 && image_tokens_ >= 256, "IMAGE_MAX_PIXELS >= 65536, IMAGE_TOKENS >= 256");
  const std::string path = mmproj_file(model_gguf);
  SafeTensors f(path);
  const Json& m = f.gguf_meta();
  auto meta = [&](const std::string& k) {
    Q27_CHECK(m.has(k), path + ": no " + k);
    return m[k].as_int();
  };
  Q27_CHECK(m.has("clip.projector_type") && m["clip.projector_type"].as_str() == "qwen3vl_merger" &&
                meta("clip.vision.embedding_length") == vdims::kHidden &&
                meta("clip.vision.block_count") == vdims::kDepth &&
                meta("clip.vision.attention.head_count") == vdims::kHeads &&
                meta("clip.vision.feed_forward_length") == vdims::kInter &&
                meta("clip.vision.patch_size") == vdims::kPatchPixels &&
                meta("clip.vision.spatial_merge_size") == vdims::kMerge &&
                meta("clip.vision.projection_dim") == M::kHidden,
            path + ": not Qwen4-35B-A3B's vision tower (qwen3vl_merger, 27 x 1152, merger out 2048)");
  std::vector<uint16_t> host;
  auto vec = [&](const std::string& name, int64_t n) -> const bf16* {  // F32 (or BF16) vector -> BF16 on the device
    const TensorInfo& info = f.info(name);
    Q27_CHECK(info.numel() == n && (info.ggml == kGgmlF32 || info.ggml == kGgmlBf16), name + ": unexpected tensor");
    host.resize(n);
    if (info.ggml == kGgmlF32) {
      std::vector<float> v(n);
      f.read(name, v.data());
      for (int64_t i = 0; i < n; i++) host[i] = f32_to_bf16(v[i]);
    } else {
      f.read(name, host.data());
    }
    bf16* d = dalloc_t<bf16>(n);
    Q27_CUDA(cudaMemcpy(d, host.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
  };
  bf16* q8_tmp = nullptr;  // (VISION=fp8: a BF16 matrix on the device, quantized from there)
  auto place = [&](const uint16_t* src, int out, int in, VisionMat& mt) {
    mt.out = out, mt.in = in;
    const size_t bytes = size_t(out) * in * 2;
    if (mode == VisionMode::kHost) {
      void* p = nullptr;
      Q27_CUDA(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
      host_allocs_.push_back(p);
      memcpy(p, src, bytes);
      mt.w = static_cast<const bf16*>(p);
    } else if (mode == VisionMode::kDevice) {
      bf16* d = dalloc_t<bf16>(size_t(out) * in);
      Q27_CUDA(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
      mt.w = d;
    } else {
      if (!q8_tmp) Q27_CUDA(cudaMalloc(&q8_tmp, size_t(vdims::kMergedDim) * vdims::kMergedDim * 2));  // (the largest)
      Q27_CUDA(cudaMemcpy(q8_tmp, src, bytes, cudaMemcpyHostToDevice));
      uint8_t* q = dalloc_t<uint8_t>(size_t(out) * in);
      float* sc = dalloc_t<float>(out);
      vision_quant_fp8(q8_tmp, out, in, q, sc, s_);
      Q27_CUDA(cudaStreamSynchronize(s_));
      mt.q = q, mt.scale = sc;
    }
  };
  auto mat = [&](const std::string& name, int out, int in, VisionMat& mt) {
    const TensorInfo& info = f.info(name);
    Q27_CHECK(info.ggml == kGgmlBf16 && info.numel() == int64_t(out) * in && info.shape.size() == 2 &&
                  info.shape[0] == out,
              name + ": expected BF16 [" + std::to_string(out) + "][" + std::to_string(in) + "]");
    host.resize(size_t(out) * in);
    f.read(name, host.data());
    place(host.data(), out, in, mt);
  };
  VisionWeights& V = vis_w_;
  V.mode = mode;
  {  // The patch embedding: the GGUF splits the temporal patch into two [1152][3][16][16] tensors; the tower's matrix
     // is [1152][3][2][16][16] (channel, frame, row, column), as the checkpoint's Conv3d.
    constexpr int C = 3, P2 = vdims::kPatchPixels * vdims::kPatchPixels, K = vdims::kPatchDim;
    std::vector<float> a(size_t(vdims::kHidden) * C * P2), b(a.size());
    for (const char* n : {"v.patch_embd.weight", "v.patch_embd.weight.1"}) {
      const TensorInfo& info = f.info(n);
      Q27_CHECK(info.ggml == kGgmlF32 && info.numel() == int64_t(a.size()), std::string(n) + ": expected F32 [1152][3][16][16]");
    }
    f.read("v.patch_embd.weight", a.data());
    f.read("v.patch_embd.weight.1", b.data());
    std::vector<uint16_t> w(size_t(vdims::kHidden) * K);
    for (int o = 0; o < vdims::kHidden; o++)
      for (int c = 0; c < C; c++)
        for (int t = 0; t < 2; t++)
          for (int i = 0; i < P2; i++)
            w[size_t(o) * K + (c * 2 + t) * P2 + i] = f32_to_bf16((t ? b : a)[(size_t(o) * C + c) * P2 + i]);
    place(w.data(), vdims::kHidden, K, V.patch);
  }
  V.patch_b = vec("v.patch_embd.bias", vdims::kHidden);
  V.pos = vec("v.position_embd.weight", int64_t(vdims::kPosSide) * vdims::kPosSide * vdims::kHidden);
  for (int i = 0; i < vdims::kDepth; i++) {
    const std::string b = "v.blk." + std::to_string(i) + ".";
    VisionBlock& B = V.blocks[i];
    B.ln1_w = vec(b + "ln1.weight", vdims::kHidden), B.ln1_b = vec(b + "ln1.bias", vdims::kHidden);
    mat(b + "attn_qkv.weight", 3 * vdims::kHidden, vdims::kHidden, B.qkv);
    B.qkv_b = vec(b + "attn_qkv.bias", 3 * vdims::kHidden);
    mat(b + "attn_out.weight", vdims::kHidden, vdims::kHidden, B.proj);
    B.proj_b = vec(b + "attn_out.bias", vdims::kHidden);
    B.ln2_w = vec(b + "ln2.weight", vdims::kHidden), B.ln2_b = vec(b + "ln2.bias", vdims::kHidden);
    mat(b + "ffn_up.weight", vdims::kInter, vdims::kHidden, B.fc1);
    B.fc1_b = vec(b + "ffn_up.bias", vdims::kInter);
    mat(b + "ffn_down.weight", vdims::kHidden, vdims::kInter, B.fc2);
    B.fc2_b = vec(b + "ffn_down.bias", vdims::kHidden);
  }
  V.norm_w = vec("v.post_ln.weight", vdims::kHidden), V.norm_b = vec("v.post_ln.bias", vdims::kHidden);
  mat("mm.0.weight", vdims::kMergedDim, vdims::kMergedDim, V.fc1);
  V.fc1_b = vec("mm.0.bias", vdims::kMergedDim);
  mat("mm.2.weight", M::kHidden, vdims::kMergedDim, V.fc2);
  V.fc2_b = vec("mm.2.bias", M::kHidden);
  if (q8_tmp) cudaFree(q8_tmp);
  // The workspace (images of up to IMAGE_MAX_PIXELS), the image table (pinned, read by the forward over PCIe), the
  // chunk's embedding rows and the M-RoPE positions.
  const int max_patches = image_max_pixels_ / (vdims::kPatchPixels * vdims::kPatchPixels);
  vis_ws_bytes_ = vision_ws_bytes(max_patches, mode);
  vis_ws_ = dalloc(vis_ws_bytes_);
  void* p = nullptr;
  Q27_CUDA(cudaHostAlloc(&p, size_t(image_tokens_) * M::kHidden * 2, cudaHostAllocMapped | cudaHostAllocPortable));
  host_allocs_.push_back(p);
  mm_host_ = static_cast<bf16*>(p);
  void* dp = nullptr;
  Q27_CUDA(cudaHostGetDevicePointer(&dp, p, 0));
  mm_ = static_cast<bf16*>(dp);
  mm_ids_d_ = dalloc_t<int32_t>(chunk_);
  mrope_cap_ = max_tokens_;
  mrope_tab_ = dalloc_t<int>(size_t(max_tokens_) * 3);
  mrope_lim_ = dalloc_t<int>(2);
  Q27_CUDA(cudaMemset(mrope_lim_, 0, 8));
  vision_ = true;
  log("qwen4: vision tower from %s (VISION=%s), workspace %.0f MiB for %d pixels, image table %d tokens", path.c_str(),
      mode == VisionMode::kHost ? "host" : mode == VisionMode::kFp8 ? "fp8" : "bf16", vis_ws_bytes_ / 1048576.0,
      image_max_pixels_, image_tokens_);
}

void Qwen4Model::mm_clear() {
  mm_spans_.clear();
  if (vision_) {
    const int lim[2] = {0, 0};
    Q27_CUDA(cudaMemcpyAsync(mrope_lim_, lim, 8, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));  // (pageable)
  }
}

void Qwen4Model::mm_set(const int32_t* spans, int n) {
  Q27_CHECK(n == 0 || vision_, "images need the vision tower (VISION)");
  drop_pending();
  mm_spans_.clear();
  int rows = 0, delta = 0, end = 0;
  for (int i = 0; i < n; i++) {
    MmSpan sp{spans[3 * i], spans[3 * i + 1], spans[3 * i + 2], -1};
    Q27_CHECK(sp.gh > 0 && sp.gw > 0 && sp.start >= end && int64_t(sp.start) + sp.len() <= max_tokens_,
              "images: bad or overlapping spans");
    if (rows + sp.len() <= image_tokens_) sp.row = rows;
    rows += sp.len();
    end = sp.start + sp.len();
    delta += std::max(sp.gh, sp.gw) - sp.len();  // the rotary position advances by max(gh, gw)
    mm_spans_.push_back(sp);
  }
  if (vision_) {
    const int lim[2] = {end, delta};
    Q27_CUDA(cudaMemcpyAsync(mrope_lim_, lim, 8, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
}

void Qwen4Model::mm_place(int i, int n, int row) {
  Q27_CHECK(n > 0 && i >= 0 && i + n <= int(mm_spans_.size()) && row >= 0, "mm_place: no such image");
  for (int k = 0; k < n; k++) {
    MmSpan& sp = mm_spans_[i + k];
    Q27_CHECK(row + sp.len() <= image_tokens_, "images: more image tokens at once than IMAGE_TOKENS");
    sp.row = row;
    row += sp.len();
  }
}

void Qwen4Model::mm_encode(int i, const VisionPixels* pixels, int n) {
  Q27_CHECK(vision_ && n > 0 && i >= 0 && i + n <= int(mm_spans_.size()), "mm_encode: no such image");
  const MmSpan& sp = mm_spans_[i];
  Q27_CHECK(sp.row >= 0, "mm_encode: the image has no rows (mm_place)");
  for (int k = 1; k < n; k++) {
    Q27_CHECK(mm_spans_[i + k].gh == sp.gh && mm_spans_[i + k].gw == sp.gw, "mm_encode: images of different grids");
    Q27_CHECK(mm_spans_[i + k].row == sp.row + k * sp.len(), "mm_encode: images in rows apart (mm_place)");
  }
  const int gh = sp.gh * vdims::kMerge, gw = sp.gw * vdims::kMerge;
  const int64_t pixels_each = int64_t(gh) * gw * vdims::kPatchPixels * vdims::kPatchPixels;
  Q27_CHECK(pixels_each <= image_max_pixels_, "image larger than IMAGE_MAX_PIXELS");
  const int per = int(std::min<int64_t>(n, image_max_pixels_ / pixels_each));
  drop_pending();
  // (s_ orders the encode after the chunks before it, which read rows of the table: a reused row is written after.)
  for (int k = 0; k < n; k += per) {
    const int m = std::min(per, n - k);
    vision_encode(vis_w_, pixels + k, m, gh, gw, mm_ + size_t(mm_spans_[i + k].row) * M::kHidden, vis_ws_,
                  vis_ws_bytes_, s_);
  }
  Q27_CUDA(cudaStreamSynchronize(s_));  // (the pixels are host memory the caller frees)
}

void Qwen4Model::mm_embeds(int i, bf16* out) {
  Q27_CHECK(vision_ && i >= 0 && i < int(mm_spans_.size()), "mm_embeds: no such image");
  const MmSpan& sp = mm_spans_[i];
  Q27_CHECK(sp.row >= 0, "mm_embeds: the image has no rows (mm_place)");
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(out, mm_host_ + size_t(sp.row) * M::kHidden, size_t(sp.len()) * M::kHidden * sizeof(bf16));
}

void Qwen4Model::mm_put(int i, const bf16* in) {
  Q27_CHECK(vision_ && i >= 0 && i < int(mm_spans_.size()), "mm_put: no such image");
  const MmSpan& sp = mm_spans_[i];
  Q27_CHECK(sp.row >= 0, "mm_put: the image has no rows (mm_place)");
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(mm_host_ + size_t(sp.row) * M::kHidden, in, size_t(sp.len()) * M::kHidden * sizeof(bf16));
}

bool Qwen4Model::upload_ids(const int32_t* ids, int T) {
  if (mm_spans_.empty()) {
    for (int t = 0; t < T; t++) Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "forward: token id out of range");
    Q27_CUDA(cudaMemcpyAsync(ids_d_, ids, size_t(T) * 4, cudaMemcpyHostToDevice, s_));
    return false;
  }
  // Image rows: the table row + kVocab (mm_ids_d_), the image pad as their token (ids_d_: the n-gram ids, the MTP's
  // tokens). Positions before the last image's end get their M-RoPE positions in mrope_tab_.
  std::vector<int32_t> tok(ids, ids + T), emb(ids, ids + T);
  const int end = mm_spans_.back().start + mm_spans_.back().len();
  const bool tab = pos_ < end;
  std::vector<int> mp(tab ? size_t(T) * 3 : 0);
  int delta = 0;
  size_t k = 0;
  bool img_rows = false;
  for (int t = 0; t < T; t++) {
    const int p = pos_ + t;
    while (k < mm_spans_.size() && mm_spans_[k].start + mm_spans_[k].len() <= p) {
      delta += std::max(mm_spans_[k].gh, mm_spans_[k].gw) - mm_spans_[k].len();
      k++;
    }
    const bool img = k < mm_spans_.size() && p >= mm_spans_[k].start;
    if (img) {
      const MmSpan& sp = mm_spans_[k];
      Q27_CHECK(sp.row >= 0, "images: an image in the chunk has no rows (mm_place)");
      const int r = p - sp.start, base = sp.start + delta;
      tok[t] = kImagePad, emb[t] = M::kVocab + sp.row + r;
      img_rows = true;
      if (tab) mp[3 * t] = base, mp[3 * t + 1] = base + r / sp.gw, mp[3 * t + 2] = base + r % sp.gw;
    } else {
      Q27_CHECK(tok[t] >= 0 && tok[t] < M::kVocab, "forward: token id out of range");
      if (tab) mp[3 * t] = mp[3 * t + 1] = mp[3 * t + 2] = p + delta;
    }
  }
  Q27_CUDA(cudaMemcpyAsync(ids_d_, tok.data(), size_t(T) * 4, cudaMemcpyHostToDevice, s_));
  if (img_rows) Q27_CUDA(cudaMemcpyAsync(mm_ids_d_, emb.data(), size_t(T) * 4, cudaMemcpyHostToDevice, s_));
  if (tab) {
    const int n = std::min(T, end - pos_);
    Q27_CUDA(cudaMemcpyAsync(mrope_tab_ + size_t(pos_) * 3, mp.data(), size_t(n) * 12, cudaMemcpyHostToDevice, s_));
  }
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pageable sources)
  return img_rows;
}

}  // namespace q27

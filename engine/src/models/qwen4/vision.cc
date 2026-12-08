// Images and videos of Qwen4 (Qwen4Model::mm_*): the vision tower of the mmproj GGUF (common/mmproj.h and vision.cu,
// the same tower as Qwen3.8-27B's with a 2048-wide merger), the image table and the M-RoPE positions.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "common.h"
#include "mmproj.h"
#include "model.h"

namespace q27 {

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
  const MmprojBytes mb = mmproj_bytes(M::kHidden, mode);
  void* host = nullptr;
  if (mb.host) {
    Q27_CUDA(cudaHostAlloc(&host, mb.host, cudaHostAllocDefault));
    host_allocs_.push_back(host);
  }
  load_mmproj(path, M::kHidden, mode, dalloc(mb.dev), host, vis_w_, s_);
  // The workspace (images of up to IMAGE_MAX_PIXELS), the image table (pinned, read by the forward over PCIe), the
  // chunk's embedding rows and the M-RoPE positions.
  const int max_patches = image_max_pixels_ / (vdims::kPatchPixels * vdims::kPatchPixels);
  vis_ws_bytes_ = vision_ws_bytes(max_patches, mode);
  dtag(kPoolAct, "vision work area");
  vis_ws_ = dalloc(vis_ws_bytes_);
  dtag(kPoolAct, "work buffers");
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

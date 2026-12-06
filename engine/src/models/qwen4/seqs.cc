// Several sequences: parking areas. A parked sequence keeps its KV pages (the pool is shared, the page table
// moves with the sequence); its recurrent and sampling state is copied to a device area of its own, its host state
// (position, tokens, page table, sampling settings, ...) kept beside it. A free area holds a checkpoint: a finished
// sequence (checkpoint, seq_suspend) that a later prompt extending its tokens resumes (prefix_begin); checkpoints are
// evicted, least recently saved first, when the pool is out of pages or a sequence parks.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "common.h"
#include "kernels.h"
#include "model.h"

namespace q27 {

namespace {
using M = Qwen4_35B_A3B;
constexpr int kHD = M::kHc * M::kHidden;  // the residual streams' width
}  // namespace

// The running sequence's device state outside the KV: the committed copy of the GDN / conv / PLE states, the penalty
// counts, the logit bias, the MTP's kept rows, the DFlash 2 context ring, the M-RoPE positions. Sizes rounded up to 16
// bytes (swap_bytes; every buffer is a cudaMalloc of at least 256 bytes, rounded the same way).
std::vector<Qwen4Model::Region> Qwen4Model::seq_regions() const {
  constexpr int GL = M::kGdnLayers;
  const int c = par_;
  std::vector<Region> r = {
      {conv_all_[c], size_t(GL) * kConvSt * 4},
      {ssm_all_[c], size_t(GL) * kSsmSt * 4},
      {ple_hist_[c], size_t(kHD) * M::kPleHist * 4},
      {ple_prev_[c], 8},
      {counts_d_, size_t(M::kVocab) * 4},
      {bias_ids_d_, size_t(kMaxBias) * 4},
      {bias_vals_d_, size_t(kMaxBias) * 4},
  };
  if (mtp_) {
    r.push_back({mtp_hin_, size_t(kSpecMax) * kHD * 4});
    r.push_back({mtp_tok_d_, size_t(kSpecMax) * 4});
  }
  if (dflash_) {
    const size_t ring = size_t(DF::kLayers) * DF::kRing * DF::kKvHeads * DF::kHeadDim * 4;
    r.push_back({df_ring_k_, ring});
    r.push_back({df_ring_v_, ring});
  }
  if (vision_) {
    r.push_back({mrope_tab_, size_t(mrope_cap_) * 3 * 4});
    r.push_back({mrope_lim_, 8});
  }
  for (Region& x : r) x.bytes = (x.bytes + 15) / 16 * 16;
  return r;
}

void Qwen4Model::alloc_areas() {
  const char* e = getenv("MAX_SEQS");
  const int n = e && *e ? std::clamp(atoi(e), 1, kMaxLanes) - 1 : 0;
  area_bytes_ = 0;
  region_off_.clear();
  for (const Region& r : seq_regions()) {
    region_off_.push_back(area_bytes_);
    area_bytes_ += r.bytes;
  }
  areas_.resize(n);
  for (Area& a : areas_) a.dev = static_cast<char*>(dalloc(area_bytes_));
  if (n) log("qwen4: %d parking areas of %.1f MiB (MAX_SEQS %d)", n, area_bytes_ / 1048576.0, n + 1);
  if (!n) return;
  // The batched steps' per-slot buffers of the parked lanes (lanes.cc): position, page table, h_io_, the sampler's
  // results and logprobs; every row's greedy token.
  auto pinned = [&](size_t bytes) {
    void* p = nullptr;
    Q27_CUDA(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
    host_allocs_.push_back(p);
    return p;
  };
  const int L = n + 1, tab = max_tokens_ / qw4::kPageTokens + 1;
  lane_pos_d_ = dalloc_t<int>(L);
  lane_pos_h_ = static_cast<int*>(pinned(size_t(L) * sizeof(int)));
  for (int z = 0; z < L; z++) {
    lane_pt_d_.push_back(dalloc_t<int>(tab));
    lane_pt_h_.push_back(static_cast<int*>(pinned(size_t(tab) * sizeof(int))));
    lane_io_.push_back(static_cast<int*>(pinned((size_t(io_ids_) + 2 * kSpecMax * 64 + 2 + kSpecMax) * 4)));
  }
  lane_out_d_ = dalloc_t<int32_t>(size_t(L) * (1 + kSpecMax));
  lane_lp_d_ = dalloc_t<Logprobs>(L);
  lane_lp_h_ = static_cast<Logprobs*>(pinned(size_t(L) * sizeof(Logprobs)));
  lane_top_h_ = static_cast<int32_t*>(pinned(kMaxBatchRows * sizeof(int32_t)));
}

// The running sequence's host state <-> h.
void Qwen4Model::seq_exchange(SeqHost& h) {
  std::swap(pos_, h.pos);
  std::swap(hist_, h.hist);
  std::swap(pt_, h.pt);
  std::swap(mm_spans_, h.spans);
  std::swap(mtp_cell_, h.mtp_cell);
  std::swap(mtp_rows_, h.mtp_rows);
  std::swap(mtp_keep_, h.mtp_keep);
  std::swap(smp_, h.smp);
  std::swap(spec_last_, h.spec_last);
  std::swap(spec_left_, h.spec_left);
  std::swap(spec_temp_, h.spec_temp);
  std::swap(spec_topp_, h.spec_topp);
  std::swap(spec_minp_, h.spec_minp);
  std::swap(spec_topk_, h.spec_topk);
  std::swap(spec_seed_, h.spec_seed);
  std::swap(spec_ctr_, h.spec_ctr);
  std::swap(bias_n_, h.bias_n);
  std::swap(bias_eos_before_, h.bias_eos_before);
  std::swap(last_block_, h.last_block);
  std::swap(lp_last_, h.lp_last);
}

// Before the running sequence moves: no verify block or drafted step in flight (a step launched ahead is dropped:
// the next spec_step launches it again), at most kSpecMax MTP rows kept (the rows of a prompt chunk but its last one
// run now, as mtp_draft does).
void Qwen4Model::seq_quiesce() {
  drop_pending();
  spec_dd_ = -1;
  mtp_trim();
}

// The device's position and page table from the running sequence's.
void Qwen4Model::seq_upload() {
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pt_host_: no copy from it in flight)
  if (!pt_.empty()) {
    memcpy(pt_host_, pt_.data(), pt_.size() * sizeof(int));
    Q27_CUDA(cudaMemcpyAsync(pt_d_, pt_host_, pt_.size() * sizeof(int), cudaMemcpyHostToDevice, s_));
  }
  Q27_CUDA(cudaMemcpyAsync(pos_d_, &pos_, sizeof(int), cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pos_ is pageable)
}

Qwen4Model::Area& Qwen4Model::parked(int a) {
  Q27_CHECK(a >= 0 && a < int(areas_.size()), "qwen4: no such parking area");
  Q27_CHECK(areas_[a].kind == kParked, "qwen4: no sequence in that parking area");
  return areas_[a];
}

void Qwen4Model::area_copy(Area& A, bool to_area) {
  size_t off = 0;
  for (const Region& r : seq_regions()) {
    if (to_area)
      Q27_CUDA(cudaMemcpyAsync(A.dev + off, r.p, r.bytes, cudaMemcpyDeviceToDevice, s_));
    else
      Q27_CUDA(cudaMemcpyAsync(r.p, A.dev + off, r.bytes, cudaMemcpyDeviceToDevice, s_));
    off += r.bytes;
  }
}

void Qwen4Model::area_free(Area& A, bool pages) {
  if (pages) {
    Q27_CUDA(cudaStreamSynchronize(s_));  // (no work on the pages in flight)
    for (auto it = A.h.pt.rbegin(); it != A.h.pt.rend(); ++it) free_pages_.push_back(*it);
  }
  A.h = SeqHost{};
  A.kind = kFree, A.shares = false;
}

// The running sequence is about to write (or move): the checkpoint sharing its pages is dropped (the sequence keeps
// the pages).
void Qwen4Model::unshare() {
  if (shared_ < 0) return;
  area_free(areas_[shared_], false);
  shared_ = -1;
}

bool Qwen4Model::evict_one() {
  int a = -1;
  for (int i = 0; i < int(areas_.size()); i++)
    if (areas_[i].kind == kCkpt && !areas_[i].shares && (a < 0 || areas_[i].stamp < areas_[a].stamp)) a = i;
  if (a < 0) return false;
  area_free(areas_[a], true);
  cache_stats_[5]++;
  return true;
}

int Qwen4Model::take_area() {
  for (int i = 0; i < int(areas_.size()); i++)
    if (areas_[i].kind == kFree) return i;
  if (!evict_one()) return -1;
  return take_area();
}

int Qwen4Model::seq_park() {
  unshare();
  const int a = take_area();
  Q27_CHECK(a >= 0, "seq_park: no free parking area");
  Area& A = areas_[a];
  seq_quiesce();
  area_copy(A, true);
  A.h = SeqHost{};
  seq_exchange(A.h);  // (the running sequence now has no pages: reset gives none back)
  A.kind = kParked;
  reset();
  return a;
}

// Area A's sequence (parked or a checkpoint) becomes the running one (the running one dropped).
void Qwen4Model::area_resume(Area& A) {
  reset();
  area_copy(A, false);
  seq_exchange(A.h);
  area_free(A, false);
  seq_upload();
}

void Qwen4Model::seq_unpark(int a) { area_resume(parked(a)); }

void Qwen4Model::seq_swap(int a) {
  Area& A = parked(a);
  unshare();
  seq_quiesce();
  size_t off = 0;
  for (const Region& r : seq_regions()) {
    swap_bytes(r.p, A.dev + off, r.bytes, s_);
    off += r.bytes;
  }
  seq_exchange(A.h);
  seq_upload();
}

void Qwen4Model::seq_drop(int a) { area_free(parked(a), true); }

void Qwen4Model::seq_suspend(int a) {
  Area& A = parked(a);
  if (A.h.pos == 0 || A.h.hist.size() != size_t(A.h.pos)) return seq_drop(a);
  A.kind = kCkpt, A.stamp = ++stamp_;  // (the parked state as it is)
  cache_stats_[4]++;
}

void Qwen4Model::checkpoint() {
  if (pos_ == 0) return;
  seq_quiesce();
  if (hist_.size() != size_t(pos_)) return;
  unshare();  // (an earlier checkpoint of the sequence: superseded)
  const int a = take_area();
  if (a < 0) return;
  Area& A = areas_[a];
  area_copy(A, true);
  SeqHost h;  // (a copy of the host state: swapped out and back)
  seq_exchange(h);
  A.h = h;
  seq_exchange(h);
  A.kind = kCkpt, A.shares = true, A.stamp = ++stamp_;
  shared_ = a;
  cache_stats_[4]++;
}

// The checkpoint whose tokens are the longest prefix (shorter than n) of ids, -1: none.
int Qwen4Model::ckpt_match(const int32_t* ids, int n) const {
  int best = -1;
  for (int i = 0; i < int(areas_.size()); i++) {
    const SeqHost& h = areas_[i].h;
    if (areas_[i].kind != kCkpt || h.pos == 0 || h.pos >= n || (best >= 0 && h.pos <= areas_[best].h.pos)) continue;
    if (std::equal(h.hist.begin(), h.hist.end(), ids)) best = i;
  }
  return best;
}

int Qwen4Model::ckpt_pages() const {
  int n = 0;
  for (const Area& A : areas_)
    if (A.kind == kCkpt && !A.shares) n += int(A.h.pt.size());
  return n;
}

int Qwen4Model::ckpt_count() const {
  int n = 0;
  for (const Area& A : areas_) n += A.kind == kCkpt;
  return n;
}

}  // namespace q27

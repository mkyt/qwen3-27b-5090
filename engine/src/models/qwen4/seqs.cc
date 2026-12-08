// Several sequences and the prefix cache. A parked sequence keeps its KV pages (the pool is shared, the page table
// moves with the sequence); its recurrent and sampling state is copied to a device area of its own, its host state
// (position, tokens, page table, sampling settings, ...) kept beside it. A checkpoint keeps a sequence's tokens, its
// pages (reference counted: shared with the sequence and with the sequences restored from it) and its state in a slot
// of pinned host memory (the parking area's layout); prefix_begin restores the checkpoint of the longest prefix of a
// prompt and plans the checkpoints of its prefill. Checkpoints are evicted, least recently used first, when the pool
// is out of pages or no slot is free.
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
  // The prefix cache's slots (STATE_HOST_CACHE GiB of pinned host memory, allocated as needed or by cache_grow; the
  // server sets 4 when unset) and CHECKPOINT_INTERVAL.
  const char* sc = getenv("STATE_HOST_CACHE");
  const double gib = sc && *sc ? std::max(0.0, atof(sc)) : 0.0;
  slot_mem_.assign(size_t(gib * 1073741824.0 / double(area_bytes_)), nullptr);
  slot_used_.assign(slot_mem_.size(), false);
  if (const char* ci = getenv("CHECKPOINT_INTERVAL"); ci && *ci) ckpt_interval_ = std::max(0, atoi(ci)) / 64 * 64;
  if (!slot_mem_.empty())
    log("qwen4: prefix cache of %zu checkpoints of %.1f MiB (STATE_HOST_CACHE %.1f GiB)", slot_mem_.size(),
        area_bytes_ / 1048576.0, gib);
  areas_.resize(n);
  dtag(kPoolState, "parked sequences (MAX_SEQS)");
  for (Area& a : areas_) a.dev = static_cast<char*>(dalloc(area_bytes_));
  dtag(kPoolAct, "work buffers");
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
  lane_anc_h_ = static_cast<int32_t*>(pinned(size_t(L) * sizeof(int32_t)));
  lane_anc_d_ = dalloc_t<int32_t>(L);
  lane_drafts_h_ = static_cast<int32_t*>(pinned(size_t(L) * kSpecMax * sizeof(int32_t)));
  for (int z = 0; z < L; z++) {
    lane_pt_d_.push_back(dalloc_t<int>(tab));
    lane_pt_h_.push_back(static_cast<int*>(pinned(size_t(tab) * sizeof(int))));
    // (the same fill on both: lanes_draft copies only the entries where a parked lane's table differs from the slot's
    // pinned copy, which every write of the slot's device table goes through)
    memset(lane_pt_h_.back(), 0xFF, size_t(tab) * sizeof(int));
    Q27_CUDA(cudaMemset(lane_pt_d_.back(), 0xFF, size_t(tab) * sizeof(int)));
    lane_io_.push_back(static_cast<int*>(pinned((size_t(io_ids_) + 2 * kSpecMax * 64 + 2 + kSpecMax) * 4)));
  }
  lane_out_d_ = dalloc_t<int32_t>(size_t(L) * (1 + kSpecMax));
  lane_out_h_ = static_cast<int32_t*>(pinned(size_t(L) * (1 + kSpecMax) * sizeof(int32_t)));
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
  std::swap(plan_, h.plan);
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
    for (auto it = A.h.pt.rbegin(); it != A.h.pt.rend(); ++it) page_unref(*it);
  }
  A.h = SeqHost{};
  A.kind = kFree;
}

bool Qwen4Model::evict_one(bool pages, bool drop) {
  auto lru = [&](bool on_device) {
    auto best = ckpts_.end();
    for (auto it = ckpts_.begin(); it != ckpts_.end(); ++it)
      if ((!on_device || it->hp.empty()) && (best == ckpts_.end() || it->last_use < best->last_use)) best = it;
    return best;
  };
  auto it = lru(pages);
  if (it == ckpts_.end()) return false;
  Q27_CUDA(cudaStreamSynchronize(s_));  // (a restore reading its pages or its slot: done)
  if (pages && kvh_budget_ && !it->h.pt.empty()) {
    std::vector<int> hp;
    if (kvh_take(int(it->h.pt.size()), hp)) {  // to RAM: the copies run before any later use of the pages (s_)
      for (size_t i = 0; i < hp.size(); i++) page_xfer(it->h.pt[i], kvh_page(hp[i]), true);
      for (int p : it->h.pt) page_unref(p);
      it->h.pt.clear();
      it->hp = std::move(hp);
      kvh_moved_++;
      return true;
    }
  }
  if (!drop) return false;
  for (int p : it->h.pt) page_unref(p);
  kvh_free_.insert(kvh_free_.end(), it->hp.begin(), it->hp.end());
  slot_used_[it->slot] = false;
  ckpts_.erase(it);
  cache_stats_[5]++;
  return true;
}

Qwen4Model::Ckpt& Qwen4Model::ckpt_upload(Ckpt& c0) {
  if (c0.hp.empty()) return c0;
  const uint64_t key = c0.last_use;  // (page_alloc may evict other checkpoints: c0 moves in ckpts_)
  const size_t n = c0.hp.size();
  std::vector<int> pt;
  try {
    for (size_t i = 0; i < n; i++) pt.push_back(page_alloc());  // (evicts only checkpoints on the device)
  } catch (...) {
    for (int p : pt) page_unref(p);
    throw;
  }
  Ckpt& c = *std::find_if(ckpts_.begin(), ckpts_.end(), [&](const Ckpt& x) { return x.last_use == key; });
  for (size_t i = 0; i < pt.size(); i++) page_xfer(pt[i], kvh_page(c.hp[i]), false);
  Q27_CUDA(cudaStreamSynchronize(s_));  // (the host pages are free once copied)
  kvh_free_.insert(kvh_free_.end(), c.hp.begin(), c.hp.end());
  c.hp.clear();
  c.h.pt = std::move(pt);
  kvh_back_++;
  return c;
}

int Qwen4Model::take_area() {
  for (int i = 0; i < int(areas_.size()); i++)
    if (areas_[i].kind == kFree) return i;
  return -1;
}

int Qwen4Model::seq_park() {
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

void Qwen4Model::seq_unpark(int a) {
  Area& A = parked(a);
  reset();
  area_copy(A, false);
  seq_exchange(A.h);
  area_free(A, false);
  seq_upload();
}

void Qwen4Model::seq_swap(int a) {
  Area& A = parked(a);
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
  if (A.h.pos > 0 && A.h.hist.size() == size_t(A.h.pos)) save_ckpt(A.dev, A.h);  // (the parked state as it is)
  seq_drop(a);
}

void Qwen4Model::checkpoint() {
  if (pos_ == 0) return;
  seq_quiesce();
  if (hist_.size() != size_t(pos_)) return;
  SeqHost h;  // (a copy of the host state: swapped out and back)
  seq_exchange(h);
  const SeqHost copy = h;
  seq_exchange(h);
  save_ckpt(nullptr, copy);
}

int Qwen4Model::cache_grow(int n) {
  int added = 0;
  for (size_t i = 0; i < slot_mem_.size() && added < n; i++)
    if (!slot_mem_[i]) {
      Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&slot_mem_[i]), area_bytes_, cudaHostAllocDefault));
      added++;
    }
  return added;
}

void Qwen4Model::save_ckpt(const char* area, const SeqHost& h) {
  const int pos = h.pos;
  if (slot_mem_.empty() || pos == 0) return;
  for (Ckpt& c : ckpts_)
    if (c.h.pos == pos && std::equal(c.h.hist.begin(), c.h.hist.end(), h.hist.begin())) {
      c.last_use = ++use_clock_;
      return;
    }
  // A free allocated slot; else another one allocated; else the least recently used checkpoint evicted.
  int slot = -1;
  for (;;) {
    for (size_t i = 0; i < slot_used_.size() && slot < 0; i++)
      if (slot_mem_[i] && !slot_used_[i]) slot = int(i);
    if (slot >= 0) break;
    if (!cache_grow(1) && !evict_one(false)) return;
  }
  Ckpt c;
  c.h = h;
  c.h.pt.resize(std::min(c.h.pt.size(), size_t((pos + qw4::kPageTokens - 1) / qw4::kPageTokens)));
  for (int p : c.h.pt) page_ref(p);
  c.slot = slot;
  c.last_use = ++use_clock_;
  slot_used_[slot] = true;
  // Device -> pinned host on the stream: the state is copied before anything after it changes it.
  char* dst = slot_mem_[slot];
  if (area) {
    Q27_CUDA(cudaMemcpyAsync(dst, area, area_bytes_, cudaMemcpyDeviceToHost, s_));
  } else {
    size_t off = 0;
    for (const Region& r : seq_regions()) {
      Q27_CUDA(cudaMemcpyAsync(dst + off, r.p, r.bytes, cudaMemcpyDeviceToHost, s_));
      off += r.bytes;
    }
  }
  ckpts_.push_back(std::move(c));
  cache_stats_[4]++;
}

// The running sequence (reset) becomes checkpoint c's: its state from the slot, its pages shared but those the
// sequence will write, which are copied: the partial last page, and with the MTP the pages from its first kept row on
// (the MTP writes its cells when the next token is known, which differs between the sequences).
void Qwen4Model::restore_ckpt(Ckpt& c0) {
  reset();
  c0.last_use = ++use_clock_;
  Ckpt& c = ckpt_upload(c0);  // (KvFull: the sequence stays reset, the checkpoint in RAM)
  const char* src = slot_mem_[c.slot];
  size_t off = 0;
  for (const Region& r : seq_regions()) {
    Q27_CUDA(cudaMemcpyAsync(r.p, src + off, r.bytes, cudaMemcpyHostToDevice, s_));
    off += r.bytes;
  }
  SeqHost h = c.h;  // (c may be evicted below: everything needed is in h)
  const int pos = h.pos;
  int shared = pos / qw4::kPageTokens;
  if (mtp_ && h.mtp_rows > 0) shared = std::min(shared, h.mtp_cell / qw4::kPageTokens);
  for (int p : h.pt) page_ref(p);  // (held while pages are taken: an eviction cannot free them)
  std::vector<int> pt(h.pt.begin(), h.pt.begin() + shared);
  try {
    for (size_t i = shared; i < h.pt.size(); i++) {
      const int p = page_alloc();
      page_copy(p, h.pt[i]);
      pt.push_back(p);
    }
  } catch (...) {  // (KvFull: the sequence stays reset)
    for (size_t i = shared; i < pt.size(); i++) page_unref(pt[i]);
    for (int p : h.pt) page_unref(p);
    reset();
    throw;
  }
  Q27_CUDA(cudaStreamSynchronize(s_));  // (the copies done before the extra references go)
  for (size_t i = shared; i < h.pt.size(); i++) page_unref(h.pt[i]);
  h.pt = std::move(pt);
  h.plan.clear();  // (prefix_begin plans the prefill after it)
  seq_exchange(h);
  seq_upload();
}

int Qwen4Model::prefix_begin(const int32_t* ids, int n, const int32_t* at, int nat) {
  drop_pending();
  cache_stats_[0]++, cache_stats_[2] += n;
  const size_t h = hist_.size();
  mm_clear();  // (mm_set follows when the prompt has images)
  plan_.clear();
  if (h > 0 && h == size_t(pos_) && h < size_t(n) && std::equal(hist_.begin(), hist_.end(), ids)) {
    cache_stats_[1]++, cache_stats_[3] += int64_t(h);  // (the sequence held continues)
  } else {
    Ckpt* best = nullptr;
    for (Ckpt& c : ckpts_)
      if (c.h.pos < n && (!best || c.h.pos > best->h.pos) && std::equal(c.h.hist.begin(), c.h.hist.end(), ids))
        best = &c;
    if (best) {
      restore_ckpt(*best);
      cache_stats_[1]++, cache_stats_[3] += pos_;
    } else {
      reset();
    }
  }
  spec_k_ = 0, spec_dd_ = -1, spec_last_ = -1;
  // Checkpoints of this prefill: the requested positions and the last few CHECKPOINT_INTERVAL multiples more than 64
  // tokens away from them and from both ends, rounded down to multiples of 64 (the GDN chunks).
  const int cached = pos_;
  if (!slot_mem_.empty()) {
    for (int i = 0; i < nat; i++)
      if (const int32_t p = at[i] / 64 * 64; p > cached && p < n) plan_.push_back(p);
    std::sort(plan_.begin(), plan_.end());
    plan_.erase(std::unique(plan_.begin(), plan_.end()), plan_.end());
    if (const int iv = ckpt_interval_; iv > 0) {
      std::vector<int32_t> fixed = plan_;
      fixed.push_back(cached);
      fixed.push_back(n);
      for (int p = (n - 1) / iv * iv, k = 0; p > cached && k < 4; p -= iv, k++)
        if (std::all_of(fixed.begin(), fixed.end(), [&](int32_t q) { return std::abs(q - p) > 64; }))
          plan_.push_back(p);
      std::sort(plan_.begin(), plan_.end());
    }
  }
  return cached;
}

int Qwen4Model::prefill_cut(int T, bool last) const {
  for (int32_t p : plan_)
    if (p > pos_) {
      if (p - pos_ <= T) return p - pos_;
      break;
    }
  // Otherwise end at a multiple of 64 positions (where later checkpoints can be).
  const int t = (pos_ + T) / 64 * 64 - pos_;
  return last || t <= 0 ? T : t;
}

void Qwen4Model::prefill_done() {
  while (!plan_.empty() && plan_.front() < pos_) plan_.erase(plan_.begin());
  if (plan_.empty() || plan_.front() != pos_) return;
  plan_.erase(plan_.begin());
  checkpoint();
}

// A page only checkpoints hold has as many references as checkpoints listing it (the scheduler counts these as room
// for a new request).
int Qwen4Model::ckpt_pages() const {
  std::vector<uint16_t> n(page_refs_.size(), 0);
  int k = 0;
  for (const Ckpt& c : ckpts_)
    for (int p : c.h.pt) k += ++n[p] == page_refs_[p];
  return k;
}

}  // namespace q27

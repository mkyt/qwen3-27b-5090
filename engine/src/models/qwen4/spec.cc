// Speculative decoding steps of Qwen4 (Qwen4Model::spec_begin / spec_step): draft, verify and commit in one call per
// step, one host sync per step, the next step launched before the call returns.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.h"
#include "memory.h"
#include "model.h"
#include "spec.h"  // (common: topk_rows)

namespace q27 {

void Qwen4Model::spec_set_drafter(int kind, int D) {
  Q27_CHECK(kind >= kNoDraft && kind <= kDFlash, "spec_set_drafter: kind 0 (none), 1 (MTP) or 2 (DFlash 2)");
  if (kind == kMtp) {
    Q27_CHECK(mtp_, "spec_set_drafter: no MTP block loaded");
    Q27_CHECK(D >= 1 && D < kSpecMax, "spec_set_drafter: MTP D 1..15");
  } else if (kind == kDFlash) {
    Q27_CHECK(dflash_, "spec_set_drafter: no DFlash 2 drafter loaded");
    Q27_CHECK(D >= 1 && D <= DF::kDraft, "spec_set_drafter: DFlash 2 D 1..7");
  }
  drop_pending();
  spec_kind_ = kind, spec_dmax_ = kind == kNoDraft ? 0 : D;
  mtp_keep_ = kind == kMtp;  // (the MTP's cells of the steps in between stay unfilled: a later switch drafts worse)
}

void Qwen4Model::spec_default_drafter() {
  int kind = dflash_ ? kDFlash : mtp_ ? kMtp : kNoDraft, D = dflash_ ? DF::kDraft : mtp_ ? 3 : 0;
  if (const char* e = getenv("QWEN4_SPEC"); e && *e) {
    const std::string v = e;
    const size_t c = v.find(':');
    const std::string name = v.substr(0, c);
    kind = name == "dflash" ? kDFlash : name == "mtp" ? kMtp : name == "none" ? kNoDraft : -1;
    Q27_CHECK(kind >= 0, "QWEN4_SPEC: dflash:D, mtp:D or none");
    D = kind == kNoDraft ? 0 : c == std::string::npos ? (kind == kDFlash ? DF::kDraft : 3) : atoi(v.c_str() + c + 1);
  }
  spec_set_drafter(kind, D);
  mtp_keep_ = true;  // (the low-level verify / commit / mtp_draft calls keep the MTP rows; spec_begin decides)
}

namespace {

bool is_eos(int32_t t) { return t == Qwen4Model::kEos[0] || t == Qwen4Model::kEos[1]; }

}  // namespace

void Qwen4Model::smp_set(const Sampling& smp) {
  Q27_CHECK(smp.top_p > 0.f && smp.top_p <= 1.f && smp.min_p >= 0.f && smp.min_p < 1.f,
            "sampling: top_p in (0, 1], min_p in [0, 1)");
  Q27_CHECK(smp.logprobs <= kMaxTopLogprobs, "sampling: at most 20 top logprobs");
  Q27_CHECK(smp.until < M::kVocab, "sampling: until out of the vocabulary");
  smp_ = smp;
  if (smp_.logprobs < 0) smp_.logprobs = -1;
  spec_temp_ = smp.temperature > 0.f ? smp.temperature : 0.f;
  spec_topk_ = smp.top_k <= 0 || smp.top_k > 64 ? 64 : smp.top_k;
  if (spec_topk_ == 1) spec_temp_ = 0.f;  // (top-1: greedy)
  spec_topp_ = smp.top_p, spec_minp_ = smp.min_p, spec_seed_ = smp.seed, spec_ctr_ = 0;
}

// Launched after k rows of logits (a verify block, or a prompt's last row as row 0). The top-k lists (with penalties:
// the top 64, penalized and sorted again, the first K of them used) in top_l_ / top_i_, the logprobs' raw lists behind
// them (rows kMaxTopLogprobs apart).
void Qwen4Model::sample_launch(int k, const int32_t* drafts, int D, int first_pos) {
  constexpr int V = M::kVocab;
  float* logits = logits_ + size_t(lrow_) * V;  // (a lane of a batched step: its rows, its mask slot)
  const int32_t* chain = ids_d_ + lrow_;
  uint32_t *mh = mask_host_ + size_t(lmask_) * kMaskWords, *md = mask_dev_ + size_t(lmask_) * kMaskWords;
  if (smp_.biased && (bias_n_ > 0 || bias_eos_before_ > 0))
    qw4::bias_rows(logits, V, k, bias_ids_d_, bias_vals_d_, bias_n_, eos_d_, 2, bias_eos_before_, first_pos, s_);
  if (smp_.masked) {  // (after the bias, as the 27B engine: a banned token stays banned whatever its bias)
    Q27_CUDA(cudaMemcpyAsync(md, mh, size_t(k) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
    mask_logits(logits, V, md, kMaskWords, LaneRows::one(k), 1u, s_);
  }
  const int K = spec_temp_ > 0.f ? spec_topk_ : 1;
  int ld = K;
  if (penalized()) {
    ld = 64;
    topk_rows(logits, k, V, 64, top_l_, top_i_, s_);
    qw4::penalize_chain(top_l_, top_i_, k, counts_d_, chain, smp_.presence, smp_.frequency, s_);
  } else {
    topk_rows(logits, k, V, K, top_l_, top_i_, s_);
  }
  int32_t* li = top_i_ + kSpecMax * 64;
  float* ll = top_l_ + kSpecMax * 64;
  if (smp_.logprobs >= 0) logsoftmax_topk(logits, k, V, kMaxTopLogprobs, li, ll, s_);
  qw4::spec_chain_accept(top_l_, top_i_, K, ld, drafts, D, spec_temp_, spec_topp_, spec_minp_, spec_seed_,
                         spec_ctr_++, spec_out_d_, s_);
  if (penalized()) qw4::chain_count(counts_d_, spec_out_d_, 1, s_);
  if (smp_.logprobs >= 0) {
    qw4::chain_logprobs(logits, V, li, ll, smp_.logprobs, spec_out_d_, lp_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(lp_h_, lp_d_, sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  }
  Q27_CUDA(cudaMemcpyAsync(io_ti(), spec_out_d_, size_t(D + 2) * 4, cudaMemcpyDeviceToHost, s_));
}

void Qwen4Model::sample_read(int m) {
  if (smp_.logprobs < 0) {
    lp_last_.n = 0;
    return;
  }
  lp_last_ = *lp_h_;
  lp_last_.n = std::min(lp_last_.n, m);
}

// The token after ids[0..n) with the sampling set (smp_set): greedy without penalties, bias or logprobs from the host's
// top-1 (as forward_topk); else the device's sampler, one token as a verify of 1 (the decode graph's computation)
// committed, a longer prompt by chunks and the lm_head of its last row.
int32_t Qwen4Model::sample_next(const int32_t* ids, int n) {
  if (!smp_dev()) {
    int32_t first = -1;
    forward_topk(ids, n, 1, [&](int, const int32_t* ti, const float*) { first = ti[0]; }, true);
    lp_last_.n = 0;
    return first;
  }
  if (n == 1) {
    verify_launch(ids, 1, 1, 0, kNoTop);
    sample_launch(1, nullptr, 0, pos_ + 1);
    Q27_CUDA(cudaStreamSynchronize(s_));
    commit(1);
  } else {
    ple_hint(ids, n);
    int T = 0;
    for (int c0 = 0; c0 < n; c0 += T) {
      T = prefill_cut(std::min(chunk_, n - c0), n - c0 <= chunk_);
      forward(ids + c0, T);
      if (c0 + T < n) prefill_done();  // (not after the last chunk: its logits are read below)
    }
    constexpr int D = M::kHidden;
    mm(lm_head_, xq_ + size_t(T - 1) * D, xds_ + size_t(T - 1) * D / 32, 1, logits_);
    sample_launch(1, nullptr, 0, pos_);
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
  Q27_CHECK(io_ti()[0] == 1, "sample: bad sampler result");
  sample_read(1);
  return io_ti()[1];
}

int32_t Qwen4Model::spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new) {
  Q27_CHECK(n >= 1, "spec_begin: an empty prompt");
  drop_pending();
  spec_k_ = 0, spec_dd_ = -1, last_block_ = 0;
  mtp_keep_ = spec_kind_ == kMtp;
  smp_set(smp);
  const int32_t first = sample_next(ids, n);
  spec_last_ = first;
  spec_left_ = max_new > 0 ? max_new - 1 : INT_MAX;
  if (!smp_.ignore_eos && is_eos(first)) spec_left_ = 0;
  if (spec_left_ > 0 && first != smp_.until && pos_ < max_tokens_ && !smp_.masked) launch_ahead();
  return first;
}

int32_t Qwen4Model::forward_sample(const int32_t* ids, int n, const Sampling& smp) {
  Q27_CHECK(n >= 1, "forward_sample: no tokens");
  drop_pending();
  spec_k_ = 0, spec_dd_ = -1, spec_last_ = -1;  // (spec_step needs a spec_begin again)
  smp_set(smp);
  return sample_next(ids, n);
}

// The next step launched before returning; the KV pool out of pages: not launched (the next spec_step launches it
// and throws KvFull then, the tokens returned now kept).
void Qwen4Model::launch_ahead() {
  try {
    spec_launch();
  } catch (const KvFull&) {
    spec_k_ = 0, spec_dd_ = -1;
  }
}

void Qwen4Model::spec_draft_launch() {
  int kind = spec_kind_, D = std::min(spec_dmax_, max_tokens_ - pos_ - 1);
  if (kind == kMtp && mtp_rows_ == 0) kind = kNoDraft;  // (after a plain decode step or a switch: nothing to chain on)
  if (kind == kDFlash && pos_ + DF::kBlock > max_tokens_) kind = kNoDraft;
  if (D < 1) kind = kNoDraft;
  if (kind == kNoDraft) D = 0;
  if (kind == kMtp) D = mtp_draft_launch(spec_last_, D);
  if (kind == kDFlash) dflash_draft_launch(spec_last_);
  const int32_t* drafts = kind == kMtp ? mtp_out_d_ : kind == kDFlash ? df_out_ : nullptr;
  if (D) Q27_CUDA(cudaMemcpyAsync(io_drafts(), drafts, size_t(D) * 4, cudaMemcpyDeviceToHost, s_));
  spec_src_ = kind, spec_dd_ = D;
}

void Qwen4Model::spec_verify_launch() {
  const int kind = spec_src_, D = spec_dd_;
  Q27_CHECK(D >= 0, "spec: the step is not drafted");
  spec_dd_ = -1;
  const int32_t* drafts = kind == kMtp ? mtp_out_d_ : kind == kDFlash ? df_out_ : nullptr;
  if (smp_dev()) {
    verify_launch(&spec_last_, D + 1, 1, kind, kNoTop);  // (src = kind: 0 the host's token, 1 / 2 the drafter's)
    sample_launch(D + 1, drafts, D, pos_ + 1);
  } else {
    verify_launch(&spec_last_, D + 1, 1, kind, 0);
  }
  spec_k_ = D + 1;
}

void Qwen4Model::spec_draft(int32_t* chain) {
  Q27_CHECK(spec_last_ >= 0 && smp_.masked, "spec_draft: not a masked sequence (spec_begin with masked)");
  Q27_CHECK(!spec_k_, "spec_draft: a step in flight");
  Q27_CHECK(spec_left_ > 0, "spec_draft: max_new tokens already output, or an end-of-sequence id");
  if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  spec_draft_launch();
  Q27_CUDA(cudaStreamSynchronize(s_));
  const int B = spec_block();
  chain[0] = spec_last_;
  for (int i = 1; i < B; i++) chain[i] = i <= spec_dd_ ? io_drafts()[i - 1] : -1;
}

void Qwen4Model::spec_set_masked(int a) {
  if (a >= 0) {  // (a parked sequence: nothing in flight)
    SeqHost& h = parked(a).h;
    Q27_CHECK(h.spec_last >= 0, "spec_set_masked: spec_begin first");
    h.smp.masked = true, h.smp.until = -1;
    return;
  }
  Q27_CHECK(spec_last_ >= 0, "spec_set_masked: spec_begin first");
  drop_pending();
  spec_dd_ = -1;
  smp_.masked = true, smp_.until = -1;  // (the reasoning has ended)
}

int Qwen4Model::spec_step(int32_t* out, bool ahead) {
  Q27_CHECK(spec_last_ >= 0, "spec_step: spec_begin first");
  if (smp_.masked) {
    Q27_CHECK(!spec_k_ && spec_dd_ >= 0, "spec_step: a masked sequence's step is drafted first (spec_draft)");
    spec_verify_launch();
  } else if (!spec_k_) {
    Q27_CHECK(spec_left_ > 0, "spec_step: max_new tokens already output, or an end-of-sequence id");
    if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    spec_launch();
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  const int D = spec_k_ - 1;
  spec_k_ = 0;
  int m = 0;
  if (smp_dev()) {  // (the sampler's count and tokens)
    m = io_ti()[0];
    Q27_CHECK(m >= 1 && m <= D + 1, "spec_step: bad accept result");
    memcpy(out, io_ti() + 1, size_t(m) * 4);
  } else {
    const int32_t *res = io_ti(), *dr = io_drafts();
    int na = 0;
    while (na < D && res[na] == dr[na]) na++;
    memcpy(out, dr, size_t(na) * 4);
    out[na] = res[na];
    m = na + 1;
  }
  m = std::min(m, spec_left_);
  bool eos = false, until = false;
  for (int i = 0; i < m; i++) {
    if ((eos = !smp_.ignore_eos && is_eos(out[i])) || (until = out[i] == smp_.until)) {
      m = i + 1;
      break;
    }
  }
  commit(m);
  sample_read(m);
  last_block_ = D + 1;
  spec_last_ = out[m - 1];
  if (spec_left_ != INT_MAX) spec_left_ -= m;
  if (eos) spec_left_ = 0;
  ex_adapt(0);
  if (ahead && !until && spec_left_ > 0 && pos_ < max_tokens_ && !smp_.masked) launch_ahead();
  return m;
}

void Qwen4Model::penalty_init(const int32_t* ids, int n) {
  drop_pending();
  Q27_CUDA(cudaMemsetAsync(counts_d_, 0, size_t(M::kVocab) * 4, s_));
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "penalty_init: token id out of range");
  for (int c0 = 0; c0 < n; c0 += chunk_) {  // (through the pinned h_io_ and ids_d_)
    const int c = std::min(chunk_, n - c0);
    memcpy(h_io_, ids + c0, size_t(c) * 4);
    Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, size_t(c) * 4, cudaMemcpyHostToDevice, s_));
    count_tokens(counts_d_, ids_d_, c, 1, s_);
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
}

void Qwen4Model::bias_set(const int32_t* ids, const float* vals, int n, int eos_before) {
  Q27_CHECK(n >= 0 && n <= kMaxBias, "bias_set: at most 300 entries");
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "bias_set: token id out of range");
  drop_pending();
  if (n) {
    Q27_CUDA(cudaMemcpyAsync(bias_ids_d_, ids, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(bias_vals_d_, vals, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));  // (pageable sources: copied before the call returns)
  }
  bias_n_ = n, bias_eos_before_ = std::max(0, eos_before);
}

void Qwen4Model::cache_stats(int64_t* out) const {
  // lookups, hits, prompt tokens, cached tokens, saved, evicted, checkpoints, free KV pages, pages only checkpoints
  // hold, pool pages, KV pages of a parking area, state slots (the paged KV pool, 64 tokens a page); then
  // (QJET_KV_RAM_GIB) checkpoint pages in host RAM, checkpoints moved there, brought back; then (QWEN4_EXPERTS_LEND)
  // the pages the pool has now, the MiB of experts and of prefill staging buffers lent to it. With lending the pool's
  // pages and the free ones count the pages it can still grow by (QWEN4_KV_RAM_GIB: and the host pages, which the
  // pages it has now include once mapped).
  const int64_t grow = kv_vmm_ ? kv_cap_pages_ - pool_pages_ + kvr_cap_ - kvr_pages_ : 0;
  const int64_t v[18] = {cache_stats_[0], cache_stats_[1], cache_stats_[2], cache_stats_[3], cache_stats_[4],
                         cache_stats_[5], ckpt_count(), int64_t(free_pages_.size()) + grow, ckpt_pages(),
                         pool_pages_ + kvr_pages_ + grow, 0,
                         int64_t(std::count_if(slot_mem_.begin(), slot_mem_.end(), [](char* m) { return m != nullptr; })),
                         int64_t(kvh_chunks_.size()) * kKvhChunk - int64_t(kvh_free_.size()), kvh_moved_, kvh_back_,
                         pool_pages_ + kvr_pages_, int64_t(ex_lent_ >> 20),
                         ex_stage_lent_ ? int64_t((ex_sva_->chunks() * ex_sva_->chunk()) >> 20) : 0};
  memcpy(out, v, sizeof v);
}

std::string Qwen4Model::memory_report() const {
  // The pools as the 27B reports them (weights, kv, state, activations on the device; host pools), so the stats UI
  // breaks the KV pool down the same way. With QWEN4_EXPERTS_LEND the routed experts are those in VRAM with nothing
  // lent and the KV pool the chunks mapped now (the stats UI follows both with cache_stats' pool_mapped_pages and
  // experts_lent_mib); "kvpage" is one KV page's bytes.
  std::vector<std::map<std::string, size_t>> dev(dmem_, dmem_ + kPools);
  if (ex_va_) dev[kPoolWeights]["routed experts"] += ex_va_->mapped_bytes() + ex_lent_;
  size_t kv = 0;
  for (const auto& a : kv_va_) kv += a->mapped_bytes();
  if (kv) dev[kPoolKv]["K / V and indexer keys"] += kv;
  if (ex_sva_) dev[kPoolAct]["expert staging (QWEN4_EXPERTS_STAGE)"] += ex_sva_->chunks() * ex_sva_->chunk();
  static const char* kNames[kPools] = {"weights", "kv", "state", "activations"};
  std::string r;
  auto pool = [&](const char* name, bool host, const std::vector<std::pair<std::string, size_t>>& items) {
    size_t sum = 0;
    for (const auto& it : items) sum += it.second;
    r += std::string("pool\t") + name + "\t" + (host ? "1" : "0") + "\t" + std::to_string(sum) + "\n";
    for (const auto& [what, bytes] : items)
      if (bytes) r += std::string("item\t") + name + "\t" + what + "\t" + std::to_string(bytes) + "\n";
  };
  for (int p = 0; p < kPools; p++) pool(kNames[p], false, {dev[p].begin(), dev[p].end()});
  size_t hextra = ex_hextra_.size() * kExChunk;
  pool("host weights", true,
       {{ple_io_ ? "n-gram rows read from the file (pinned)" : "n-gram table (pinned)", table_bytes_},
        {"experts in host RAM (pinned)", ex_host_bytes_ + hextra}});
  pool("state cache", true, {{"prefix cache checkpoints (STATE_HOST_CACHE)", slot_mem_.size() * area_bytes_}});
  size_t kvr = 0;
  for (const auto& a : kv_va_) kvr += a->host_bytes();
  if (kvh_budget_ || kvr)
    pool("KV in host RAM", true, {{"checkpoint KV pages (QJET_KV_RAM_GIB)", kvh_budget_},
                                  {"QSA K / V pages (QWEN4_KV_RAM_GIB)", kvr}});
  r += "slots\t" + std::to_string(slot_mem_.size()) + "\t" + std::to_string(area_bytes_) + "\n";
  r += "kvpage\t" + std::to_string(kvh_page_bytes_) + "\n";
  return r;
}

void Qwen4Model::device_memory(int64_t* out) const {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  out[0] = int64_t(fr), out[1] = int64_t(tot), out[2] = int64_t(free_at_start_), out[3] = int64_t(dev_bytes_ + vmm_bytes());
}

size_t Qwen4Model::vmm_bytes() const {
  size_t b = (ex_va_ ? ex_va_->mapped_bytes() : 0) + (ex_sva_ ? ex_sva_->mapped_bytes() : 0);
  for (const auto& a : kv_va_) b += a->mapped_bytes();
  return b;
}

}  // namespace q27

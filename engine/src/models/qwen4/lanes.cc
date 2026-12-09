// Batched speculative steps of Qwen4 (Qwen4Model::spec_step_lanes): several decoding sequences ("lanes", the running
// one and parked ones) step together. A parked lane is bound by pointing the members that name the running
// sequence's state (the committed copy of the recurrent states, the penalty counts, the bias, the MTP rows, the DFlash
// 2 ring, the M-RoPE table, its position, page table and pinned I/O) at its parking area and at the slot buffers of
// its lane, its host state swapped in (seq_exchange): the single-sequence code (the drafts, the sampler, the commit)
// then runs on it as it is. The verify runs every lane's rows in one forward (run() with lanes_on_): what does not
// depend on the sequence or on the row count over all the rows; the GDN delta rule and the attention (positions, pages,
// selections) in one launch with a table of the lanes (qw4::GdnLanes, qw4::Rows); the rest per lane (each_lane). Each
// lane's tokens are the ones its spec_step would give: the per-row products (skinny_gg, the MoE as decode steps) do not
// depend on the row count, the per-lane parts run each lane's rows with a single step's arithmetic.
#include <algorithm>
#include <climits>
#include <cstring>

#include "common.h"
#include "model.h"
#include "spec.h"  // (common: topk_rows)

namespace q27 {

template <class Mt>
void gdn_recurrent_to(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                      int64_t in_stride, const float* st_in, float* st_out, int64_t stride, int layers, float* o,
                      cudaStream_t s);

namespace {
using M = Qwen4_35B_A3B;
constexpr int kHD = M::kHc * M::kHidden;

bool is_eos(int32_t t) { return t == Qwen4Model::kEos[0] || t == Qwen4Model::kEos[1]; }
}  // namespace

void Qwen4Model::lane_bind(int z) {
  const Lane& l = lanes_[z];
  if (l.area < 0) return;  // (the running sequence: the members are its own)
  Area& A = areas_[l.area];
  std::vector<void**> m = {
      reinterpret_cast<void**>(&conv_all_[par_]), reinterpret_cast<void**>(&ssm_all_[par_]),
      reinterpret_cast<void**>(&ple_hist_[par_]), reinterpret_cast<void**>(&ple_prev_[par_]),
      reinterpret_cast<void**>(&counts_d_),       reinterpret_cast<void**>(&bias_ids_d_),
      reinterpret_cast<void**>(&bias_vals_d_)};
  if (mtp_) m.insert(m.end(), {reinterpret_cast<void**>(&mtp_hin_), reinterpret_cast<void**>(&mtp_tok_d_)});
  if (dflash_) m.insert(m.end(), {reinterpret_cast<void**>(&df_ring_k_), reinterpret_cast<void**>(&df_ring_v_)});
  if (vision_) m.insert(m.end(), {reinterpret_cast<void**>(&mrope_tab_), reinterpret_cast<void**>(&mrope_lim_)});
  const size_t nr = m.size();  // (seq_regions' order)
  Q27_CHECK(nr == region_off_.size(), "qwen4: the lane's regions do not match the parking area's");
  m.insert(m.end(), {reinterpret_cast<void**>(&pos_d_), reinterpret_cast<void**>(&pt_d_),
                     reinterpret_cast<void**>(&pt_host_), reinterpret_cast<void**>(&h_io_),
                     reinterpret_cast<void**>(&spec_out_d_), reinterpret_cast<void**>(&lp_d_),
                     reinterpret_cast<void**>(&lp_h_)});
  static thread_local std::vector<void*> saved;
  if (bound_ == z) {  // back to the running sequence's
    for (size_t i = 0; i < m.size(); i++) *m[i] = saved[i];
    seq_exchange(A.h);
    bound_ = -1, gtag_ = 0;
    return;
  }
  Q27_CHECK(bound_ < 0, "qwen4: a lane is bound already");
  saved.resize(m.size());
  for (size_t i = 0; i < m.size(); i++) saved[i] = *m[i];
  for (size_t i = 0; i < nr; i++) *m[i] = A.dev + region_off_[i];
  pos_d_ = lane_pos_d_ + z;
  pt_d_ = lane_pt_d_[z], pt_host_ = lane_pt_h_[z];
  h_io_ = lane_io_[z];
  spec_out_d_ = lane_out_d_ + size_t(z) * (1 + kSpecMax);
  lp_d_ = lane_lp_d_ + z, lp_h_ = lane_lp_h_ + z;
  seq_exchange(A.h);
  bound_ = z;
  // (the graphs hold the area's and the slot's pointers, and the running sequence's other copy as the scratch)
  gtag_ = int64_t(1 + (l.area * kMaxLanes + z) * 2 + par_) << 40;
}

const Logprobs& Qwen4Model::logprobs(int lane) const {
  if (lane < 0 || lane >= int(lane_last_.size())) return lp_last_;
  const int a = lane_last_[lane].area;
  if (a < 0 || a >= int(areas_.size()) || areas_[a].kind != kParked) return lp_last_;
  return areas_[a].h.lp_last;
}

// Each lane drafts its step (its drafter's graph on its pointers); its verify tokens go to ids_d_ from its first row.
void Qwen4Model::lanes_draft(const int32_t* lanes, int n) {
  Q27_CHECK(n >= 1 && n <= max_lanes(), "spec_step_lanes: 1..MAX_SEQS lanes");
  int running = 0;
  for (int z = 0; z < n; z++) {
    if (lanes[z] < 0) {
      running++;
      Q27_CHECK(spec_last_ >= 0, "spec_step_lanes: the running sequence has no spec_begin");
      continue;
    }
    Q27_CHECK(parked(lanes[z]).h.spec_last >= 0, "spec_step_lanes: a parked sequence has no spec_begin");
    for (int y = 0; y < z; y++) Q27_CHECK(lanes[y] != lanes[z], "spec_step_lanes: a sequence twice");
  }
  Q27_CHECK(running <= 1, "spec_step_lanes: the running sequence twice");
  seq_quiesce();  // (the running sequence's step launched ahead dropped)
  spec_k_ = 0, spec_dd_ = -1;
  lane_staged_nd_ = 0;
  lanes_.assign(n, Lane{});
  for (int z = 0; z < n; z++) lanes_[z].area = lanes[z];
  // The rows of the step: kSpecMax per lane at most, and what the buffers hold (kMaxBatchRows, the prefill chunk, the
  // kept GDN inputs, the DFlash 2 taps).
  int rows = std::min({kMaxBatchRows, vrows_, chunk_});
  if (dflash_) rows = std::min(rows, df_rows_);
  const int dcap = rows / n - 1;
  Q27_CHECK(dcap >= 0, "spec_step_lanes: too many lanes for the step's rows");
  // The parked lanes' positions and page tables into their slots; pages for the step (before anything is launched:
  // a KvFull leaves every sequence as it was). The positions in one copy (the running lane's slot is not read); of a
  // page table only the entries that differ from the slot's (its pinned copy: the slot usually held the same
  // sequence the step before, with the same pages).
  for (int z = 0; z < n; z++) {
    if (lanes_[z].area < 0) continue;
    const SeqHost& h = areas_[lanes_[z].area].h;
    lane_pos_h_[z] = h.pos;
    const int np = int(h.pt.size());
    int i0 = 0, i1 = np;
    while (i0 < np && lane_pt_h_[z][i0] == h.pt[i0]) i0++;
    while (i1 > i0 && lane_pt_h_[z][i1 - 1] == h.pt[i1 - 1]) i1--;
    if (i0 < i1) {
      memcpy(lane_pt_h_[z] + i0, h.pt.data() + i0, size_t(i1 - i0) * sizeof(int));
      Q27_CUDA(cudaMemcpyAsync(lane_pt_d_[z] + i0, lane_pt_h_[z] + i0, size_t(i1 - i0) * sizeof(int),
                               cudaMemcpyHostToDevice, s_));
    }
  }
  Q27_CUDA(cudaMemcpyAsync(lane_pos_d_, lane_pos_h_, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, s_));
  each_lane([&](int, int, int) {
    Q27_CHECK(spec_left_ > 0, "spec_step_lanes: max_new tokens already output, or an end-of-sequence id");
    if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    ensure_pages(pos_ + kSpecMax);  // (the draft's and the verify's cells)
  });
  // DFlash 2 for every lane (none near max_tokens): the blocks in one pass (df_draft_lanes_body); else each lane's
  // drafter on its own.
  bool batch = dflash_ && spec_kind_ == kDFlash && dcap >= 1;
  each_lane([&](int, int, int) { batch = batch && pos_ + DF::kBlock <= max_tokens_ && max_tokens_ - pos_ - 1 >= 1; });
  // Batch-aware draft cap: from four lanes on, verifying 7 drafts per lane spends the MoE and the lm_head on rarely
  // accepted tail positions. Up to 3 lanes the drafter's depth (spec_dmax_), 4 lanes 4, 5 or more 3: the fastest
  // depths of a sweep (RTX 5090, 2..8 lanes of chat, code, prose and structured output, greedy and sampled; 2 lanes
  // at depth 4 were 11% slower than at 7, 8 lanes at 7 18% slower than at 3). QWEN4_ADAPTIVE_D=0: no cap.
  static const bool adaptive_d = [] {
    const char* e = getenv("QWEN4_ADAPTIVE_D");
    return !(e && atoi(e) == 0);
  }();
  const int lane_dmax = (adaptive_d && batch && n > 1)
                            ? std::min(spec_dmax_, n <= 3 ? spec_dmax_ : n == 4 ? 4 : 3)
                            : spec_dmax_;
  int r0 = 0, max_d = 0;
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    try {
      Lane& l = lanes_[z];
      h_io_[0] = spec_last_;  // (the anchor; the drafters set it too)
      lane_anc_h_[z] = spec_last_;
      if (batch) {
        l.src = kDFlash, l.D = std::min({lane_dmax, dcap, max_tokens_ - pos_ - 1});
        max_d = std::max(max_d, l.D);
      } else {
        const int dmax = spec_dmax_;
        spec_dmax_ = std::min(spec_dmax_, dcap);
        try {
          spec_draft_launch();  // (the drafts copied to io_drafts(): the commit's tokens)
        } catch (...) {
          spec_dmax_ = dmax;
          throw;
        }
        spec_dmax_ = dmax;
        l.src = spec_src_, l.D = spec_dd_;
        spec_dd_ = -1;
      }
      l.k = l.D + 1, l.r0 = r0;
      r0 += l.k;
      if (!batch) Q27_CUDA(cudaMemcpyAsync(ids_d_ + l.r0, h_io_, 4, cudaMemcpyHostToDevice, s_));
      if (l.D && !batch)
        Q27_CUDA(cudaMemcpyAsync(ids_d_ + l.r0 + 1, l.src == kMtp ? mtp_out_d_ : df_out_, size_t(l.D) * 4,
                                 cudaMemcpyDeviceToDevice, s_));
    } catch (...) {
      lane_bind(z);
      lanes_.clear();
      throw;
    }
    lane_bind(z);
  }
  if (!batch) return;
  const int nd = std::clamp(max_d, 1, DF::kDraft);
  // (the pointers: the lanes' areas, slots, draft counts and rows; the copies of each lane's anchor and drafts in the
  // graph too: the verify's tokens and the commit's)
  std::vector<int> key = {-2, n, nd};
  for (const Lane& l : lanes_) key.insert(key.end(), {l.area, l.D});
  lanes_graph(key, [&] {
    const int B = df_draft_lanes_body(nd);
    qw4::DfLaneRows L{};
    for (int z = 0; z < n; z++) L.r[z] = lanes_[z].r0, L.D[z] = lanes_[z].D;
    qw4::df_lanes_rows(df_lids_, B, df_out_, nd, L, n, ids_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(lane_drafts_h_, df_out_, size_t(n) * nd * 4, cudaMemcpyDeviceToHost, s_));
  });
  lane_staged_nd_ = nd;
}

// The staged drafts of a batched DFlash 2 draft (after a sync) to each lane's io_drafts(): the commit's tokens.
void Qwen4Model::lanes_unstage() {
  const int nd = lane_staged_nd_;
  if (!nd) return;
  lane_staged_nd_ = 0;
  each_lane([&](int z, int, int) {
    memcpy(io_drafts(), lane_drafts_h_ + size_t(z) * nd, size_t(lanes_[z].D) * 4);
  });
}

// Runs body once eagerly, then captured into a CUDA graph of lgraphs_ (key: the layout) and replayed.
void Qwen4Model::lanes_graph(const std::vector<int>& key, const std::function<void()>& body) {
  if (graphs_off()) return body();
  auto it = lgraphs_.find(key);
  if (it == lgraphs_.end()) {
    if (lgraphs_.size() >= 128) {  // (layouts come and go with the requests)
          Q27_CUDA(cudaStreamSynchronize(s_));
      for (auto& g : lgraphs_)
        if (g.second) cudaGraphExecDestroy(g.second);
      lgraphs_.clear();
    }
    lgraphs_[key] = nullptr;  // eager this time, captured the next
    return body();
  }
  if (!it->second) {
    cudaGraph_t g = nullptr;
    Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    body();
    Q27_CUDA(cudaStreamEndCapture(s_, &g));
    Q27_CUDA(cudaGraphInstantiate(&it->second, g, 0));
    Q27_CUDA(cudaGraphDestroy(g));
  }
  Q27_CUDA(cudaGraphLaunch(it->second, s_));
}

// One forward over every lane's rows (ids_d_ in place), each lane's rows kept for its MTP, the lm_head of all the
// rows and their top-k (topk_mode < 0: greedy top-1 into lane_top_h_; topk_mode > 0: batched topk_rows into
// top_l_/top_i_; topk_mode == 0: deferred to per-lane sample_launch).
void Qwen4Model::lanes_verify_body(int R, int topk_mode) {
  run(R);
  if (mtp_)
    each_lane([&](int, int r0, int k) {
      Q27_CUDA(cudaMemcpyAsync(mtp_hin_, h_ + size_t(r0) * kHD, size_t(k) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
    });
  mm(lm_head_, R, logits_);
  if (dflash_) df_ctx_proj(R);
  if (topk_mode < 0) {
    qw4::argmax_rows(logits_, R, M::kVocab, top_i_, lin_ws_[0], s_);
    Q27_CUDA(cudaMemcpyAsync(lane_top_h_, top_i_, size_t(R) * 4, cudaMemcpyDeviceToHost, s_));
  } else if (topk_mode > 0) {
    topk_rows(logits_, R, M::kVocab, topk_mode, top_l_, top_i_, s_);
  }
}

// A bound lane's commit of its first n verified tokens: its recurrent states replayed in place (the verify left them
// as they were), the DFlash 2 context of the n rows, the MTP rows' tokens; the position from io_cpos().
void Qwen4Model::lane_commit_body(int n) {
  const int GL = M::kGdnLayers, V = vrows_;
  const size_t r = size_t(lrow_);
  const int c = par_;
  Q27_CUDA(cudaMemcpyAsync(pos_d_, io_cpos(), sizeof(int), cudaMemcpyHostToDevice, s_));
  qw4::gdn_conv_commit(vraw_ + r * M::kConvDim, V, n, conv_all_[c], conv_all_[c], GL, s_);
  gdn_recurrent_to<M>(vq_ + r * M::kKHeads * M::kKDim, vk_ + r * M::kKHeads * M::kKDim, vv_ + r * M::kVHeads * M::kVDim,
                      vg_ + r * M::kVHeads, vb_ + r * M::kVHeads, n, V, ssm_all_[c], ssm_all_[c], int64_t(kSsmSt), GL,
                      nullptr, s_);
  qw4::ple_commit(ids_d_ + r, n, ple_prev_[c], ple_prev_[c], pkey_ + r * kHD, ple_hist_[c], ple_hist_[c], s_);
  if (dflash_) df_ctx_store(lrow_, n);
  if (mtp_ && mtp_keep_ && n > 1)
    Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + r + 1, size_t(n - 1) * 4, cudaMemcpyDeviceToDevice, s_));
}

void Qwen4Model::spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain) {
  lanes_draft(lanes, n);
  Q27_CUDA(cudaStreamSynchronize(s_));
  lanes_unstage();
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    const Lane& l = lanes_[z];
    int32_t* c = chain + kLaneSlot * z;
    for (int i = 0; i < kLaneSlot; i++) c[i] = i == 0 ? spec_last_ : i <= l.D ? io_drafts()[i - 1] : -1;
    lane_bind(z);
  }
  lanes_drafted_ = true;
}

void Qwen4Model::spec_step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  bool drafted = lanes_drafted_ && int(lanes_.size()) == n;
  for (int z = 0; drafted && z < n; z++) drafted = lanes_[z].area == lanes[z];
  lanes_drafted_ = false;
  if (!drafted) lanes_draft(lanes, n);
  const int R = lanes_.back().r0 + lanes_.back().k;
  // Determine top-k mode across lanes: greedy (-1), uniform simple sampled (>0), or mixed/complex (0).
  bool any_greedy = false, all_simple = true;
  int batch_k = -1;
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    if (!smp_dev()) {
      any_greedy = true;
      all_simple = false;
    } else if (smp_.biased || smp_.masked || penalized() || smp_.logprobs >= 0) {
      all_simple = false;
    } else {
      const int K = spec_temp_ > 0.f ? spec_topk_ : 1;
      if (batch_k < 0) batch_k = K;
      else if (batch_k != K) all_simple = false;
    }
    lane_bind(z);
  }
  const int topk_mode = any_greedy ? -1 : (all_simple && batch_k > 0 ? batch_k : 0);
  lanes_select_all_ = std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane& l) {
    const int pos = l.area < 0 ? pos_ : areas_[l.area].h.pos;
    return (pos + l.k) / M::kGroup <= M::kSelGroups;
  });
  // The verify graph also depends on whether the indexer must rank any groups.
  std::vector<int> key = {par_, R, topk_mode, lanes_select_all_};
  for (const Lane& l : lanes_) key.insert(key.end(), {l.area, l.k});
  static const int lane_moe_max = [] {
    if (const char* e = getenv("QWEN4_MOE_VEC_MAX"); e && *e) return atoi(e);
    return kMaxBatchRows;
  }();
  lanes_on_ = true, moe_vec_max_ = lane_moe_max;
  try {
    lanes_graph(key, [&] { lanes_verify_body(R, topk_mode); });
  } catch (...) {
    lanes_on_ = false, moe_vec_max_ = kMoeVecMax;
    lanes_.clear();
    throw;
  }
  lanes_on_ = false, moe_vec_max_ = kMoeVecMax;
  // The sampled lanes' accept (batched when topk_mode > 0, else eager per lane).
  if (topk_mode > 0) {
    qw4::AcceptLanes al{};
    al.n = n;
    for (int z = 0; z < n; z++) {
      lane_bind(z);
      const Lane& l = lanes_[z];
      al.r0[z] = l.r0;
      al.D[z] = l.D;
      al.temp[z] = spec_temp_;
      al.topp[z] = spec_topp_;
      al.minp[z] = spec_minp_;
      al.seed[z] = spec_seed_;
      al.step[z] = spec_ctr_++;
      lane_bind(z);
    }
    constexpr int kOutStride = 1 + kSpecMax;
    qw4::spec_chain_accept_lanes(top_l_, top_i_, topk_mode, topk_mode, ids_d_, al, lane_out_d_, kOutStride, s_);
    Q27_CUDA(cudaMemcpyAsync(lane_out_h_, lane_out_d_, size_t(n) * kOutStride * 4, cudaMemcpyDeviceToHost, s_));
  } else {
    for (int z = 0; z < n; z++) {
      lane_bind(z);
      const Lane& l = lanes_[z];
      if (smp_dev()) {
        lrow_ = l.r0, lmask_ = kLaneSlot * z;
        sample_launch(l.k, ids_d_ + l.r0 + 1, l.D, pos_ + 1);
        lrow_ = 0, lmask_ = 0;
      }
      lane_bind(z);
    }
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  lanes_unstage();
  qw4::CommitSsmLanes cssm{};
  qw4::CommitConvLanes cconv{};
  qw4::CommitPleLanes cple{};
  qw4::CommitDfLanes cdf{};
  cssm.n = cconv.n = cple.n = cdf.n = n;
  if (dflash_) {
    for (int l = 0; l < DF::kLayers; l++) cdf.k_norm[l] = df_l_[l].k_norm;
  }
  int max_m = 0;
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    const Lane& l = lanes_[z];
    int32_t* o = out + kLaneSlot * z;
    int m = 0;
    if (smp_dev()) {
      const int32_t* ti = topk_mode > 0 ? (lane_out_h_ + size_t(z) * (1 + kSpecMax)) : io_ti();
      m = ti[0];
      Q27_CHECK(m >= 1 && m <= l.D + 1, "spec_step_lanes: bad accept result");
      memcpy(o, ti + 1, size_t(m) * 4);
    } else {
      const int32_t *res = lane_top_h_ + l.r0, *dr = io_drafts();
      int na = 0;
      while (na < l.D && res[na] == dr[na]) na++;
      memcpy(o, dr, size_t(na) * 4);
      o[na] = res[na];
      m = na + 1;
    }
    m = std::min(m, spec_left_);
    bool eos = false;
    for (int i = 0; i < m; i++) {
      if ((eos = !smp_.ignore_eos && is_eos(o[i])) || o[i] == smp_.until) {
        m = i + 1;
        break;
      }
    }
    // the commit of the block's first m tokens (the anchor, then the drafts)
    hist_.push_back(spec_last_);
    hist_.insert(hist_.end(), io_drafts(), io_drafts() + m - 1);
    const int pos0 = pos_;
    const int pos_new = pos_ + m;
    cssm.r0[z] = cconv.r0[z] = cple.r0[z] = cdf.r0[z] = l.r0;
    cssm.m[z] = cconv.m[z] = cple.m[z] = cdf.m[z] = m;
    cssm.ssm[z] = ssm_all_[par_];
    cconv.conv[z] = conv_all_[par_];
    cple.pos_new[z] = pos_new;
    cple.pos_d[z] = pos_d_;
    cple.prev[z] = ple_prev_[par_];
    cple.hist[z] = ple_hist_[par_];
    cdf.pos0[z] = pos0;
    if (dflash_) {
      cdf.rk[z] = df_ring_k_;
      cdf.rv[z] = df_ring_v_;
    }
    max_m = std::max(max_m, m);
    if (mtp_ && mtp_keep_ && m > 1)
      Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + l.r0 + 1, size_t(m - 1) * 4, cudaMemcpyDeviceToDevice, s_));
    if (mtp_ && mtp_keep_) mtp_cell_ = pos_, mtp_rows_ = m;
    pos_ = pos_new;
    sample_read(m);
    last_block_ = l.k;
    spec_last_ = o[m - 1];
    if (spec_left_ != INT_MAX) spec_left_ -= m;
    if (eos) spec_left_ = 0;
    counts[z] = m;
    lane_bind(z);
  }
  // Batched commit across all n lanes: launch small s2_ kernels first so they overlap the start of SSM replay on s_.
  fork();
  qw4::gdn_conv_commit_lanes(vraw_, vrows_, M::kGdnLayers, cconv, s2_);
  qw4::ple_commit_lanes(ids_d_, pkey_, cple, s2_);
  if (dflash_) qw4::df_ctx_store_lanes(df_kv_, max_m, cdf, s2_);
  qw4::gdn_recurrent_commit_lanes(vq_, vk_, vv_, vg_, vb_, vrows_, int64_t(kSsmSt), M::kGdnLayers, cssm, s_);
  join();
  lane_last_ = lanes_;
  lanes_.clear();
  ex_adapt();
}

}  // namespace q27

// Speculative decoding steps of Qwen4 (Qwen4Model::spec_begin / spec_step): draft, verify and commit in one call per
// step, one host sync per step, the next step launched before the call returns.
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.h"
#include "model.h"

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

// The first token of a sampled sequence (host): the sampler's distribution over the sorted top-K log-probs v (as
// qw4::spec_chain_accept on the device), u in [0, 1).
int32_t sample_list(const float* v, const int32_t* id, int K, float temperature, float top_p, float min_p, double u) {
  double p[64], total = 0;
  for (int i = 0; i < K; i++) total += p[i] = std::exp((v[i] - v[0]) / temperature);
  if (min_p > 0.f) {
    int m = 1;
    while (m < K && p[m] >= min_p) m++;
    if (m < K) {
      K = m, total = 0;
      for (int i = 0; i < K; i++) total += p[i];
    }
  }
  int n = K;
  double cum = 0;
  for (int i = 0; i < K; i++) {
    cum += p[i] / total;
    if (cum >= top_p) {
      n = i + 1;
      break;
    }
  }
  double mass = 0;
  for (int i = 0; i < n; i++) mass += p[i];
  double c = 0, x = u * mass;
  for (int i = 0; i < n; i++) {
    c += p[i];
    if (x < c) return id[i];
  }
  return id[n - 1];
}

double host_uniform(uint64_t seed, uint64_t idx) {  // (splitmix64)
  uint64_t z = seed + (idx + 1) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return double(z >> 11) * (1.0 / 9007199254740992.0);
}

}  // namespace

int32_t Qwen4Model::spec_begin(const int32_t* ids, int n, float temperature, int top_k, float top_p, float min_p,
                               uint64_t seed, int max_new) {
  Q27_CHECK(n >= 1, "spec_begin: an empty prompt");
  Q27_CHECK(top_p > 0.f && top_p <= 1.f && min_p >= 0.f && min_p < 1.f, "spec_begin: top_p in (0, 1], min_p in [0, 1)");
  drop_pending();
  spec_k_ = 0;
  mtp_keep_ = spec_kind_ == kMtp;
  spec_temp_ = temperature > 0.f ? temperature : 0.f;
  spec_topk_ = top_k <= 0 || top_k > 64 ? 64 : top_k;
  if (spec_topk_ == 1) spec_temp_ = 0.f;  // (top-1: greedy)
  spec_topp_ = top_p, spec_minp_ = min_p, spec_seed_ = seed, spec_ctr_ = 0;
  const int K = spec_temp_ > 0.f ? spec_topk_ : 1;
  int32_t first = -1;
  forward_topk(ids, n, K, [&](int, const int32_t* ti, const float* tl) {
    first = K == 1 ? ti[0] : sample_list(tl, ti, K, spec_temp_, spec_topp_, spec_minp_, host_uniform(seed, ~0ull));
  }, true);
  spec_last_ = first;
  spec_left_ = max_new > 0 ? max_new - 1 : INT_MAX;
  if (spec_left_ > 0 && pos_ < max_tokens_) spec_launch();
  return first;
}

void Qwen4Model::spec_launch() {
  int kind = spec_kind_, D = std::min(spec_dmax_, max_tokens_ - pos_ - 1);
  if (kind == kMtp && mtp_rows_ == 0) kind = kNoDraft;  // (after a plain decode step or a switch: nothing to chain on)
  if (kind == kDFlash && pos_ + DF::kBlock > max_tokens_) kind = kNoDraft;
  if (D < 1) kind = kNoDraft;
  if (kind == kNoDraft) D = 0;
  if (kind == kMtp) D = mtp_draft_launch(spec_last_, D);
  if (kind == kDFlash) dflash_draft_launch(spec_last_);
  if (D) Q27_CUDA(cudaMemcpyAsync(io_drafts(), kind == kMtp ? mtp_out_d_ : df_out_, size_t(D) * 4,
                                  cudaMemcpyDeviceToHost, s_));
  const int sk = spec_temp_ > 0.f ? spec_topk_ : 0;
  verify_launch(&spec_last_, D + 1, 1, kind, sk);  // (src = kind: 0 the host's token, 1 / 2 the drafter's)
  if (sk) {
    qw4::spec_chain_accept(top_l_, top_i_, sk, kind == kMtp ? mtp_out_d_ : df_out_, D, spec_temp_, spec_topp_,
                           spec_minp_, spec_seed_, spec_ctr_++, spec_out_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(io_ti(), spec_out_d_, size_t(D + 2) * 4, cudaMemcpyDeviceToHost, s_));
  }
  spec_k_ = D + 1, spec_src_ = kind;
}

int Qwen4Model::spec_step(int32_t* out, bool ahead) {
  Q27_CHECK(spec_last_ >= 0, "spec_step: spec_begin first");
  if (!spec_k_) {
    Q27_CHECK(spec_left_ > 0, "spec_step: max_new tokens already output");
    if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    spec_launch();
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  const int D = spec_k_ - 1;
  spec_k_ = 0;
  int m = 0;
  if (spec_temp_ > 0.f) {  // (the accept kernel's count and tokens)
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
  commit(m);
  spec_last_ = out[m - 1];
  if (spec_left_ != INT_MAX) spec_left_ -= m;
  if (ahead && spec_left_ > 0 && pos_ < max_tokens_) spec_launch();
  return m;
}

}  // namespace q27

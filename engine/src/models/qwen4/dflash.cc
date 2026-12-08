// DFlash 2 drafting of the Qwen4 runner (model.h, Qwen4Model::dflash_draft): RadixArk's Qwen4-35B-A3B-Dflash2, BF16
// projections rounded to Q8_0 at load (the GGUF GEMMs with q8_1 activations; the convolutions' kernel projections and
// the selector's projection BF16 as stored, the fp32 linear kernels), the main model's embedding
// and lm_head. First version: one sequence, greedy drafts.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "fs.h"
#include "model.h"
#include "safetensors.h"

namespace q27 {

namespace {

using M = Qwen4_35B_A3B;
using DF = Qwen4DFlash2;
constexpr int kD = M::kHidden;

float bf16_bits_to_f32(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// BF16 rows [rows][cols] -> GGUF Q8_0 blocks (an f16 scale max|x| / 127 and 32 int8 values each), as llama.cpp rounds.
std::vector<uint8_t> to_q8_0(const std::vector<uint16_t>& v, int64_t rows, int64_t cols) {
  const int64_t nb = cols / 32;
  std::vector<uint8_t> out(size_t(rows * nb * 34));
  for (int64_t r = 0; r < rows; r++)
    for (int64_t b = 0; b < nb; b++) {
      float x[32], amax = 0.f;
      for (int j = 0; j < 32; j++) {
        x[j] = bf16_bits_to_f32(v[size_t(r * cols + b * 32 + j)]);
        amax = std::max(amax, std::fabs(x[j]));
      }
      const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
      uint8_t* o = out.data() + (r * nb + b) * 34;
      const __half h = __float2half(d);
      memcpy(o, &h, 2);
      for (int j = 0; j < 32; j++) o[2 + j] = uint8_t(int8_t(std::lrintf(x[j] * id)));
    }
  return out;
}

}  // namespace

void Qwen4Model::load_dflash(const std::string& dir) {
  SafeTensors f(dir);
  const Json& c = f.config();
  auto num = [&](const Json& j, const char* k) {
    Q27_CHECK(j.has(k), dir + ": config.json has no " + k);
    return j[k].as_int();
  };
  Q27_CHECK(c.has("architectures") && c["architectures"][0].as_str() == "DFlash2DraftModel" && c.has("dflash_config"),
            dir + ": not a DFlash2DraftModel");
  const Json& d = c["dflash_config"];
  bool ok = num(c, "hidden_size") == DF::kHidden && num(c, "num_hidden_layers") == DF::kLayers &&
            num(c, "num_attention_heads") == DF::kHeads && num(c, "num_key_value_heads") == DF::kKvHeads &&
            num(c, "head_dim") == DF::kHeadDim && num(c, "intermediate_size") == DF::kInter &&
            num(c, "sliding_window") == DF::kWindow && num(d, "block_size") == DF::kBlock &&
            num(d, "mask_token_id") == DF::kMaskId && num(d, "conv_kernel_size") == 2 &&
            num(d, "conv_group_size") == DF::kConvGroup && num(d, "selector_rank") == DF::kSelRank &&
            num(d, "selector_top_k") == DF::kSelK && c.has("is_causal") && c["is_causal"].b &&
            c.has("rope_theta") && c["rope_theta"].as_num() == double(DF::kRopeTheta);
  const Json& tl = d["target_layer_ids"];
  ok = ok && tl.arr.size() == size_t(DF::kTargets);
  for (int i = 0; ok && i < DF::kTargets; i++) ok = tl[i].as_int() == DF::kTargetLayers[i];
  Q27_CHECK(ok, dir + ": a DFlash 2 drafter of other dimensions than Qwen4-35B-A3B's (RadixArk/Qwen4-35B-A3B-Dflash2)");

  auto info = [&](const std::string& n, int64_t rows, int64_t cols) -> const TensorInfo& {
    const TensorInfo& t = f.info(n);
    Q27_CHECK(t.dtype == "BF16" && t.numel() == rows * cols, n + ": expected BF16 of the expected size");
    return t;
  };
  // BF16 tensors stacked along the rows (host)
  auto host_cat = [&](const std::vector<std::string>& names, int64_t cols, int64_t& rows) {
    std::vector<std::pair<std::string, int64_t>> parts;
    rows = 0;
    for (const auto& n : names) {
      const int64_t r = f.info(n).numel() / cols;
      info(n, r, cols);
      parts.push_back({n, r});
      rows += r;
    }
    std::vector<uint16_t> v(size_t(rows * cols));
    int64_t at = 0;
    for (const auto& [n, r] : parts) {
      f.read(n, v.data() + at * cols);
      at += r;
    }
    return v;
  };
  auto bf_cat = [&](const std::vector<std::string>& names, int64_t cols) -> const bf16* {
    int64_t rows = 0;
    const std::vector<uint16_t> v = host_cat(names, cols, rows);
    bf16* p = dalloc_t<bf16>(v.size());
    Q27_CUDA(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
    return p;
  };
  auto q8_cat = [&](const std::vector<std::string>& names, int64_t cols, LinearGg& l) {
    int64_t rows = 0;
    const std::vector<uint16_t> v = host_cat(names, cols, rows);
    const std::vector<uint8_t> q = to_q8_0(v, rows, cols);
    tile_host(q.data(), rows, cols, cols / 32 * 34, GgType::kQ8_0, l);
  };
  auto f32 = [&](const std::string& n, int64_t count) -> const float* {
    info(n, count, 1);
    std::vector<uint16_t> h(count);
    f.read(n, h.data());
    std::vector<float> v(count);
    for (int64_t i = 0; i < count; i++) v[i] = bf16_bits_to_f32(h[i]);
    float* p = dalloc_t<float>(count);
    Q27_CUDA(cudaMemcpy(p, v.data(), count * 4, cudaMemcpyHostToDevice));
    return p;
  };
  q8_cat({"fc.weight"}, DF::kCtxIn, df_fc_);
  df_hnorm_ = f32("hidden_norm.weight", kD);
  df_norm_ = f32("norm.weight", kD);
  df_hproj_ = bf_cat({"candidate_selector.hidden_projection.weight"}, kD);
  info("candidate_selector.predecessor_codebook", M::kVocab, DF::kSelRank);
  df_pred_ = bf_cat({"candidate_selector.predecessor_codebook"}, DF::kSelRank);
  info("candidate_selector.successor_codebook", M::kVocab, DF::kSelRank);
  df_succ_ = bf_cat({"candidate_selector.successor_codebook"}, DF::kSelRank);
  std::vector<std::string> ctx_kv;
  for (int l = 0; l < DF::kLayers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    DfLayer& L = df_l_[l];
    L.in_norm = f32(p + "input_layernorm.weight", kD);
    L.post_norm = f32(p + "post_attention_layernorm.weight", kD);
    L.q_norm = f32(p + "self_attn.q_norm.weight", DF::kHeadDim);
    L.k_norm = f32(p + "self_attn.k_norm.weight", DF::kHeadDim);
    L.attn_base = f32(p + "attention_conv.base_kernel", 4 * kD);
    L.mlp_base = f32(p + "mlp_conv.base_kernel", 4 * kD);
    info(p + "attention_conv.kernel_projection.weight", DF::kCoef, kD);
    info(p + "mlp_conv.kernel_projection.weight", DF::kCoef, kD);
    L.attn_kproj = bf_cat({p + "attention_conv.kernel_projection.weight"}, kD);
    L.mlp_kproj = bf_cat({p + "mlp_conv.kernel_projection.weight"}, kD);
    info(p + "self_attn.q_proj.weight", DF::kHeads * DF::kHeadDim, kD);
    info(p + "self_attn.k_proj.weight", DF::kKvHeads * DF::kHeadDim, kD);
    info(p + "self_attn.v_proj.weight", DF::kKvHeads * DF::kHeadDim, kD);
    q8_cat({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, kD, L.qkv);
    info(p + "self_attn.o_proj.weight", kD, DF::kHeads * DF::kHeadDim);
    q8_cat({p + "self_attn.o_proj.weight"}, DF::kHeads * DF::kHeadDim, L.o);
    info(p + "mlp.gate_proj.weight", DF::kInter, kD);
    info(p + "mlp.up_proj.weight", DF::kInter, kD);
    q8_cat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, kD, L.gate_up);
    info(p + "mlp.down_proj.weight", kD, DF::kInter);
    q8_cat({p + "mlp.down_proj.weight"}, DF::kInter, L.down);
    ctx_kv.push_back(p + "self_attn.k_proj.weight");
    ctx_kv.push_back(p + "self_attn.v_proj.weight");
  }
  q8_cat(ctx_kv, kD, df_ctx_kv_);  // the context rows' k | v of every layer in one product
  std::fill(std::begin(df_tap_), std::end(df_tap_), -1);
  for (int i = 0; i < DF::kTargets; i++) df_tap_[DF::kTargetLayers[i] + 1] = i;
  f.drop_cache_all();
  dflash_ = true;
  log("qwen4: DFlash 2 drafter loaded from %s", dir.c_str());
}

void Qwen4Model::df_alloc() {
  df_rows_ = std::max(int(kSpecMax), std::min(chunk_, DF::kWindow));
  const size_t ring = size_t(DF::kLayers) * DF::kRing * DF::kKvHeads * DF::kHeadDim;
  df_ring_k_ = dalloc_t<float>(ring);
  df_ring_v_ = dalloc_t<float>(ring);
  Q27_CUDA(cudaMemset(df_ring_k_, 0, ring * 4));
  Q27_CUDA(cudaMemset(df_ring_v_, 0, ring * 4));
  df_taps_ = dalloc_t<float>(size_t(df_rows_) * DF::kCtxIn);
  df_ctx_ = dalloc_t<float>(size_t(df_rows_) * kD);
  df_kv_ = dalloc_t<float>(size_t(df_rows_) * DF::kLayers * DF::kKv);
  df_xq_ = dalloc_t<int8_t>(size_t(df_rows_) * DF::kCtxIn);
  df_xds_ = dalloc_t<float2>(size_t(df_rows_) * DF::kCtxIn / 32);
  // (the block buffers: one block per lane of a batched step, nlanes_)
  const int B = DF::kBlock * nlanes_, ND = DF::kDraft * nlanes_;
  df_ids_ = dalloc_t<int32_t>(B);
  const std::vector<int32_t> mask(B, DF::kMaskId);
  Q27_CUDA(cudaMemcpy(df_ids_, mask.data(), B * 4, cudaMemcpyHostToDevice));
  df_lids_ = dalloc_t<int32_t>(B);
  df_masks_ = dalloc_t<int32_t>(B);
  Q27_CUDA(cudaMemcpy(df_masks_, mask.data(), B * 4, cudaMemcpyHostToDevice));
  df_x_ = dalloc_t<float>(B * kD);
  df_hn_ = dalloc_t<float>(B * kD);
  df_hc_ = dalloc_t<float>(B * kD);
  df_coef_ = dalloc_t<float>(B * DF::kCoef);
  df_qkv_ = dalloc_t<float>(B * DF::kQkv);
  df_q_ = dalloc_t<float>(B * DF::kHeads * DF::kHeadDim);
  df_ao_ = dalloc_t<float>(B * DF::kHeads * DF::kHeadDim);
  df_y_ = dalloc_t<float>(B * kD);
  df_gu_ = dalloc_t<float>(B * 2 * DF::kInter);
  df_act_ = dalloc_t<float>(B * DF::kInter);
  df_hp_ = dalloc_t<float>(ND * DF::kSelRank);
  df_cv_ = dalloc_t<float>(ND * DF::kSelK);
  df_ci_ = dalloc_t<int32_t>(ND * DF::kSelK);
  df_lat_ = dalloc_t<float>(size_t(nlanes_) * DF::kDraft * DF::kSelK * DF::kSelK);
  df_out_ = dalloc_t<int32_t>(ND);
  df_ws_ = dalloc_t<float>(std::max(size_t(nlanes_) * qw4::df_attn_ws_floats(), qw4::df_top16_ws_floats(ND)));
}

void Qwen4Model::df_mm(const LinearGg& l, const float* x, int64_t ld, int T, float* y) {
  quant_q8_1(x, ld, T, l.in, df_xq_, df_xds_, s_);
  mm(l, df_xq_, df_xds_, T, y);
}

// Layer i's attention input x_ (its last df_rows_ rows) -> context feature df_tap_[i] of those rows.
void Qwen4Model::df_tap(int i, int T) {
  const int n = std::min(T, df_rows_);
  Q27_CUDA(cudaMemcpy2DAsync(df_taps_ + size_t(df_tap_[i]) * kD, size_t(DF::kCtxIn) * 4, x_ + size_t(T - n) * kD,
                             size_t(kD) * 4, size_t(kD) * 4, n, cudaMemcpyDeviceToDevice, s_));
}

void Qwen4Model::df_ctx_proj(int n) {
  if (n <= 0) return;
  df_mm(df_fc_, df_taps_, DF::kCtxIn, n, df_ctx_);
  qw4::df_rms_rows(df_ctx_, kD, n, kD, df_hnorm_, DF::kEps, df_ctx_, s_);
  df_mm(df_ctx_kv_, df_ctx_, kD, n, df_kv_);
}

void Qwen4Model::df_ctx_store(int r0, int n) {
  if (n <= 0) return;
  constexpr int KV = DF::kLayers * DF::kKv;
  const size_t ring = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim;
  for (int l = 0; l < DF::kLayers; l++)
    qw4::df_qk(df_kv_ + size_t(r0) * KV + l * DF::kKv, KV, 0, 0, DF::kKvHeads * DF::kHeadDim, nullptr, df_l_[l].k_norm,
               pos_d_, -n, n, nullptr, df_ring_k_ + l * ring, df_ring_v_ + l * ring, s_);
}

// The first n rows of df_taps_ at positions *pos_d_ - n .. *pos_d_ - 1: fc, hidden_norm, every layer's k / v, the
// keys' norm and RoPE, into the rings.
void Qwen4Model::df_ctx(int n) {
  if (n <= 0) return;
  df_mm(df_fc_, df_taps_ + size_t(lrow_) * DF::kCtxIn, DF::kCtxIn, n, df_ctx_);  // (a lane: its rows)
  qw4::df_rms_rows(df_ctx_, kD, n, kD, df_hnorm_, DF::kEps, df_ctx_, s_);
  constexpr int KV = DF::kLayers * DF::kKv;
  df_mm(df_ctx_kv_, df_ctx_, kD, n, df_kv_);
  df_ctx_store(0, n);
}

// The block [anchor (from h_io_), mask x 7] at *pos_d_ .. through the drafter, the candidates and the walk -> df_out_.
void Qwen4Model::df_draft_body() {
  constexpr int B = DF::kBlock, ND = DF::kDraft, AQ = DF::kHeads * DF::kHeadDim;
  float* ws = lin_ws_[0];
  const size_t wsb = lin_ws_bytes_;
  Q27_CUDA(cudaMemcpyAsync(df_ids_, h_io_, 4, cudaMemcpyHostToDevice, s_));
  qw4::iq4nl_rows(embed_, embed_row_bytes_, df_ids_, B, kD, df_x_, s_);
  const size_t ring = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim;
  for (int l = 0; l < DF::kLayers; l++) {
    const DfLayer& L = df_l_[l];
    float *rk = df_ring_k_ + l * ring, *rv = df_ring_v_ + l * ring;
    // attention between the two halves of its convolution (coefficients from the normed input)
    qw4::df_rms_rows(df_x_, kD, B, kD, L.in_norm, DF::kEps, df_hn_, s_);
    qw4::linear_bf16w(df_hn_, kD, L.attn_kproj, B, DF::kCoef, kD, df_coef_, ws, wsb, s_);
    qw4::df_conv(df_hn_, df_coef_, 0, L.attn_base, B, df_hc_, false, s_);
    df_mm(L.qkv, df_hc_, kD, B, df_qkv_);
    qw4::df_qk(df_qkv_, DF::kQkv, DF::kHeads, AQ, AQ + DF::kKvHeads * DF::kHeadDim, L.q_norm, L.k_norm, pos_d_, 0, B,
               df_q_, rk, rv, s_);
    qw4::df_attn(df_q_, rk, rv, pos_d_, B, df_ao_, df_ws_, s_);
    df_mm(L.o, df_ao_, AQ, B, df_y_);
    qw4::df_conv(df_y_, df_coef_, 1, L.attn_base, B, df_x_, true, s_);
    // the MLP, likewise
    qw4::df_rms_rows(df_x_, kD, B, kD, L.post_norm, DF::kEps, df_hn_, s_);
    qw4::linear_bf16w(df_hn_, kD, L.mlp_kproj, B, DF::kCoef, kD, df_coef_, ws, wsb, s_);
    qw4::df_conv(df_hn_, df_coef_, 0, L.mlp_base, B, df_hc_, false, s_);
    df_mm(L.gate_up, df_hc_, kD, B, df_gu_);
    qw4::df_silu_mul(df_gu_, B, df_act_, s_);
    df_mm(L.down, df_act_, DF::kInter, B, df_y_);
    qw4::df_conv(df_y_, df_coef_, 1, L.mlp_base, B, df_x_, true, s_);
  }
  // rows 1..7: the final norm, the lm_head's top-16, the selector's projection and walk
  qw4::df_rms_rows(df_x_ + kD, kD, ND, kD, df_norm_, DF::kEps, df_hn_, s_);
  quant(df_hn_, kD, ND, kD);
  const LinearGg& head = vocab_lm_.out ? vocab_lm_ : lm_head_;
  mm(head, ND, logits_);
  qw4::df_top16(logits_, ND, head.out, df_cv_, df_ci_, df_ws_, s_);  // (logits: the walk is the same as on log-probs)
  if (vocab_lm_.out) qw4::map_ids(df_ci_, ND * DF::kSelK, vocab_ids_d_, s_);
  qw4::linear_bf16w(df_hn_, kD, df_hproj_, ND, DF::kSelRank, kD, df_hp_, ws, wsb, s_);
  qw4::df_select(df_cv_, df_ci_, df_hp_, df_pred_, df_succ_, df_ids_, df_lat_, df_out_, s_);
}

// The blocks of the lanes_ (all DFlash 2, n of them) in one pass, block z in rows B z ..: the anchor from lane z's
// h_io_, the products, convolutions and the lm_head over every block's rows (the same per row as one block's), the
// attention on lane z's ring at its position, its selector -> df_out_ + nd z. A block is its first nd + 1 rows only
// (the anchor and the nd masks whose drafts are verified): the drafter is causal (attention, the convolutions'
// previous row), so they are the same as a whole block's (QWEN4_DF_TRIM=0: whole blocks).
void Qwen4Model::df_draft_lanes_body(int nd) {
  constexpr int AQ = DF::kHeads * DF::kHeadDim;
  const int ND = std::clamp(nd, 1, DF::kDraft);
  static const bool trim = [] {
    const char* e = getenv("QWEN4_DF_TRIM");
    return !(e && atoi(e) == 0);
  }();
  const int B = trim ? ND + 1 : DF::kBlock;
  const int n = int(lanes_.size()), R = n * B;
  float* ws = lin_ws_[0];
  const size_t wsb = lin_ws_bytes_;
  Q27_CUDA(cudaMemcpyAsync(df_lids_, df_masks_, size_t(R) * 4, cudaMemcpyDeviceToDevice, s_));
  each_lane([&](int z, int, int) {
    Q27_CUDA(cudaMemcpyAsync(df_lids_ + z * B, h_io_, 4, cudaMemcpyHostToDevice, s_));
  });
  qw4::iq4nl_rows(embed_, embed_row_bytes_, df_lids_, R, kD, df_x_, s_);
  const size_t ring = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim;
  for (int l = 0; l < DF::kLayers; l++) {
    const DfLayer& L = df_l_[l];
    qw4::df_rms_rows(df_x_, kD, R, kD, L.in_norm, DF::kEps, df_hn_, s_);
    qw4::linear_bf16w(df_hn_, kD, L.attn_kproj, R, DF::kCoef, kD, df_coef_, ws, wsb, s_, true);
    qw4::df_conv(df_hn_, df_coef_, 0, L.attn_base, R, df_hc_, false, s_, B);
    df_mm(L.qkv, df_hc_, kD, R, df_qkv_);
    qw4::DfLanes dl{};
    each_lane([&](int z, int, int) {
      dl.n = z + 1;
      dl.pos[z] = pos_d_;
      dl.rk[z] = df_ring_k_ + l * ring;
      dl.rv[z] = df_ring_v_ + l * ring;
    });
    qw4::df_qk_lanes(df_qkv_, DF::kQkv, DF::kHeads, AQ, AQ + DF::kKvHeads * DF::kHeadDim, L.q_norm, L.k_norm, dl, B,
                     df_q_, s_);
    qw4::df_attn_lanes(df_q_, dl, B, df_ao_, df_ws_, s_);
    df_mm(L.o, df_ao_, AQ, R, df_y_);
    qw4::df_conv(df_y_, df_coef_, 1, L.attn_base, R, df_x_, true, s_, B);
    qw4::df_rms_rows(df_x_, kD, R, kD, L.post_norm, DF::kEps, df_hn_, s_);
    qw4::linear_bf16w(df_hn_, kD, L.mlp_kproj, R, DF::kCoef, kD, df_coef_, ws, wsb, s_, true);
    qw4::df_conv(df_hn_, df_coef_, 0, L.mlp_base, R, df_hc_, false, s_, B);
    df_mm(L.gate_up, df_hc_, kD, R, df_gu_);
    qw4::df_silu_mul(df_gu_, R, df_act_, s_);
    df_mm(L.down, df_act_, DF::kInter, R, df_y_);
    qw4::df_conv(df_y_, df_coef_, 1, L.mlp_base, R, df_x_, true, s_, B);
  }
  for (int z = 0; z < n; z++)  // rows 1..7 of each block, packed
    qw4::df_rms_rows(df_x_ + (size_t(z) * B + 1) * kD, kD, ND, kD, df_norm_, DF::kEps, df_hn_ + size_t(z) * ND * kD,
                     s_);
  quant(df_hn_, kD, n * ND, kD);
  const LinearGg& head = vocab_lm_.out ? vocab_lm_ : lm_head_;
  mm(head, n * ND, logits_);
  qw4::df_top16(logits_, n * ND, head.out, df_cv_, df_ci_, df_ws_, s_);
  if (vocab_lm_.out) qw4::map_ids(df_ci_, n * ND * DF::kSelK, vocab_ids_d_, s_);
  qw4::linear_bf16w(df_hn_, kD, df_hproj_, n * ND, DF::kSelRank, kD, df_hp_, ws, wsb, s_, true);
  qw4::df_select_lanes(df_cv_, df_ci_, df_hp_, df_pred_, df_succ_, df_lids_, B, n, ND, df_lat_, df_out_, s_);
}

void Qwen4Model::dflash_draft_launch(int32_t anchor) {
  Q27_CHECK(dflash_, "dflash_draft: no DFlash 2 drafter loaded");
  Q27_CHECK(anchor >= 0 && anchor < M::kVocab, "dflash_draft: token id out of range");
  Q27_CHECK(pos_ + DF::kBlock <= max_tokens_, "dflash_draft: no room for a block within max_tokens");
  drop_pending();
  h_io_[0] = anchor;
  graph_run(dgraphs_, 0, [&] { df_draft_body(); });
}

void Qwen4Model::dflash_draft(int32_t anchor, int32_t* drafts) {
  dflash_draft_launch(anchor);
  Q27_CUDA(cudaMemcpyAsync(io_ti(), df_out_, DF::kDraft * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(drafts, io_ti(), DF::kDraft * 4);
}

}  // namespace q27

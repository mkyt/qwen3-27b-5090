// Qwen4-35B-A3B runner, first version: one sequence, the GGUF weights on the device (GEMMs of common/gguf.cu
// with q8_1 activations, as llama.cpp), the n-gram table in mapped pinned host memory, f16 KV, no CUDA Graph.
// The computation is reference/qwen4/model.py's.
#pragma once

#include <cuda_fp16.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "linear.h"
#include "ops.h"
#include "qwen4.h"

namespace q27 {

class SafeTensors;

class Qwen4Model {
 public:
  using M = Qwen4_35B_A3B;
  // gguf: the model GGUF (the first file of unsloth's two) or a directory holding it; the n-gram table is the second
  // file next to it (QWEN4_PLE_TABLE names another one). prefill_chunk: tokens per forward call at most.
  Qwen4Model(const std::string& gguf, int max_tokens, int prefill_chunk);
  ~Qwen4Model();
  Qwen4Model(const Qwen4Model&) = delete;
  Qwen4Model& operator=(const Qwen4Model&) = delete;

  void reset();
  int pos() const { return pos_; }
  int max_tokens() const { return max_tokens_; }
  // Runs n tokens; for every position the top-k next-token log-probs, handed to sink(position, ids, logp).
  void forward_topk(const int32_t* ids, int n, int k,
                    const std::function<void(int, const int32_t*, const float*)>& sink);
  // Tests: runs n <= prefill_chunk tokens through layers 0..layer and copies the residual streams h [n][4][2048] to
  // out (layer = kLayers: the lm_head's input, [n][2048]).
  void forward_hidden(const int32_t* ids, int n, int layer, float* out);

 private:
  struct Layer {
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    LinearGg hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    // GDN
    LinearGg qkvz, ba, ssm_out;
    const float *conv_w = nullptr, *ssm_a = nullptr, *dt = nullptr, *ssm_norm = nullptr;
    // QSA
    LinearGg q, k, v, o;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    const bf16 *idx_q = nullptr, *idx_k = nullptr;
    // MoE
    const float *router = nullptr, *sh_gate_inp = nullptr;
    LinearGg gate_e, up_e, down_e;  // all experts: [256 * out][in]
    LinearGg sh_gate, sh_up, sh_down;
    // PLE (layer kPleLayer)
    const bf16 *ple_key = nullptr, *ple_value = nullptr;
    const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
  };
  struct State {  // per layer
    float* conv = nullptr;    // GDN [8192][3]
    float* ssm = nullptr;     // GDN [32][128][128] (grouped value heads)
    __half *kc = nullptr, *vc = nullptr;  // QSA [L][2][256]
    float *idx_raw = nullptr, *idx_pooled = nullptr;  // QSA [L][128], [L / 4 + 1][128]
  };

  void load(const std::string& model_path, const std::string& table_path);
  void* dalloc(size_t bytes);
  template <class T>
  T* dalloc_t(size_t n) {
    return static_cast<T*>(dalloc(n * sizeof(T)));
  }
  void load_linear(const SafeTensors& f, const std::string& name, LinearGg& l, int pad_rows = 0);
  const float* load_f32(const SafeTensors& f, const std::string& name, int64_t expect);
  const bf16* load_bf16(const SafeTensors& f, const std::string& name, int64_t expect);
  void load_table(const SafeTensors& f);
  void alloc_buffers();

  // q8_1 activation x [T][K] (rows ld apart) into the shared buffer, then d [T][l.out] = x . W^T.
  void quant(const float* x, int64_t ld, int T, int K);
  void mm(const LinearGg& l, const int8_t* a, const float2* ds, int T, float* d);
  void mm(const LinearGg& l, int T, float* d) { mm(l, xq_, xds_, T, d); }
  LinearGg expert(const LinearGg& all, int e) const;

  void forward(const int32_t* ids, int T);  // one chunk; leaves the mixed hidden states in x_
  void hc_pre(const Layer& L, bool attn, int T);  // -> x_ (sub-layer input), lo_ (inject logits)
  void ple(const Layer& L, int T);
  void gdn(int i, int T);
  void qsa(int i, int T);
  void moe(int i, int T);

  int max_tokens_ = 0, chunk_ = 0, pos_ = 0;
  int stop_ = -1;  // forward_hidden: the last layer to run
  cudaStream_t s_ = nullptr;
  std::vector<void*> allocs_;
  std::vector<Layer> layers_;
  std::vector<State> st_;
  const uint8_t* embed_ = nullptr;  // token_embd, IQ4_NL rows on the device
  int64_t embed_row_bytes_ = 0;
  const float* out_norm_ = nullptr;
  LinearGg out_down_, out_up_, lm_head_;
  void* table_host_ = nullptr;      // the n-gram table, mapped pinned host memory
  const uint8_t* table_ = nullptr;  // its device pointer
  int64_t table_row_bytes_ = 0;
  qw4::PleIds ple_ids_{};
  float* ple_hist_ = nullptr;       // [8192][9]
  int32_t* ple_prev_ = nullptr;     // [2]

  // Activation buffers (chunk_ rows)
  int32_t* ids_d_ = nullptr;
  float *x_ = nullptr, *h_ = nullptr, *xn_ = nullptr, *lo_ = nullptr, *act_ = nullptr, *gate8_ = nullptr,
        *y_ = nullptr;
  int8_t* xq_ = nullptr;
  float2* xds_ = nullptr;
  void* skinny_ws_ = nullptr;
  size_t skinny_ws_bytes_ = 0;
  // GDN
  float *qkvz_ = nullptr, *ba_ = nullptr, *conv_ = nullptr, *gq_ = nullptr, *gk_ = nullptr, *gv_ = nullptr,
        *gg_ = nullptr, *gbeta_ = nullptr, *go_ = nullptr, *gout_ = nullptr;
  void* chunk_ws_ = nullptr;
  // QSA
  float *qg_ = nullptr, *kk_ = nullptr, *vv_ = nullptr, *qn_ = nullptr, *kn_ = nullptr, *idxk_ = nullptr,
        *idxq_ = nullptr, *idxqn_ = nullptr, *ao_ = nullptr, *sel_ws_ = nullptr;
  int32_t *sel_ = nullptr, *nsel_ = nullptr;
  // MoE
  float *rlog_ = nullptr, *ew_ = nullptr, *sg_ = nullptr, *shg_ = nullptr, *shu_ = nullptr, *sh_ = nullptr,
        *eg_ = nullptr, *eu_ = nullptr, *ey_ = nullptr;
  int32_t *eids_ = nullptr, *emap_ = nullptr, *eslot_ = nullptr;
  int8_t *exq_ = nullptr, *ehq_ = nullptr;
  float2 *exds_ = nullptr, *ehds_ = nullptr;
  std::vector<int32_t> h_eids_, h_map_, h_slot_;
  std::vector<int> h_count_, h_off_;
  // PLE
  int32_t* prow_ = nullptr;
  float *pemb_ = nullptr, *pkey_ = nullptr, *pval_ = nullptr, *pscore_ = nullptr;
  // Output
  static constexpr int kLogitRows = 128;
  float* logits_ = nullptr;
  int32_t* top_i_ = nullptr;
  float* top_l_ = nullptr;
};

}  // namespace q27

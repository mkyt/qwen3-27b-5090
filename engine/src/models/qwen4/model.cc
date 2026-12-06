// Qwen4-35B-A3B runner (model.h). The layer code follows reference/qwen4/model.py line by line.
#include "model.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <filesystem>
#include <thread>

#include "fs.h"
#include "kernels.h"
#include "ops.h"
#include "safetensors.h"

namespace q27 {

template <class Mt>
size_t gdn_chunk_ws_bytes(int T);
template <class Mt>
void gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                 float* state, float* o, void* ws, cudaStream_t s);
template <class Mt>
void gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                   float* state, float* o, cudaStream_t s);

namespace {

using M = Qwen4_35B_A3B;
constexpr int kD = M::kHidden;
constexpr int kHD = M::kHc * M::kHidden;
constexpr int kQkvz = M::kConvDim + M::kVHeads * M::kVDim;  // 12288: qkv | z
constexpr int kGdnIn = kQkvz + 2 * M::kVHeads;                 // 12352: qkv | z | beta | alpha (one GEMM)
constexpr int kQg = 2 * M::kHeads * M::kHeadDim;               // 8192: q | gate per head
constexpr int kKv = M::kKvHeads * M::kHeadDim;                 // 512
constexpr int kQkv = kQg + 2 * kKv;                            // 9216: q | gate, k, v (one GEMM)
constexpr int kRouter = M::kExperts + 1;                       // 257: the router | the shared expert's gate
constexpr size_t kStage = size_t(64) << 20;
constexpr int kGgmlF32 = 0, kGgmlF16 = 1, kGgmlBf16 = 30;

bool is_prime(int64_t n) {
  if (n < 2) return false;
  for (int64_t i = 2; i * i <= n; i++)
    if (n % i == 0) return false;
  return true;
}

// The model GGUF in a path (a file, or the first file of a split model in a directory).
std::string model_file(const std::string& path) {
  namespace fs = std::filesystem;
  const fs::path p = fs_path(path);
  if (!fs::is_directory(p)) return path;
  std::vector<std::string> found;
  for (const auto& e : fs::directory_iterator(p)) {
    const std::string n = e.path().filename().string();
    if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf" && n.find("-00001-of-") != std::string::npos)
      found.push_back(e.path().string());
  }
  Q27_CHECK(found.size() == 1, path + ": expected one GGUF file named *-00001-of-*.gguf");
  return found[0];
}

std::string table_file(const std::string& model) {
  std::string t = env_path("QWEN4_PLE_TABLE");
  if (!t.empty()) return t;
  const size_t at = model.rfind("-00001-of-00002");
  Q27_CHECK(at != std::string::npos, model + ": set QWEN4_PLE_TABLE to the GGUF file of the n-gram table");
  t = model;
  t.replace(at, 15, "-00002-of-00002");
  return t;
}

}  // namespace

Qwen4Model::Qwen4Model(const std::string& gguf, int max_tokens, int prefill_chunk)
    : max_tokens_(max_tokens), chunk_(prefill_chunk) {
  Q27_CHECK(max_tokens_ >= 16 && chunk_ >= 1 && chunk_ <= 8192, "max_tokens >= 16, prefill_chunk 1..8192");
  max_tokens_ = (max_tokens_ + 63) / 64 * 64;
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&s2_, cudaStreamNonBlocking));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
  const std::string mf = model_file(gguf);
  load(mf, table_file(mf));
  alloc_buffers();
  reset();
}

Qwen4Model::~Qwen4Model() {
  if (s_) cudaStreamSynchronize(s_);
  for (void* p : allocs_) cudaFree(p);
  for (auto& g : graphs_)
    if (g.second) cudaGraphExecDestroy(g.second);
  if (table_host_) cudaFreeHost(table_host_);
  if (h_io_) cudaFreeHost(h_io_);
  if (ev_fork_) cudaEventDestroy(ev_fork_);
  if (ev_join_) cudaEventDestroy(ev_join_);
  if (s2_) cudaStreamDestroy(s2_);
  if (s_) cudaStreamDestroy(s_);
}

void* Qwen4Model::dalloc(size_t bytes) {
  void* p = nullptr;
  Q27_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 256)));
  allocs_.push_back(p);
  return p;
}

// ---------------------------------------------------------------- loading

void Qwen4Model::load_linear(const SafeTensors& f, const std::string& name, LinearGg& l, int pad_rows) {
  load_linear_cat(f, {name}, l, pad_rows);
}

// The tensors' rows one after the other in one tiled matrix (the same block type and columns; the rows of all but
// the last a multiple of 16), padded with zero rows to pad_rows.
void Qwen4Model::load_linear_cat(const SafeTensors& f, const std::vector<std::string>& names, LinearGg& l,
                                 int pad_rows) {
  int64_t total = 0, cols = 0;
  for (size_t j = 0; j < names.size(); j++) {
    const TensorInfo& info = f.info(names[j]);
    Q27_CHECK(info.ggml >= 0 && gg_supported(info.ggml), names[j] + ": not a supported GGUF block type");
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < info.shape.size(); i++) rows *= info.shape[i];
    Q27_CHECK(j == 0 || (GgType(info.ggml) == l.type && info.shape.back() == cols), names[j] + ": type or width");
    Q27_CHECK(j + 1 == names.size() || rows % 16 == 0, names[j] + ": rows a multiple of 16");
    l.type = GgType(info.ggml), cols = info.shape.back();
    total += rows;
  }
  const int64_t alloc_rows = pad_rows ? pad_rows : total;
  Q27_CHECK(alloc_rows >= total && alloc_rows % 16 == 0 && cols % 256 == 0 && alloc_rows <= INT32_MAX,
            names[0] + ": rows a multiple of 16, columns of 256");
  l.out = int(alloc_rows), l.in = int(cols);
  uint8_t* dst = static_cast<uint8_t*>(dalloc(size_t(gg_tiled_bytes(l.type, alloc_rows, cols))));
  l.w = dst;
  int64_t at = 0;
  for (size_t j = 0; j < names.size(); j++) {
    const TensorInfo& info = f.info(names[j]);
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < info.shape.size(); i++) rows *= info.shape[i];
    const int64_t room = j + 1 == names.size() ? alloc_rows - at : rows;
    tile_rows(f, names[j], rows, cols, info.row_bytes, l.type, room, dst + gg_tiled_bytes(l.type, at, cols));
    at += room;
  }
}

// rows of the tensor `name` (rb bytes each) tiled into dst, then zero rows up to alloc_rows (a multiple of 16).
void Qwen4Model::tile_rows(const SafeTensors& f, const std::string& name, int64_t rows, int64_t cols, int64_t rb,
                           GgType type, int64_t alloc_rows, uint8_t* dst) {
  static uint8_t* stage = nullptr;
  static uint8_t* tmp = nullptr;
  if (!stage) {
    Q27_CUDA(cudaMallocHost(&stage, kStage));
    Q27_CUDA(cudaMalloc(&tmp, kStage));
  }
  const int64_t step = std::max<int64_t>(16, int64_t(kStage) / rb / 16 * 16);
  for (int64_t r0 = 0; r0 < alloc_rows; r0 += step) {
    const int64_t n = std::min(step, alloc_rows - r0), nsrc = std::clamp<int64_t>(rows - r0, 0, n);
    if (nsrc < n) Q27_CUDA(cudaMemsetAsync(tmp, 0, size_t(n * rb), s_));
    if (nsrc > 0) {
      f.read_range(name, r0 * rb, nsrc * rb, stage);
      Q27_CUDA(cudaMemcpyAsync(tmp, stage, size_t(nsrc * rb), cudaMemcpyHostToDevice, s_));
    }
    gg_tile(tmp, type, int(n), int(cols), rb, dst + gg_tiled_bytes(type, r0, cols), s_);
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
}

const float* Qwen4Model::load_f32(const SafeTensors& f, const std::string& name, int64_t expect) {
  const TensorInfo& info = f.info(name);
  Q27_CHECK(info.numel() == expect, name + ": unexpected size");
  std::vector<float> v(expect);
  if (info.ggml == kGgmlF32) {
    f.read(name, v.data());
  } else if (info.ggml == kGgmlF16) {
    std::vector<__half> h(expect);
    f.read(name, h.data());
    for (int64_t i = 0; i < expect; i++) v[i] = __half2float(h[i]);
  } else {
    fail(name + ": expected F32 or F16");
  }
  float* d = dalloc_t<float>(expect);
  Q27_CUDA(cudaMemcpy(d, v.data(), expect * 4, cudaMemcpyHostToDevice));
  return d;
}

// F32 tensors one after the other (expect: the total number of values).
const float* Qwen4Model::load_f32_cat(const SafeTensors& f, const std::vector<std::string>& names, int64_t expect) {
  std::vector<float> all;
  for (const auto& n : names) {
    const TensorInfo& info = f.info(n);
    Q27_CHECK(info.ggml == kGgmlF32, n + ": expected F32");
    const size_t at = all.size();
    all.resize(at + size_t(info.nbytes / 4));
    f.read(n, all.data() + at);
  }
  Q27_CHECK(int64_t(all.size()) == expect, names[0] + ": unexpected size");
  float* d = dalloc_t<float>(all.size());
  Q27_CUDA(cudaMemcpy(d, all.data(), all.size() * 4, cudaMemcpyHostToDevice));
  return d;
}

const bf16* Qwen4Model::load_bf16(const SafeTensors& f, const std::string& name, int64_t expect) {
  const TensorInfo& info = f.info(name);
  Q27_CHECK(info.numel() == expect && info.ggml == kGgmlBf16, name + ": expected BF16 of the expected size");
  std::vector<uint16_t> v(expect);
  f.read(name, v.data());
  bf16* d = dalloc_t<bf16>(expect);
  Q27_CUDA(cudaMemcpy(d, v.data(), expect * 2, cudaMemcpyHostToDevice));
  return d;
}

void Qwen4Model::load_table(const SafeTensors& f) {
  const std::string name = "per_layer_token_embd.weight";
  const TensorInfo& info = f.info(name);
  Q27_CHECK(info.ggml == int(GgType::kIQ4NL) && info.shape.size() == 2 && info.shape[0] == M::kPleRows &&
                info.shape[1] == M::kPleHeadDim,
            name + ": expected IQ4_NL [160003584][128] (unsloth's table file)");
  table_row_bytes_ = info.row_bytes;
  const size_t bytes = size_t(info.nbytes);
  Q27_CUDA(cudaHostAlloc(&table_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
  const int nt = 8;
  const size_t part = size_t(256) << 20;
  std::vector<std::thread> th;
  std::exception_ptr err;
  std::mutex mu;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      try {
        for (size_t off = size_t(t) * part; off < bytes; off += size_t(nt) * part)
          f.read_range(name, int64_t(off), int64_t(std::min(part, bytes - off)),
                       static_cast<uint8_t*>(table_host_) + off);
      } catch (...) {
        std::lock_guard<std::mutex> g(mu);
        err = std::current_exception();
      }
    });
  for (auto& x : th) x.join();
  if (err) std::rethrow_exception(err);
  void* dp = nullptr;
  Q27_CUDA(cudaHostGetDevicePointer(&dp, table_host_, 0));
  table_ = static_cast<const uint8_t*>(dp);
  log("qwen4: n-gram table %.2f GB in pinned host memory", bytes / 1e9);
}

void Qwen4Model::load(const std::string& model_path, const std::string& table_path) {
  SafeTensors f(model_path), ft(table_path);
  const Json& m = f.gguf_meta();
  auto meta_int = [&](const std::string& k) {
    Q27_CHECK(m.has(k), model_path + ": no " + k);
    return m[k].as_int();
  };
  Q27_CHECK(m.has("general.architecture") && m["general.architecture"].as_str() == "qwen4exp",
            model_path + ": not a qwen4exp GGUF");
  Q27_CHECK(meta_int("qwen4exp.embedding_length") == kD && meta_int("qwen4exp.block_count") >= M::kLayers &&
                meta_int("qwen4exp.expert_count") == M::kExperts &&
                meta_int("qwen4exp.expert_used_count") == M::kExpertsUsed &&
                meta_int("qwen4exp.attention.head_count") == M::kHeads &&
                meta_int("qwen4exp.attention.head_count_kv") == M::kKvHeads &&
                meta_int("qwen4exp.hyper_connection.count") == M::kHc &&
                meta_int("qwen4exp.attention.indexer.top_k") == M::kIdxTopK &&
                meta_int("qwen4exp.ple.eos_token_id") == M::kPleEos,
            model_path + ": not Qwen4-35B-A3B (the dimensions this runtime is built for)");
  // n-gram ids: the multipliers (checked against the checkpoint's buffers) and the 16 heads' sizes, the
  // primes above the vocabulary base, with their running offsets.
  ple_ids_.mult[0] = 23703573157769LL, ple_ids_.mult[1] = 20109073645365LL, ple_ids_.mult[2] = 8052911324071LL;
  int64_t n = M::kPleVocabBase - 1, off = 0;
  for (int h = 0; h < M::kPleHeads; h++) {
    do n++;
    while (!is_prime(n));
    ple_ids_.vocab[h] = int32_t(n), ple_ids_.offset[h] = int32_t(off);
    off += n;
  }
  Q27_CHECK(off <= M::kPleRows && (off + 511) / 512 * 512 == M::kPleRows, "n-gram table: unexpected head sizes");

  const auto t0 = std::chrono::steady_clock::now();
  layers_.resize(M::kLayers);
  for (int i = 0; i < M::kLayers; i++) {
    Layer& L = layers_[i];
    const std::string b = "blk." + std::to_string(i) + ".";
    L.hc_attn_norm = load_f32(f, b + "hc_attn_norm.weight", kHD);
    L.hc_ffn_norm = load_f32(f, b + "hc_ffn_norm.weight", kHD);
    load_linear(f, b + "hc_attn_down_inject.weight", L.hc_attn_down, M::kHcDownPad);
    load_linear(f, b + "hc_attn_up.weight", L.hc_attn_up);
    load_linear(f, b + "hc_ffn_down_inject.weight", L.hc_ffn_down, M::kHcDownPad);
    load_linear(f, b + "hc_ffn_up.weight", L.hc_ffn_up);
    if (M::is_attn(i)) {
      load_linear_cat(f, {b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}, L.qkv);
      load_linear(f, b + "attn_output.weight", L.o);
      L.q_norm = load_f32(f, b + "attn_q_norm.weight", M::kHeadDim);
      L.k_norm = load_f32(f, b + "attn_k_norm.weight", M::kHeadDim);
      L.idx_q = load_bf16(f, b + "indexer.q_proj.weight", int64_t(M::kIdxHeads) * M::kIdxDim * kD);
      L.idx_k = load_bf16(f, b + "indexer.k_proj.weight", int64_t(M::kIdxDim) * kD);
      L.idx_q_norm = load_f32(f, b + "indexer.q_norm.weight", M::kIdxDim);
      L.idx_k_norm = load_f32(f, b + "indexer.k_norm.weight", M::kIdxDim);
      Q27_CHECK(f.info(b + "attn_q.weight").shape[0] == kQg && f.info(b + "attn_k.weight").shape[0] == kKv &&
                    L.qkv.out == kQkv && L.o.in == M::kHeads * M::kHeadDim,
                b + ": unexpected attention shapes");
    } else {
      load_linear_cat(f, {b + "attn_qkv_gate.weight", b + "ssm_beta_alpha.weight"}, L.qkvzba);
      load_linear(f, b + "ssm_out.weight", L.ssm_out);
      L.conv_w = load_f32(f, b + "ssm_conv1d.weight", int64_t(M::kConvDim) * M::kConvK);
      L.ssm_a = load_f32(f, b + "ssm_a", M::kVHeads);
      L.dt = load_f32(f, b + "ssm_dt.bias", M::kVHeads);
      L.ssm_norm = load_f32(f, b + "ssm_norm.weight", M::kVDim);
      Q27_CHECK(f.info(b + "attn_qkv_gate.weight").shape[0] == kQkvz && L.qkvzba.out == kGdnIn &&
                    L.ssm_out.in == M::kVHeads * M::kVDim,
                b + ": unexpected GDN shapes");
    }
    L.router = load_f32_cat(f, {b + "ffn_gate_inp.weight", b + "ffn_gate_inp_shexp.weight"}, int64_t(kRouter) * kD);
    load_linear(f, b + "ffn_gate_exps.weight", L.gate_e);
    load_linear(f, b + "ffn_up_exps.weight", L.up_e);
    load_linear(f, b + "ffn_down_exps.weight", L.down_e);
    load_linear_cat(f, {b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight"}, L.sh_gu);
    load_linear(f, b + "ffn_down_shexp.weight", L.sh_down);
    Q27_CHECK(L.gate_e.out == M::kExperts * M::kExpertInter && L.down_e.out == M::kExperts * kD &&
                  L.down_e.in == M::kExpertInter && L.sh_gu.out == 2 * M::kSharedInter,
              b + ": unexpected MoE shapes");
    if (i == M::kPleLayer) {
      L.ple_key = load_bf16(f, b + "ple_key.weight", int64_t(kHD) * kD);
      L.ple_value = load_bf16(f, b + "ple_value.weight", int64_t(kD) * kD);
      L.ple_nk = load_f32(f, b + "ple_norm_key.weight", kHD);
      L.ple_nq = load_f32(f, b + "ple_norm_query.weight", kHD);
      L.ple_nc = load_f32(f, b + "ple_norm_conv.weight", kHD);
      L.ple_conv = load_f32(f, b + "ple_conv1d.weight", int64_t(kHD) * M::kPleConvK);
    }
  }
  out_norm_ = load_f32(f, "output_hc_norm.weight", kHD);
  load_linear(f, "output_hc_down.weight", out_down_);
  load_linear(f, "output_hc_up.weight", out_up_);
  load_linear(f, "output.weight", lm_head_);
  Q27_CHECK(lm_head_.out == M::kVocab && out_down_.out == M::kHcRank, "output: unexpected shapes");
  {
    const TensorInfo& info = f.info("token_embd.weight");
    Q27_CHECK(info.ggml == int(GgType::kIQ4NL) && info.shape.size() == 2 && info.shape[0] == M::kVocab &&
                  info.shape[1] == kD,
              "token_embd.weight: expected IQ4_NL [248320][2048]");
    embed_row_bytes_ = info.row_bytes;
    std::vector<uint8_t> v(size_t(info.nbytes));
    f.read("token_embd.weight", v.data());
    uint8_t* d = dalloc_t<uint8_t>(v.size());
    Q27_CUDA(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
    embed_ = d;
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("qwen4: weights loaded in %.1f s", s);
  load_table(ft);
}

void Qwen4Model::alloc_buffers() {
  const int C = chunk_, L = max_tokens_;
  st_.resize(M::kLayers);
  for (int i = 0; i < M::kLayers; i++) {
    State& S = st_[i];
    if (M::is_attn(i)) {
      S.kc = dalloc_t<__half>(size_t(L) * M::kKvHeads * M::kHeadDim);
      S.vc = dalloc_t<__half>(size_t(L) * M::kKvHeads * M::kHeadDim);
      S.idx_raw = dalloc_t<float>(size_t(L) * M::kIdxDim);
      S.idx_pooled = dalloc_t<float>(size_t(L / M::kGroup + 1) * M::kIdxDim);
    } else {
      S.conv = dalloc_t<float>(size_t(M::kConvDim) * (M::kConvK - 1));
      S.ssm = dalloc_t<float>(size_t(M::kVHeads) * M::kKDim * M::kVDim);
    }
  }
  ple_hist_ = dalloc_t<float>(size_t(kHD) * M::kPleHist);
  ple_prev_ = dalloc_t<int32_t>(2);
  pos_d_ = dalloc_t<int>(1);
  zeros_ = dalloc_t<int32_t>(kMoeVecMax);
  Q27_CUDA(cudaMemset(zeros_, 0, kMoeVecMax * 4));
  Q27_CUDA(cudaHostAlloc(&h_io_, size_t(C) * 4 + size_t(2) * 64 * 4, cudaHostAllocDefault));

  ids_d_ = dalloc_t<int32_t>(C);
  x_ = dalloc_t<float>(size_t(C) * kD);
  h_ = dalloc_t<float>(size_t(C) * kHD);
  xn_ = dalloc_t<float>(size_t(C) * kHD);
  rinv_ = dalloc_t<float>(size_t(C) * M::kHc);
  lo_ = dalloc_t<float>(size_t(C) * M::kHcDownPad);
  act_ = dalloc_t<float>(size_t(C) * M::kHcRank);
  gate8_ = dalloc_t<float>(size_t(C) * kHD);
  y_ = dalloc_t<float>(size_t(C) * kD);
  xq_ = dalloc_t<int8_t>(size_t(C) * kHD);
  xds_ = dalloc_t<float2>(size_t(C) * kHD / 32);
  // skinny_gg's split partials: the largest over the projections (64 rows).
  const int shapes[][2] = {{M::kHcDownPad, kHD}, {kHD, M::kHcRank}, {kGdnIn, kD}, {kD, 4096}, {kQkv, kD},
                           {2 * M::kSharedInter, kD}, {kD, 512}, {M::kHcRank, kHD}, {M::kVocab, kD}};
  for (const auto& sh : shapes)
    skinny_ws_bytes_ = std::max(skinny_ws_bytes_, size_t(gg_splits(sh[0], sh[1])) * 64 * sh[0] * 4);
  skinny_ws_bytes_ = std::max(skinny_ws_bytes_, size_t(12) << 20);  // (gemm_gg_split: ~170 CTAs of 128 x 128 partials)
  skinny_ws_ = dalloc(skinny_ws_bytes_);

  qkvz_ = dalloc_t<float>(size_t(C) * kGdnIn);
  conv_ = dalloc_t<float>(size_t(C) * kHD);
  gq_ = dalloc_t<float>(size_t(C) * M::kKHeads * M::kKDim);
  gk_ = dalloc_t<float>(size_t(C) * M::kKHeads * M::kKDim);
  gv_ = dalloc_t<float>(size_t(C) * M::kVHeads * M::kVDim);
  gg_ = dalloc_t<float>(size_t(C) * M::kVHeads);
  gbeta_ = dalloc_t<float>(size_t(C) * M::kVHeads);
  go_ = dalloc_t<float>(size_t(C) * M::kVHeads * M::kVDim);
  chunk_ws_ = dalloc(gdn_chunk_ws_bytes<M>(C));

  qg_ = dalloc_t<float>(size_t(C) * kQkv);
  qn_ = dalloc_t<float>(size_t(C) * M::kHeads * M::kHeadDim);
  kn_ = dalloc_t<float>(size_t(C) * M::kKvHeads * M::kHeadDim);
  idxk_ = dalloc_t<float>(size_t(C) * M::kIdxDim);
  idxq_ = dalloc_t<float>(size_t(C) * M::kIdxHeads * M::kIdxDim);
  idxqn_ = dalloc_t<float>(size_t(C) * M::kIdxHeads * M::kIdxDim);
  sel_ws_ = static_cast<float*>(dalloc(qw4::qsa_select_ws_bytes(C, L)));
  attn_ws_ = static_cast<float*>(dalloc(qw4::qsa_attention_ws_bytes(C)));
  lin_ws_bytes_ = size_t(C) * 8 * 288 * 4;  // (the router's 8 K splits)
  lin_ws_[0] = static_cast<float*>(dalloc(lin_ws_bytes_));
  lin_ws_[1] = static_cast<float*>(dalloc(lin_ws_bytes_));
  sel_ = dalloc_t<int32_t>(size_t(C) * M::kSelGroups);
  nsel_ = dalloc_t<int32_t>(C);

  const size_t A = size_t(C) * M::kExpertsUsed;  // routed assignments
  rlog_ = dalloc_t<float>(size_t(C) * kRouter);
  ew_ = dalloc_t<float>(A);
  eids_ = dalloc_t<int32_t>(A);
  emap_ = dalloc_t<int32_t>(A);
  eslot_ = dalloc_t<int32_t>(A);
  shg_ = dalloc_t<float>(size_t(C) * 2 * M::kSharedInter);
  sh_ = dalloc_t<float>(size_t(C) * kD);
  eg_ = dalloc_t<float>(A * M::kExpertInter);
  eu_ = dalloc_t<float>(A * M::kExpertInter);
  ey_ = dalloc_t<float>(A * kD);
  exq_ = dalloc_t<int8_t>(A * kD);
  exds_ = dalloc_t<float2>(A * kD / 32);
  ehq_ = dalloc_t<int8_t>(A * M::kExpertInter);
  shq_ = dalloc_t<int8_t>(size_t(kMoeVecMax) * M::kSharedInter);
  shds_ = dalloc_t<float2>(size_t(kMoeVecMax) * M::kSharedInter / 32);
  ehds_ = dalloc_t<float2>(A * M::kExpertInter / 32);
  etiles_ = dalloc_t<int4>(gg_moe_tiles(int(A), M::kExperts));

  prow_ = dalloc_t<int32_t>(size_t(C) * M::kPleHeads);
  pemb_ = dalloc_t<float>(size_t(C) * kD);
  pkey_ = dalloc_t<float>(size_t(C) * kHD);
  pval_ = dalloc_t<float>(size_t(C) * kD);
  pscore_ = dalloc_t<float>(size_t(C) * M::kHc);

  logits_ = dalloc_t<float>(size_t(kLogitRows) * M::kVocab);
  top_i_ = dalloc_t<int32_t>(size_t(kLogitRows) * 64);
  top_l_ = dalloc_t<float>(size_t(kLogitRows) * 64);
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  log("qwen4: ready, max_tokens %d, prefill chunk %d, %.2f GiB of VRAM free", max_tokens_, chunk_, fr / 1073741824.0);
}

void Qwen4Model::reset() {
  pos_ = 0;
  for (int i = 0; i < M::kLayers; i++) {
    State& S = st_[i];
    if (S.conv) Q27_CUDA(cudaMemsetAsync(S.conv, 0, size_t(M::kConvDim) * (M::kConvK - 1) * 4, s_));
    if (S.ssm) Q27_CUDA(cudaMemsetAsync(S.ssm, 0, size_t(M::kVHeads) * M::kKDim * M::kVDim * 4, s_));
  }
  Q27_CUDA(cudaMemsetAsync(ple_hist_, 0, size_t(kHD) * M::kPleHist * 4, s_));
  const int32_t eos[2] = {M::kPleEos, M::kPleEos};
  Q27_CUDA(cudaMemcpyAsync(ple_prev_, eos, 8, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemsetAsync(pos_d_, 0, sizeof(int), s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

// ---------------------------------------------------------------- forward

// The side stream s2_ starts after the work queued on s_ so far (fork) / s_ waits for s2_'s work (join).
void Qwen4Model::fork() {
  Q27_CUDA(cudaEventRecord(ev_fork_, s_));
  Q27_CUDA(cudaStreamWaitEvent(s2_, ev_fork_, 0));
}

void Qwen4Model::join() {
  Q27_CUDA(cudaEventRecord(ev_join_, s2_));
  Q27_CUDA(cudaStreamWaitEvent(s_, ev_join_, 0));
}

void Qwen4Model::quant(const float* x, int64_t ld, int T, int K) { quant_q8_1(x, ld, T, K, xq_, xds_, s_); }

void Qwen4Model::mm(const LinearGg& l, const int8_t* a, const float2* ds, int T, float* d) {
  if (T == 0) return;
  if (T <= 64)
    skinny_gg(l.type, T, l.out, l.in, a, ds, l.w, nullptr, 0.f, d, skinny_ws_, skinny_ws_bytes_, s_);
  else
    gemm_gg_split(l.type, T, l.out, l.in, a, ds, l.w, nullptr, 0.f, d, static_cast<float*>(skinny_ws_),
                  skinny_ws_bytes_, s_);
}

// The gated residual's read: x_ = mean_s(xn * sigmoid(up(silu(down(xn) / 4)))), lo_ the down | inject logits.
void Qwen4Model::hc_pre(const Layer& L, bool attn, int T, bool normed) {
  const float* norm = attn ? L.hc_attn_norm : L.hc_ffn_norm;
  const LinearGg& down = attn ? L.hc_attn_down : L.hc_ffn_down;
  const LinearGg& up = attn ? L.hc_attn_up : L.hc_ffn_up;
  if (!normed) qw4::rms_quant(h_, kD, T * M::kHc, norm, M::kHc, M::kEps, rinv_, xq_, xds_, s_);
  mm(down, T, lo_);
  qw4::act_quant(lo_, M::kHcDownPad, T, xq_, xds_, s_);
  mm(up, T, gate8_);
  qw4::mix_quant(h_, rinv_, norm, gate8_, T, x_, xq_, xds_, s_);  // (xq_: x_, the sub-layer's input)
}

// The PLE rows (from the n-gram table in host memory, over PCIe) on the side stream from the start of the forward.
void Qwen4Model::ple_fetch(int T) {
  fork();
  qw4::ple_rows(ids_d_, T, ple_prev_, ple_ids_, prow_, s2_);
  qw4::iq4nl_rows(table_, table_row_bytes_, prow_, T * M::kPleHeads, M::kPleHeadDim, pemb_, s2_);
}

void Qwen4Model::ple(const Layer& L, int T) {
  join();  // (ple_fetch)
  qw4::linear_bf16w(pemb_, kD, L.ple_key, T, kHD, kD, pkey_, lin_ws_[0], lin_ws_bytes_, s_);
  qw4::linear_bf16w(pemb_, kD, L.ple_value, T, kD, kD, pval_, lin_ws_[0], lin_ws_bytes_, s_);
  float* keyn = xn_;
  float* query = conv_;
  qw4::rms_rows(pkey_, kD, T * M::kHc, kD, L.ple_nk, M::kHc, M::kEps, keyn, s_);
  qw4::rms_rows(h_, kD, T * M::kHc, kD, L.ple_nq, M::kHc, M::kEps, query, s_);
  qw4::ple_score(keyn, query, T, pscore_, s_);
  float* gated = gate8_;
  qw4::ple_gate(pval_, pscore_, T, gated, s_);
  float* normed = pkey_;
  qw4::rms_rows(gated, kD, T * M::kHc, kD, L.ple_nc, M::kHc, M::kEps, normed, s_);
  qw4::ple_out(h_, gated, normed, ple_hist_, L.ple_conv, T, s_);
}

void Qwen4Model::gdn(int i, int T) {
  const Layer& L = layers_[i];
  State& S = st_[i];
  mm(L.qkvzba, T, qkvz_);
  if (T <= 4) {
    qw4::gdn_prep(qkvz_, kGdnIn, S.conv, L.conv_w, qkvz_ + kQkvz, kGdnIn, L.ssm_a, L.dt, T, gq_, gk_, gv_, gg_, gbeta_,
                  s_);
    gdn_recurrent<M>(gq_, gk_, gv_, gg_, gbeta_, T, S.ssm, go_, s_);
  } else {
    qw4::gdn_conv(qkvz_, kGdnIn, S.conv, L.conv_w, T, conv_, s_);
    qw4::gdn_split(conv_, qkvz_ + kQkvz, kGdnIn, L.ssm_a, L.dt, T, gq_, gk_, gv_, gg_, gbeta_, s_);
    gdn_chunked<M>(gq_, gk_, gv_, gg_, gbeta_, T, pos_, S.ssm, go_, chunk_ws_, s_);
  }
  qw4::gdn_out_norm(go_, qkvz_ + M::kConvDim, kGdnIn, L.ssm_norm, T, M::kEps, xq_, xds_, s_);
  mm(L.ssm_out, T, y_);
}

void Qwen4Model::qsa(int i, int T) {
  const Layer& L = layers_[i];
  State& S = st_[i];
  constexpr int HD = M::kHeadDim, IQ = M::kIdxHeads * M::kIdxDim;
  // The indexer and the selection on the side stream, beside the q / k / v GEMM.
  fork();
  qw4::linear_bf16w(x_, kD, L.idx_k, T, M::kIdxDim, kD, idxk_, lin_ws_[1], lin_ws_bytes_, s2_);
  qw4::linear_bf16w(x_, kD, L.idx_q, T, IQ, kD, idxq_, lin_ws_[1], lin_ws_bytes_, s2_);
  qw4::idx_store(idxk_, T, pos_d_, S.idx_raw, L.idx_k_norm, M::kEps, S.idx_pooled, s2_);
  qw4::norm_rope(idxq_, IQ, M::kIdxDim, M::kIdxHeads, M::kIdxDim, L.idx_q_norm, T, pos_d_, M::kEps, idxqn_, s2_);
  qw4::qsa_select(idxqn_, S.idx_pooled, T, pos_d_, max_tokens_, sel_, nsel_, sel_ws_, s2_);
  mm(L.qkv, T, qg_);  // q | gate, k, v
  qw4::norm_rope(qg_, kQkv, 2 * HD, M::kHeads, HD, L.q_norm, T, pos_d_, M::kEps, qn_, s_);
  qw4::norm_rope(qg_ + kQg, kQkv, HD, M::kKvHeads, HD, L.k_norm, T, pos_d_, M::kEps, kn_, s_);
  qw4::kv_store(kn_, qg_ + kQg + kKv, kQkv, T, pos_d_, S.kc, S.vc, s_);
  join();
  qw4::qsa_attention(qn_, qg_, kQkv, S.kc, S.vc, sel_, nsel_, T, pos_d_, xq_, xds_, attn_ws_, s_);
  mm(L.o, T, y_);
}

void Qwen4Model::moe(int i, int T) {
  const Layer& L = layers_[i];
  constexpr int E = M::kExpertsUsed, I = M::kExpertInter;
  const bool vec = T <= kMoeVecMax && L.gate_e.type == L.up_e.type;
  if (vec) {  // the shared expert on the side stream, as one expert of gg_moe_* (id 0 for every token)
    fork();
    const uint8_t* up = L.sh_gu.w + gg_tiled_bytes(L.sh_gu.type, M::kSharedInter, kD);
    gg_moe_gate_up(L.sh_gu.type, T, 1, M::kSharedInter, kD, xq_, xds_, zeros_, L.sh_gu.w, up, shq_, shds_, s2_);
    gg_moe_down(L.sh_down.type, T, kD, M::kSharedInter, shq_, shds_, zeros_, L.sh_down.w, sh_, s2_);
  }
  qw4::linear_f32w(x_, kD, L.router, T, kRouter, kD, rlog_, lin_ws_[0], lin_ws_bytes_, s_);  // router | shared gate
  qw4::moe_route(rlog_, kRouter, T, eids_, ew_, s_);
  if (!vec) {
    mm(L.sh_gu, T, shg_);
    silu_mul_quant_q8_1(shg_, shg_ + M::kSharedInter, 2 * M::kSharedInter, T, M::kSharedInter, ehq_, ehds_, s_);
    mm(L.sh_down, ehq_, ehds_, T, sh_);
  }
  const int A = T * E;
  if (vec) {  // few tokens: the experts read on the device
    gg_moe_gate_up(L.gate_e.type, A, E, I, kD, xq_, xds_, eids_, L.gate_e.w, L.up_e.w, ehq_, ehds_, s_);
    gg_moe_down(L.down_e.type, A, kD, I, ehq_, ehds_, eids_, L.down_e.w, ey_, s_);
    join();
    moe_out(nullptr, T);
    return;
  }
  // Routed experts, many tokens: the assignments grouped by expert on the device, one grouped GEMM per projection.
  const int tiles = gg_moe_tiles(A, M::kExperts);
  qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_tile_rows(), tiles, eslot_, emap_, etiles_, s_);
  qw4::gather_q8_1(xq_, xds_, emap_, A, kD, exq_, exds_, s_);
  gg_moe_grouped(L.gate_e.type, A, M::kExperts, I, kD, exq_, exds_, etiles_, L.gate_e.w, eg_, s_);
  gg_moe_grouped(L.up_e.type, A, M::kExperts, I, kD, exq_, exds_, etiles_, L.up_e.w, eu_, s_);
  silu_mul_quant_q8_1(eg_, eu_, I, A, I, ehq_, ehds_, s_);
  gg_moe_grouped(L.down_e.type, A, M::kExperts, kD, I, ehq_, ehds_, etiles_, L.down_e.w, ey_, s_);
  moe_out(eslot_, T);
}

void Qwen4Model::moe_out(const int32_t* slot, int T) {
  if (next_norm_)
    qw4::combine_moe_rms_quant(h_, ey_, slot, ew_, sh_, rlog_ + M::kExperts, kRouter, lo_, M::kHcDownPad, T,
                               next_norm_, M::kEps, rinv_, xq_, xds_, s_);
  else
    qw4::hc_combine_moe(h_, ey_, slot, ew_, sh_, rlog_ + M::kExperts, kRouter, lo_, M::kHcDownPad, T, s_);
}

void Qwen4Model::forward(const int32_t* ids, int T) {
  Q27_CHECK(T >= 1 && T <= chunk_, "forward: 1..prefill_chunk tokens");
  if (pos_ + T > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  for (int t = 0; t < T; t++) Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "forward: token id out of range");
  Q27_CUDA(cudaMemcpyAsync(ids_d_, ids, size_t(T) * 4, cudaMemcpyHostToDevice, s_));
  run(T);
  pos_ += T;
}

void Qwen4Model::run(int T) {
  qw4::iq4nl_rows(embed_, embed_row_bytes_, ids_d_, T, kD, x_, s_);
  qw4::hc_repeat(x_, T, h_, s_);
  ple_fetch(T);
  // The residual updates are fused with the next read's RMSNorm (combine_*rms_quant) except before the PLE layer.
  bool normed = false;
  for (int i = 0; i < M::kLayers; i++) {
    const Layer& L = layers_[i];
    if (i == M::kPleLayer) ple(L, T);
    hc_pre(L, true, T, normed);
    if (M::is_attn(i))
      qsa(i, T);
    else
      gdn(i, T);
    qw4::combine_rms_quant(h_, y_, lo_, M::kHcDownPad, T, L.hc_ffn_norm, M::kEps, rinv_, xq_, xds_, s_);
    hc_pre(L, false, T, true);
    next_norm_ = i + 1 == M::kPleLayer ? nullptr : i + 1 < M::kLayers ? layers_[i + 1].hc_attn_norm : out_norm_;
    moe(i, T);  // (combined into h_, and rms_quant with next_norm_)
    normed = next_norm_ != nullptr;
    if (i == stop_) {
      if (i < M::kPleLayer) join();
      qw4::add_pos(pos_d_, T, s_);
      return;
    }
  }
  // Output mixer (no inject): x_ = the lm_head's input. (rms_quant with out_norm_: in the last combine)
  mm(out_down_, T, lo_);  // (rows kHcRank apart: out_down_ has 256 outputs)
  qw4::act_quant(lo_, M::kHcRank, T, xq_, xds_, s_);
  mm(out_up_, T, gate8_);
  qw4::mix_quant(h_, rinv_, out_norm_, gate8_, T, x_, xq_, xds_, s_);
  qw4::add_pos(pos_d_, T, s_);
}

// One token through a CUDA graph per k (captured after the first eager step with that k): the token from the pinned
// h_io_, the forward, the lm_head and the top-k; the launches do not depend on the position (pos_d_).
void Qwen4Model::decode_body(int k) {
  Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, 4, cudaMemcpyHostToDevice, s_));
  run(1);  // (leaves x_ in xq_ as q8_1)
  mm(lm_head_, 1, logits_);
  if (k == 1)
    qw4::top1_logsoftmax(logits_, M::kVocab, top_i_, top_l_, attn_ws_, s_);
  else
    logsoftmax_topk(logits_, 1, M::kVocab, k, top_i_, top_l_, s_);
}

bool Qwen4Model::decode_graph(int32_t id, int k, int32_t* ti, float* tl) {
  static const bool off = [] {
    const char* e = getenv("QWEN4_NO_GRAPH");
    return e && *e && *e != '0';
  }();
  if (off) return false;
  auto it = graphs_.find(k);
  if (it == graphs_.end()) {
    graphs_[k] = nullptr;  // eager this time (lazy initialisations outside the capture), captured next time
    return false;
  }
  if (!it->second) {
    cudaGraph_t g = nullptr;
    Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    decode_body(k);
    Q27_CUDA(cudaStreamEndCapture(s_, &g));
    Q27_CUDA(cudaGraphInstantiate(&it->second, g, 0));
    Q27_CUDA(cudaGraphDestroy(g));
  }
  h_io_[0] = id;
  Q27_CUDA(cudaGraphLaunch(it->second, s_));
  int32_t* oi = h_io_ + chunk_;
  float* ol = reinterpret_cast<float*>(oi + 64);
  Q27_CUDA(cudaMemcpyAsync(oi, top_i_, size_t(k) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(ol, top_l_, size_t(k) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(ti, oi, size_t(k) * 4);
  memcpy(tl, ol, size_t(k) * 4);
  return true;
}

void Qwen4Model::forward_topk(const int32_t* ids, int n, int k,
                              const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only) {
  Q27_CHECK(k >= 1 && k <= 64, "forward_topk: k 1..64");
  if (n == 1) {
    Q27_CHECK(ids[0] >= 0 && ids[0] < M::kVocab, "forward: token id out of range");
    if (pos_ + 1 > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    int32_t ti[64];
    float tl[64];
    if (decode_graph(ids[0], k, ti, tl)) {
      sink(pos_++, ti, tl);
      return;
    }
  }
  std::vector<int32_t> ti(size_t(kLogitRows) * k);
  std::vector<float> tl(size_t(kLogitRows) * k);
  for (int c0 = 0; c0 < n; c0 += chunk_) {
    const int T = std::min(chunk_, n - c0), p0 = pos_;
    forward(ids + c0, T);  // (leaves x_ in xq_ as q8_1)
    if (last_only && c0 + T < n) continue;
    for (int r0 = last_only ? T - 1 : 0; r0 < T; r0 += kLogitRows) {
      const int R = std::min(kLogitRows, T - r0);
      mm(lm_head_, xq_ + size_t(r0) * kD, xds_ + size_t(r0) * kD / 32, R, logits_);
      logsoftmax_topk(logits_, R, M::kVocab, k, top_i_, top_l_, s_);
      Q27_CUDA(cudaMemcpyAsync(ti.data(), top_i_, size_t(R) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(tl.data(), top_l_, size_t(R) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaStreamSynchronize(s_));
      for (int r = 0; r < R; r++) sink(p0 + r0 + r, ti.data() + size_t(r) * k, tl.data() + size_t(r) * k);
    }
  }
}

int Qwen4Model::prefill(const int32_t* ids, int n, int budget) {
  int done = 0;
  while (n - done > chunk_ && done < budget) {
    forward(ids + done, chunk_);
    done += chunk_;
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  return done;
}

void Qwen4Model::forward_hidden(const int32_t* ids, int n, int layer, float* out) {
  Q27_CHECK(n >= 1 && n <= chunk_ && layer >= 0 && layer <= M::kLayers, "forward_hidden: n or layer out of range");
  stop_ = layer < M::kLayers ? layer : -1;
  try {
    forward(ids, n);
  } catch (...) {
    stop_ = -1;
    throw;
  }
  stop_ = -1;
  const bool mixed = layer == M::kLayers;
  Q27_CUDA(cudaMemcpyAsync(out, mixed ? x_ : h_, size_t(n) * (mixed ? kD : kHD) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

}  // namespace q27

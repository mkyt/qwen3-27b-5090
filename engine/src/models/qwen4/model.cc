// Qwen4-35B-A3B runner (model.h). The layer code follows reference/qwen4/model.py line by line.
#include "model.h"
#include "spec.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <filesystem>
#include <fstream>
#include <thread>
#include <tuple>

#include "fs.h"
#include "kernels.h"
#include "memory.h"
#include "ops.h"
#include "safetensors.h"

namespace q27 {

template <class Mt>
void gdn_recurrent_to(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                      int64_t in_stride, const float* st_in, float* st_out, int64_t stride, int layers, float* o,
                      cudaStream_t s);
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
constexpr int kRouterPad = 264;                                 // (rows a multiple of 8 for gemm_bf16)
constexpr int kTcRows = 16;  // prefill rows above which the PLE projections and the router run on tensor cores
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

Qwen4Model::Qwen4Model(const std::string& gguf, int max_tokens, int prefill_chunk, const std::string& drafts,
                       KvType kv)
    : max_tokens_(max_tokens), chunk_(prefill_chunk) {
  kv_type_ = kv;
  if (const char* e = getenv("QWEN4_IDX_DTYPE"); e && *e) {
    const std::string v = e;
    Q27_CHECK(v == "fp32" || v == "bf16" || v == "fp8", "QWEN4_IDX_DTYPE: fp32, bf16 or fp8");
    idx_type_ = v == "fp32" ? qw4::IdxType::F32 : v == "bf16" ? qw4::IdxType::BF16 : qw4::IdxType::FP8;
  }
  Q27_CHECK(max_tokens_ >= 16 && chunk_ >= 1 && chunk_ <= 8192, "max_tokens >= 16, prefill_chunk 1..8192");
  max_tokens_ = (max_tokens_ + 63) / 64 * 64;
  {
    size_t fr = 0, tot = 0;
    Q27_CUDA(cudaMemGetInfo(&fr, &tot));
    free_at_start_ = fr;
  }
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&s2_, cudaStreamNonBlocking));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
  Q27_CUDA(cudaStreamCreateWithFlags(&sp_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&ss_, cudaStreamNonBlocking));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_sfree_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_sready_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_pfork_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_pjoin_, cudaEventDisableTiming));
  const std::string mf = model_file(gguf);
  model_file_ = mf;
  load(mf, table_file(mf));
  for (size_t at = 0; at < drafts.size();) {  // a directory with a config.json: DFlash 2; else the MTP GGUF
    size_t end = drafts.find(',', at);
    if (end == std::string::npos) end = drafts.size();
    const std::string d = drafts.substr(at, end - at);
    at = end + 1;
    if (d.empty()) continue;
    dtag(kPoolWeights, "draft model");
    if (std::filesystem::exists(fs_path(d) / "config.json"))
      load_dflash(d);
    else
      load_mtp(d);
  }
  if (mtp_ || dflash_) load_draft_vocab();
  dtag(kPoolWeights, "vision tower");
  load_vision(mf);
  alloc_buffers();
  reset();
  spec_default_drafter();
  Q27_CUDA(cudaDeviceSynchronize());  // (the loaders' cudaMemcpy from pageable memory: their DMA before any use on s_)
}

Qwen4Model::~Qwen4Model() {
  if (s_) cudaStreamSynchronize(s_);
  try {
    route_stats_dump();
  } catch (...) {
  }
  for (void* p : allocs_) cudaFree(p);
  for (auto& g : graphs_)
    if (g.second) cudaGraphExecDestroy(g.second);
  for (auto* m : {&vgraphs_, &cgraphs_, &mgraphs_, &dgraphs_})
    for (auto& g : *m)
      if (g.second) cudaGraphExecDestroy(g.second);
  for (auto& g : lgraphs_)
    if (g.second) cudaGraphExecDestroy(g.second);
  if (table_host_) cudaFreeHost(table_host_);
  if (ex_host_) {
    if (ex_seen_)
      log("qwen4: experts in RAM: %lld swaps, %.2f%% of %lld decode / verify assignments read from RAM",
          (long long)ex_swaps_, 100.0 * double(ex_seen_ram_) / double(ex_seen_), (long long)ex_seen_);
    cudaFreeHost(ex_host_);
  }
  if (ex_tab_h_) cudaFreeHost(ex_tab_h_);
  if (sc_) cudaStreamDestroy(sc_);
  for (cudaEvent_t e : {ev_copied_[0], ev_copied_[1], ev_used_[0], ev_used_[1]})
    if (e) cudaEventDestroy(e);
  if (kvh_moved_) log("qwen4: %lld checkpoints moved to host RAM, %lld brought back", (long long)kvh_moved_, (long long)kvh_back_);
  if (kv_grows_ || ex_lends_)
    log("qwen4: the KV pool grew %lld times and shrank %lld; %lld expert chunks lent, %lld taken back", (long long)kv_grows_,
        (long long)kv_shrinks_, (long long)ex_lends_, (long long)ex_reclaims_);
  if (kvs_staged_ || kvs_direct_)
    log("qwen4: prefill layers with more host KV pages than the staging range: %lld pages staged, %lld read directly",
        (long long)kvs_staged_, (long long)kvs_direct_);
  for (uint8_t* c : ex_hextra_) cudaFreeHost(c);
  for (char* m : kvh_chunks_) cudaFreeHost(m);
  if (ex_cnt_h_) cudaFreeHost(ex_cnt_h_);
  if (ex_scratch_) cudaFree(ex_scratch_);
  ple_io_.reset();  // (after the sync above: no kernel waits for it any more)
  for (char* p : slot_mem_)
    if (p) cudaFreeHost(p);
  if (h_io_) cudaFreeHost(h_io_);
  if (lp_h_) cudaFreeHost(lp_h_);
  if (mask_host_) cudaFreeHost(mask_host_);
  for (void* p : host_allocs_) cudaFreeHost(p);
  if (ev_fork_) cudaEventDestroy(ev_fork_);
  if (ev_join_) cudaEventDestroy(ev_join_);
  if (ev_pfork_) cudaEventDestroy(ev_pfork_);
  if (ev_pjoin_) cudaEventDestroy(ev_pjoin_);
  if (s2_) cudaStreamDestroy(s2_);
  if (sp_) cudaStreamDestroy(sp_);
  if (ss_) cudaStreamDestroy(ss_);
  for (cudaEvent_t e : {ev_sfree_, ev_sready_})
    if (e) cudaEventDestroy(e);
  if (s_) cudaStreamDestroy(s_);
}

void* Qwen4Model::dalloc(size_t bytes) {
  void* p = nullptr;
  Q27_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 256)));
  allocs_.push_back(p);
  dev_bytes_ += std::max<size_t>(bytes, 256);
  dmem_[dpool_][ditem_] += std::max<size_t>(bytes, 256);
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

// The router | the shared expert's gate (F32) as BF16 [kRouterPad][kD] (rows past kRouter zero). (PM-21: the same
// quality-gate KL as F32 against llama.cpp; half the bytes a decode step reads, and tensor cores in prefill.)
const bf16* Qwen4Model::load_router(const SafeTensors& f, const std::vector<std::string>& names) {
  std::vector<float> all;
  for (const auto& n : names) {
    const TensorInfo& info = f.info(n);
    Q27_CHECK(info.ggml == kGgmlF32, n + ": expected F32");
    const size_t at = all.size();
    all.resize(at + size_t(info.nbytes / 4));
    f.read(n, all.data() + at);
  }
  Q27_CHECK(int64_t(all.size()) == int64_t(kRouter) * kD, names[0] + ": unexpected size");
  std::vector<bf16> v(size_t(kRouterPad) * kD, __float2bfloat16_rn(0.f));
  for (size_t i = 0; i < all.size(); i++) v[i] = __float2bfloat16_rn(all[i]);
  bf16* d = dalloc_t<bf16>(v.size());
  Q27_CUDA(cudaMemcpy(d, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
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

void Qwen4Model::load_table(const SafeTensors& f, const std::string& path) {
  const std::string name = "per_layer_token_embd.weight";
  const TensorInfo& info = f.info(name);
  Q27_CHECK(info.ggml == int(GgType::kIQ4NL) && info.shape.size() == 2 && info.shape[0] == M::kPleRows &&
                info.shape[1] == M::kPleHeadDim,
            name + ": expected IQ4_NL [160003584][128] (unsloth's table file)");
  table_row_bytes_ = info.row_bytes;
  const char* io = getenv("QWEN4_PLE_IO");
  const std::string mode = io && *io ? io : "ssd";  // (host RAM goes to QWEN4_EXPERTS_RAM_GIB first)
  Q27_CHECK(mode == "ram" || mode == "ssd", "QWEN4_PLE_IO: ram or ssd");
  if (mode == "ssd") {  // (PleIo opens it once the largest forward is known)
    table_path_ = path, table_offset_ = info.offset;
    return;
  }
  const size_t bytes = size_t(info.nbytes);
  Q27_CUDA(cudaHostAlloc(&table_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
  table_bytes_ = bytes;
  const int nt = 8;
  const size_t part = size_t(256) << 20;
  std::vector<std::thread> th;
  std::exception_ptr err;
  std::mutex mu;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      try {
        for (size_t off = size_t(t) * part; off < bytes; off += size_t(nt) * part) {
          const int64_t len = int64_t(std::min(part, bytes - off));
          f.read_range(name, int64_t(off), len, static_cast<uint8_t*>(table_host_) + off);
          f.drop_cache(name, int64_t(off), len);  // (the pinned copy is the one kept: not twice 11.5 GB of RAM)
        }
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
  plan_experts(f);
  for (int i = 0; i < M::kLayers; i++) load_layer(f, i, layers_[i]);
  if (ex_scratch_) {
    Q27_CUDA(cudaFree(ex_scratch_));
    ex_scratch_ = nullptr, ex_scratch_bytes_ = 0;
  }
  if (ex_host_) {
    if (const char* st = getenv("QWEN4_EXPERTS_STAGE"); st && *st) ex_stage_min_ = atoi(st);
    ex_stage_on_ = ex_stage_min_ != 0;
  }
  if (ex_stage_on_) {
    size_t mx = 0;
    ex_k_.assign(M::kLayers, -1);
    for (int i = 0; i < M::kLayers; i++)
      if (ex_hbase_[i]) ex_k_[i] = int(ex_order_.size()), ex_order_.push_back(i), mx = std::max(mx, ex_hlen_[i]);
    size_t sum = 0;
    for (int i : ex_order_) sum += ex_hlen_[i];
    if (ex_stage_min_ < 0) ex_stage_min_ = std::max(64, int(8.0 * sum / ex_order_.size() / 1048576.0));
    dtag(kPoolAct, "expert staging (QWEN4_EXPERTS_STAGE)");
    if (lend_on_) {
      const size_t half = (mx + 255) / 256 * 256;
      ex_sva_ = std::make_unique<VmmArea>();
      ex_sva_->reserve(2 * half, size_t(2) << 20);
      ex_sva_->resize(2 * half);
      ex_sbuf_[0] = ex_sva_->base(), ex_sbuf_[1] = ex_sva_->base() + half;
    } else {
      for (auto& b : ex_sbuf_) b = static_cast<uint8_t*>(dalloc(mx));
    }
    ex_ptab_.assign(M::kLayers, nullptr);
    for (int i : ex_order_) {
      ex_ptab_[i] = dalloc_t<const uint8_t*>(size_t(3) * M::kExperts);
      ex_ptab_upload(i);
    }
    dtag(kPoolWeights, "main model");
    Q27_CUDA(cudaStreamSynchronize(s_));
    Q27_CUDA(cudaStreamCreateWithFlags(&sc_, cudaStreamNonBlocking));
    for (int j = 0; j < 2; j++) {
      Q27_CUDA(cudaEventCreateWithFlags(&ev_copied_[j], cudaEventDisableTiming));
      Q27_CUDA(cudaEventCreateWithFlags(&ev_used_[j], cudaEventDisableTiming));
      Q27_CUDA(cudaEventRecord(ev_used_[j], s_));
    }
    log("qwen4: forwards of %d+ tokens stage the experts in RAM of %zu layers through 2 x %.0f MiB of VRAM",
        ex_stage_min_, ex_order_.size(), mx / 1048576.0);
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
  f.drop_cache_all();  // (the device copies are the ones kept: no 25 GB of page cache beside the pinned table)
  load_table(ft, table_path);
}

// rows x cols of a GGUF block type from host memory (rb bytes a row) into a new tiled matrix l.
void Qwen4Model::tile_host(const uint8_t* src, int64_t rows, int64_t cols, int64_t rb, GgType type, LinearGg& l) {
  Q27_CHECK(rows % 16 == 0 && cols % 256 == 0, "tile_host: rows a multiple of 16, columns of 256");
  l.type = type, l.out = int(rows), l.in = int(cols);
  uint8_t* dst = static_cast<uint8_t*>(dalloc(size_t(gg_tiled_bytes(type, rows, cols))));
  l.w = dst;
  uint8_t* tmp = dalloc_t<uint8_t>(size_t(rows * rb));
  // (on s_: a cudaMemcpy from pageable memory may return before its DMA lands, and s_ does not wait for the legacy
  // stream; the tiling then read a partly copied source)
  Q27_CUDA(cudaMemcpyAsync(tmp, src, size_t(rows * rb), cudaMemcpyHostToDevice, s_));
  gg_tile(tmp, type, int(rows), int(cols), rb, dst, s_);
  Q27_CUDA(cudaStreamSynchronize(s_));
  Q27_CUDA(cudaFree(tmp));
  allocs_.pop_back();
  dev_bytes_ -= std::max<size_t>(size_t(rows * rb), 256), dmem_[dpool_][ditem_] -= std::max<size_t>(size_t(rows * rb), 256);
}

// The MTP GGUF (unsloth's mtp-*.gguf: the nextn block blk.<kLayers>; its token_embd / output are not used, the main
// model's are).
void Qwen4Model::load_mtp(const std::string& path) {
  namespace fs = std::filesystem;
  std::string file = path;
  if (fs::is_directory(fs_path(path))) {
    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(fs_path(path))) {
      const std::string n = e.path().filename().string();
      if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf" && n.find("mtp") != std::string::npos)
        found.push_back(e.path().string());
    }
    Q27_CHECK(found.size() == 1, path + ": expected one GGUF file named *mtp*.gguf");
    file = found[0];
  }
  SafeTensors f(file);
  const std::string b = "blk." + std::to_string(M::kLayers) + ".";
  Q27_CHECK(f.has(b + "nextn.eh_proj.weight"), file + ": no MTP block " + b + "nextn.*");
  load_layer(f, M::kLayers, mtp_l_);
  mtp_enorm_ = load_f32(f, b + "nextn.enorm.weight", kD);
  mtp_hnorm_ = load_f32(f, b + "nextn.hnorm.weight", kHD);
  mtp_head_norm_ = load_f32(f, b + "nextn.hc_head_norm.weight", kHD);
  load_linear(f, b + "nextn.hc_head_down.weight", mtp_head_down_);
  load_linear(f, b + "nextn.hc_head_up.weight", mtp_head_up_);
  Q27_CHECK(mtp_head_down_.out == M::kHcRank && mtp_head_up_.out == kHD, "MTP head: unexpected shapes");
  {  // eh_proj [2048][4096] -> its column halves (the GGUF blocks of 32 do not straddle them)
    const std::string n = b + "nextn.eh_proj.weight";
    const TensorInfo& info = f.info(n);
    Q27_CHECK(info.ggml >= 0 && gg_supported(info.ggml) && info.shape.size() == 2 && info.shape[0] == kD &&
                  info.shape[1] == 2 * kD,
              n + ": expected a GGUF block type [2048][4096]");
    const int64_t rb = info.row_bytes, hb = rb / 2;
    Q27_CHECK(hb * 2 == rb, n + ": rows not splittable");
    std::vector<uint8_t> all(size_t(info.nbytes)), e(size_t(kD * hb)), h(size_t(kD * hb));
    f.read(n, all.data());
    for (int r = 0; r < kD; r++) {
      memcpy(e.data() + r * hb, all.data() + r * rb, size_t(hb));
      memcpy(h.data() + r * hb, all.data() + r * rb + hb, size_t(hb));
    }
    tile_host(e.data(), kD, kD, hb, GgType(info.ggml), mtp_we_);
    tile_host(h.data(), kD, kD, hb, GgType(info.ggml), mtp_wh_);
  }
  f.drop_cache_all();
  mtp_ = true;
  log("qwen4: MTP block loaded from %s", file.c_str());
}

void Qwen4Model::load_draft_vocab() {
  // The draft vocabulary (QWEN4_MTP_VOCAB: a file of token ids, one per line, '#' comments; unset / "none": the
  // full lm_head): its rows of the main lm_head, so that a draft step reads a fraction of the 248K rows.
  const std::string vf = env_path("QWEN4_MTP_VOCAB");
  if (!vf.empty() && vf != "none") {
    std::ifstream in(fs_path(vf));
    Q27_CHECK(in.good(), vf + ": cannot read the draft vocabulary");
    std::vector<int32_t> ids;
    for (std::string line; std::getline(in, line);) {
      const size_t at = line.find_first_not_of(" \t\r");
      if (at == std::string::npos || line[at] == '#') continue;
      const long v = std::stol(line.substr(at));
      Q27_CHECK(v >= 0 && v < M::kVocab, vf + ": token id out of range");
      ids.push_back(int32_t(v));
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    Q27_CHECK(!ids.empty(), vf + ": no token ids");
    while (ids.size() % 16) ids.push_back(ids.back());  // (a repeated row maps to the same id)
    SafeTensors fm(model_file_);
    const TensorInfo& info = fm.info("output.weight");
    const int64_t rb = info.row_bytes, n = int64_t(ids.size());
    std::vector<uint8_t> rows(size_t(n * rb));
    for (int64_t i = 0; i < n; i++) fm.read_range("output.weight", ids[i] * rb, rb, rows.data() + i * rb);
    tile_host(rows.data(), n, kD, rb, GgType(info.ggml), vocab_lm_);
    fm.drop_cache_all();
    vocab_ids_d_ = dalloc_t<int32_t>(ids.size());
    Q27_CUDA(cudaMemcpy(vocab_ids_d_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    log("qwen4: draft vocabulary of %d tokens (%s)", int(n), vf.c_str());
  }
}

// Layer i's tensors blk.<i>.* (i = kLayers: the MTP block, a sparse attention layer with the MoE).
namespace {
constexpr float kExpertFreq[Qwen4_35B_A3B::kLayers][Qwen4_35B_A3B::kExperts] = {
#include "expert_freq.inc"
};
const char* const kExpertMats[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
}  // namespace

void Qwen4Model::plan_experts(const SafeTensors& f) {
  const char* env = getenv("QWEN4_EXPERTS_RAM_GIB");
  const double gib = env && *env ? atof(env) : 0.0;
  const char* le = getenv("QWEN4_EXPERTS_LEND");
  const double lend = le && *le ? atof(le) : 0.0;
  if (lend > 0) {
    lend_on_ = VmmArea::supported();
    if (!lend_on_) log("qwen4: QWEN4_EXPERTS_LEND needs CUDA virtual memory management, missing here: no lending");
  }
  if (gib <= 0 && !lend_on_) return;
  constexpr int L = M::kLayers, E = M::kExperts;
  std::vector<int64_t> eb(L, 0);  // one expert's bytes (gate + up + down) per layer
  for (int i = 0; i < L; i++)
    for (int m = 0; m < 3; m++) {
      const char* n = kExpertMats[m];
      const TensorInfo& info = f.info("blk." + std::to_string(i) + "." + n);
      Q27_CHECK(info.ggml >= 0 && gg_supported(info.ggml) && info.shape.size() == 3 && info.shape[0] == E,
                std::string(n) + ": expected [256][rows][cols] of a supported GGUF block type");
      ex_eb_[i][m] = gg_tiled_bytes(GgType(info.ggml), info.shape[1], info.shape[2]);
      eb[i] += ex_eb_[i][m];
    }
  std::vector<std::tuple<float, int, int>> order;  // (frequency, layer, expert): the least used first
  for (int i = 0; i < L; i++)
    for (int e = 0; e < E; e++) order.emplace_back(kExpertFreq[i][e], i, e);
  std::sort(order.begin(), order.end());
  const size_t want = size_t(gib * 1073741824.0);
  size_t bytes = 0;
  int n = 0;
  double share = 0;
  ex_ram_.assign(size_t(L) * E, 0);
  for (const auto& [fr, i, e] : order) {
    if (bytes >= want) break;
    ex_ram_[size_t(i) * E + e] = 1, bytes += size_t(eb[i]), n++, share += fr;
  }
  if (bytes) {
    host_ram_check(bytes, "QWEN4_EXPERTS_RAM_GIB");
    Q27_CUDA(cudaHostAlloc(&ex_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    ex_host_bytes_ = bytes;
  }
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_tab_h_), size_t(L) * 3 * E * sizeof(void*), cudaHostAllocDefault));
  memset(ex_tab_h_, 0, size_t(L) * 3 * E * sizeof(void*));
  const char* ad = getenv("QWEN4_EXPERTS_ADAPT");
  ex_home_ = lend_on_ && bytes == 0;  // (lending only: the file's layout, tables only where something is lent)
  ex_adapt_ = !(ad && *ad == '0');
  if (ad && strchr(ad, ':')) {  // every:swaps for both, or the speculative single sequence's then the rest's
    int v[4];
    const int n = sscanf(ad, "%d:%d:%d:%d", &v[0], &v[1], &v[2], &v[3]);
    Q27_CHECK(n == 2 || n == 4, "QWEN4_EXPERTS_ADAPT: 0, 1, every:swaps or every:swaps:every:swaps");
    for (int m = 0; m < 2; m++)
      ex_every_[m] = std::max(1, v[n == 4 ? 2 * m : 0]), ex_max_swaps_[m] = std::max(0, v[n == 4 ? 2 * m + 1 : 1]);
  }
  if (ex_adapt_)
    log("qwen4: experts swapped every %d steps, at most %d at a time (speculative, one sequence); %d, %d (others)",
        ex_every_[0], ex_max_swaps_[0], ex_every_[1], ex_max_swaps_[1]);
  if (ex_adapt_ || ex_home_) {  // (ex_stage_: the swaps' and ex_home_tables' bounce buffer)
    if (ex_adapt_) {
      ex_cnt_ = dalloc_t<uint32_t>(size_t(L) * E);
      Q27_CUDA(cudaMemset(ex_cnt_, 0, size_t(L) * E * 4));
      Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_cnt_h_), size_t(L) * E * 4, cudaHostAllocDefault));
      ex_score_.assign(size_t(L) * E, 0.f);
    }
    int64_t mx = 0;
    for (int i = 0; i < L; i++)
      for (const char* nm : kExpertMats) {
        const TensorInfo& info = f.info("blk." + std::to_string(i) + "." + nm);
        mx = std::max(mx, gg_tiled_bytes(GgType(info.ggml), info.shape[1], info.shape[2]));
      }
    ex_stage_ = static_cast<uint8_t*>(dalloc(size_t(mx)));
  }
  ex_nram_ = n;
  if (n)
    log("qwen4: %d of %d experts (%.2f GiB) in pinned host memory (QWEN4_EXPERTS_RAM_GIB), %.2f%% of the "
        "calibration's assignments",
        n, L * E, bytes / 1073741824.0, 100.0 * share / L);
  if (ex_home_) {
    lend_max_ = size_t(lend * 1073741824.0);
    ex_perm_.assign(size_t(L) * E, 0), ex_orig_.assign(size_t(L) * E, 0);
    for (int i = 0; i < L; i++) {
      std::vector<int> by(E);
      for (int e = 0; e < E; e++) by[size_t(e)] = e;
      std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return kExpertFreq[i][a] > kExpertFreq[i][b]; });
      for (int n = 0; n < E; n++) ex_orig_[size_t(i) * E + n] = by[size_t(n)], ex_perm_[size_t(i) * E + by[size_t(n)]] = n;
      ex_perm_d_.push_back(dalloc_t<int32_t>(E));
      Q27_CUDA(cudaMemcpy(ex_perm_d_.back(), &ex_perm_[size_t(i) * E], E * 4, cudaMemcpyHostToDevice));
    }
    ex_mbase_.assign(size_t(L) * 3, 0);
    size_t off = 0;
    for (int i = 0; i < L; i++)
      for (int m = 0; m < 3; m++) ex_mbase_[size_t(i) * 3 + m] = off, off += (size_t(ex_eb_[i][m]) * E + 255) / 256 * 256;
    ex_va_ = std::make_unique<VmmArea>();
    ex_va_->reserve(off, kExPage);
    ex_va_->resize(off);
    ex_page_mats_.assign(ex_va_->chunks(), {});
    for (int i = 0; i < L; i++)
      for (int e = 0; e < E; e++)
        for (int m = 0; m < 3; m++) {
          const size_t b = ex_mbase_[size_t(i) * 3 + m] + size_t(e) * size_t(ex_eb_[i][m]);
          for (size_t p = b / kExPage; p <= (b + size_t(ex_eb_[i][m]) - 1) / kExPage; p++)
            ex_page_mats_[p].push_back((i * E + e) * 3 + m);
        }
    ex_occ_.resize(size_t(L) * E * 3);
    for (size_t k = 0; k < ex_occ_.size(); k++) ex_occ_[k] = int(k);
    ex_where_ = ex_occ_;
    ex_lnram_.assign(L, 0);
    ex_ltab_.assign(L, 0);
    ex_hfree_.assign(size_t(L) * 3, {});
    log("qwen4: the KV pool may take up to %.2f GiB from the experts (QWEN4_EXPERTS_LEND), in pages of %zu MiB "
        "(the experts in their own layout: no table while nothing is lent)",
        lend, kExPage >> 20);
  } else if (lend_on_) {  // the VRAM experts packed into chunks, the least used first (order: by the calibration)
    lend_max_ = size_t(lend * 1073741824.0);
    std::vector<int> vram;
    for (const auto& [fr, i, e] : order)
      if (!ex_ram_[size_t(i) * E + e]) vram.push_back(i * E + e);
    std::vector<char> placed(vram.size(), 0);
    ex_vslot_.assign(size_t(L) * E, 0);
    ex_chunk_items_.assign(1, {});
    size_t off = 0, waste = 0;
    for (size_t next = 0; next < vram.size();) {
      bool put = false;  // (first fit among the next unplaced ones: the layers' expert sizes differ)
      for (size_t j = next, seen = 0; j < vram.size() && seen < 256; j++) {
        if (placed[j]) continue;
        seen++;
        const size_t b = size_t(eb[vram[j] / E]);
        if (off + b > kExChunk) continue;
        ex_vslot_[vram[j]] = (ex_chunk_items_.size() - 1) * kExChunk + off;
        ex_chunk_items_.back().push_back(vram[j]);
        off += b, placed[j] = 1, put = true;
        break;
      }
      if (!put) waste += kExChunk - off, off = 0, ex_chunk_items_.emplace_back();
      while (next < vram.size() && placed[next]) next++;
    }
    ex_va_ = std::make_unique<VmmArea>();
    ex_va_->reserve(ex_chunk_items_.size() * kExChunk, kExChunk);
    for (size_t k = 0; k < ex_chunk_items_.size(); k++) ex_va_->map(k);
    ex_hfree_.assign(size_t(L) * 3, {});
    log("qwen4: the KV pool may take up to %.2f GiB from the experts (QWEN4_EXPERTS_LEND); %zu experts in VRAM in "
        "%zu chunks of %zu MiB (%.0f MiB unused at the chunks' ends)",
        lend, vram.size(), ex_chunk_items_.size(), kExChunk >> 20, waste / 1048576.0);
  }
}

bool Qwen4Model::load_experts(const SafeTensors& f, int i, Layer& L) {
  constexpr int E = M::kExperts;
  if (ex_ram_.empty() || i >= M::kLayers) return false;
  const uint8_t* ram = &ex_ram_[size_t(i) * E];
  const int nram = int(std::count(ram, ram + E, uint8_t(1)));
  if (nram == 0 && !lend_on_) return false;
  LinearGg* const ls[3] = {&L.gate_e, &L.up_e, &L.down_e};
  std::vector<const uint8_t*> tab(3 * E);
  if (ex_hbase_.empty()) ex_hbase_.assign(M::kLayers, nullptr), ex_hlen_.assign(M::kLayers, 0);
  if (nram) ex_hbase_[i] = ex_host_ + ex_host_used_;  // (the layer's experts in RAM follow one another from here)
  int64_t moff = 0;  // (lending: matrix m's offset in an expert's slot)
  for (int m = 0; m < 3; m++) {
    const std::string name = "blk." + std::to_string(i) + "." + kExpertMats[m];
    const TensorInfo& info = f.info(name);
    const int64_t rows = info.shape[0] * info.shape[1], cols = info.shape[2];
    LinearGg& l = *ls[m];
    l.type = GgType(info.ggml), l.out = int(rows), l.in = int(cols);
    Q27_CHECK(rows % (16 * E) == 0 && cols % 256 == 0, name + ": rows per expert a multiple of 16, columns of 256");
    const int64_t eb = gg_tiled_bytes(l.type, rows / E, cols);
    Q27_CHECK(eb * E == gg_tiled_bytes(l.type, rows, cols), name + ": experts not contiguous when tiled");
    ex_eb_[i][m] = eb;
    if (ex_scratch_bytes_ < size_t(eb * E)) {
      if (ex_scratch_) Q27_CUDA(cudaFree(ex_scratch_));
      ex_scratch_bytes_ = size_t(eb * E);
      Q27_CUDA(cudaMalloc(&ex_scratch_, ex_scratch_bytes_));
    }
    tile_rows(f, name, rows, cols, info.row_bytes, l.type, rows, ex_scratch_);  // (synchronized)
    if (ex_home_) {  // (the whole tensor at its place; the table points into it for when the layer reads it)
      uint8_t* home = ex_va_->base() + ex_mbase_[size_t(i) * 3 + m];
      for (int e = 0; e < E; e++)  // (expert e at its new number's place)
        Q27_CUDA(cudaMemcpyAsync(home + int64_t(ex_perm_[size_t(i) * E + e]) * eb, ex_scratch_ + int64_t(e) * eb,
                                 size_t(eb), cudaMemcpyDeviceToDevice, s_));
      Q27_CUDA(cudaStreamSynchronize(s_));
      l.w = home;
      for (int e = 0; e < E; e++) tab[size_t(m) * E + e] = home + int64_t(e) * eb;
      continue;
    }
    dtag(kPoolWeights, "routed experts");
    uint8_t* dev = lend_on_ ? nullptr : static_cast<uint8_t*>(dalloc(size_t(E - nram) * size_t(eb)));
    dtag(kPoolWeights, "main model");
    l.w = lend_on_ ? ex_va_->base() : dev;
    int j = 0;
    for (int e = 0; e < E; e++) {
      const uint8_t* src = ex_scratch_ + int64_t(e) * eb;
      if (ram[e]) {
        Q27_CHECK(ex_host_used_ + size_t(eb) <= ex_host_bytes_, "qwen4: the experts' host memory");
        uint8_t* dst = ex_host_ + ex_host_used_;
        ex_host_used_ += size_t(eb);
        Q27_CUDA(cudaMemcpy(dst, src, size_t(eb), cudaMemcpyDeviceToHost));
        void* dp = nullptr;
        Q27_CUDA(cudaHostGetDevicePointer(&dp, dst, 0));
        tab[size_t(m) * E + e] = static_cast<const uint8_t*>(dp);
      } else {
        uint8_t* dst = lend_on_ ? ex_va_->base() + ex_vslot_[size_t(i) * E + e] + moff : dev + int64_t(j++) * eb;
        Q27_CUDA(cudaMemcpy(dst, src, size_t(eb), cudaMemcpyDeviceToDevice));
        tab[size_t(m) * E + e] = dst;
      }
    }
    moff += eb;
  }
  auto* t = dalloc_t<const uint8_t*>(tab.size());
  Q27_CUDA(cudaMemcpy(t, tab.data(), tab.size() * sizeof(tab[0]), cudaMemcpyHostToDevice));
  memcpy(ex_tab_h_ + size_t(i) * 3 * E, tab.data(), tab.size() * sizeof(tab[0]));
  if (nram) ex_hlen_[i] = size_t(ex_host_ + ex_host_used_ - ex_hbase_[i]);
  L.etab = t;
  return true;
}

void Qwen4Model::ex_ptab_upload(int i) {
  constexpr int E = M::kExperts;
  static thread_local std::vector<const uint8_t*> pt;  // (pageable: the copy is synchronous with the host)
  pt.assign(ex_tab_h_ + size_t(i) * 3 * E, ex_tab_h_ + size_t(i + 1) * 3 * E);
  uint8_t* buf = ex_sbuf_[ex_k_[i] % 2];
  for (auto& p : pt)
    if (p >= ex_hbase_[i] && p < ex_hbase_[i] + ex_hlen_[i]) p = buf + (p - ex_hbase_[i]);
  Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(ex_ptab_[i]), pt.data(), pt.size() * sizeof(void*),
                           cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

void Qwen4Model::ex_stage_issue(int k) {
  const int i = ex_order_[k], b = k % 2;
  Q27_CUDA(cudaStreamWaitEvent(sc_, ev_used_[b], 0));  // (the layer that used the buffer before is done with it)
  Q27_CUDA(cudaMemcpyAsync(ex_sbuf_[b], ex_hbase_[i], ex_hlen_[i], cudaMemcpyHostToDevice, sc_));
  Q27_CUDA(cudaEventRecord(ev_copied_[b], sc_));
  ex_staged_ = k;
}

void Qwen4Model::ex_adapt(int mode) {
  constexpr int L = M::kLayers, E = M::kExperts;
  if (!ex_adapt_ || !ex_nram_ || ++ex_tick_ % ex_every_[mode]) return;
  Q27_CUDA(cudaMemcpyAsync(ex_cnt_h_, ex_cnt_, size_t(L) * E * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemsetAsync(ex_cnt_, 0, size_t(L) * E * 4, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));  // (and every earlier copy of a round: the mirror may change)
  if (ex_home_) return ex_home_adapt(mode);
  struct Swap {
    float gain;
    int layer, hot, cold;
  };
  std::vector<Swap> cand;
  for (int i = 0; i < L; i++) {
    if (!layers_[i].etab) continue;
    float* sc = &ex_score_[size_t(i) * E];
    const uint8_t* ram = &ex_ram_[size_t(i) * E];
    const uint32_t* c = ex_cnt_h_ + size_t(i) * E;
    int hot = -1, cold = -1;
    for (int e = 0; e < E; e++) {
      ex_seen_ += c[e];
      if (ram[e]) ex_seen_ram_ += c[e];
      sc[e] = sc[e] * kAdaptDecay + float(c[e]);
      if (ram[e] && (hot < 0 || sc[e] > sc[hot])) hot = e;
      if (!ram[e] && (cold < 0 || sc[e] < sc[cold])) cold = e;
    }
    // (a margin, so two experts of about the same use do not swap back and forth)
    if (hot >= 0 && cold >= 0 && sc[hot] >= 2.f && sc[hot] > 1.5f * sc[cold] + 1.f)
      cand.push_back({sc[hot] - sc[cold], i, hot, cold});
  }
  std::sort(cand.begin(), cand.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
  if (int(cand.size()) > ex_max_swaps_[mode]) cand.resize(size_t(ex_max_swaps_[mode]));
  for (const Swap& w : cand) {
    const uint8_t** tab = ex_tab_h_ + size_t(w.layer) * 3 * E;
    for (int m = 0; m < 3; m++) {
      const size_t eb = size_t(ex_eb_[w.layer][m]);
      uint8_t* v = const_cast<uint8_t*>(tab[m * E + w.cold]);  // VRAM
      uint8_t* r = const_cast<uint8_t*>(tab[m * E + w.hot]);   // mapped host memory
      Q27_CUDA(cudaMemcpyAsync(ex_stage_, v, eb, cudaMemcpyDeviceToDevice, s_));
      Q27_CUDA(cudaMemcpyAsync(v, r, eb, cudaMemcpyDefault, s_));
      Q27_CUDA(cudaMemcpyAsync(r, ex_stage_, eb, cudaMemcpyDefault, s_));
      tab[m * E + w.hot] = v, tab[m * E + w.cold] = r;
    }
    ex_ram_[size_t(w.layer) * E + w.hot] = 0, ex_ram_[size_t(w.layer) * E + w.cold] = 1;
    if (lend_on_) {  // (the hot expert now has the cold one's slot)
      auto& items = ex_chunk_items_[size_t(tab[w.hot] - ex_va_->base()) / kExChunk];
      *std::find(items.begin(), items.end(), w.layer * E + w.cold) = w.layer * E + w.hot;
    }
    Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[w.layer].etab), tab, size_t(3) * E * sizeof(void*),
                             cudaMemcpyHostToDevice, s_));
    if (ex_stage_on_ && ex_k_[w.layer] >= 0) ex_ptab_upload(w.layer);
    ex_swaps_++;
  }
}

// ---------------------------------------------------------------- lending VRAM between experts and KV

void Qwen4Model::graphs_drop() {
  Q27_CUDA(cudaDeviceSynchronize());
  auto drop = [](auto& m) {
    for (auto& g : m)
      if (g.second) cudaGraphExecDestroy(g.second);
    m.clear();
  };
  drop(graphs_), drop(vgraphs_), drop(cgraphs_), drop(mgraphs_), drop(dgraphs_), drop(lgraphs_);
}

float Qwen4Model::ex_key(int id) const {
  const float f = kExpertFreq[id / M::kExperts][ex_orig_.empty() ? id % M::kExperts : ex_orig_[size_t(id)]];
  return (ex_score_.empty() ? 0.f : ex_score_[size_t(id)]) + 1000.f * f;
}

void Qwen4Model::ex_tab_upload(int i) {
  constexpr int E = M::kExperts;
  Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[i].etab), ex_tab_h_ + size_t(i) * 3 * E,
                           size_t(3) * E * sizeof(void*), cudaMemcpyHostToDevice, s_));
  if (ex_stage_on_ && ex_k_[i] >= 0) ex_ptab_upload(i);  // (synchronizes)
  Q27_CUDA(cudaStreamSynchronize(s_));
}

uint8_t* Qwen4Model::ex_host_place(int i, int m) {
  auto& fl = ex_hfree_[size_t(i) * 3 + m];
  if (!fl.empty()) {
    uint8_t* p = fl.back();
    fl.pop_back();
    return p;
  }
  const size_t b = size_t(ex_eb_[i][m]);
  if (ex_hextra_.empty() || ex_hextra_used_ + b > kExChunk) {
    uint8_t* c = nullptr;
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&c), kExChunk, cudaHostAllocMapped | cudaHostAllocPortable));
    ex_hextra_.push_back(c);
    ex_hextra_used_ = 0;
  }
  uint8_t* p = ex_hextra_.back() + ex_hextra_used_;
  ex_hextra_used_ += b;
  return p;
}

bool Qwen4Model::ex_stage_lend() {
  if (!ex_sva_ || ex_stage_lent_) return false;
  Q27_CUDA(cudaDeviceSynchronize());  // (no copy into the buffers in flight)
  const size_t b = ex_sva_->mapped_bytes();
  ex_sva_->resize(0);
  ex_stage_lent_ = true, ex_staged_ = -1;
  log("qwen4: the prefill staging buffers (%.0f MiB) lent to the KV pool", b / 1048576.0);
  return true;
}

void Qwen4Model::ex_stage_reclaim() {
  if (!ex_stage_lent_) return;
  const size_t want = ex_sva_->chunks() * ex_sva_->chunk();
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  if (fr < want + vram_keep_) return;
  ex_sva_->resize(want);
  ex_stage_lent_ = false;
  log("qwen4: the prefill staging buffers (%.0f MiB) back from the KV pool", want / 1048576.0);
}

uint8_t* Qwen4Model::ex_home(int slot) const {
  const int i = slot / 3 / M::kExperts, e = slot / 3 % M::kExperts, m = slot % 3;
  return ex_va_->base() + ex_mbase_[size_t(i) * 3 + m] + size_t(e) * size_t(ex_eb_[i][m]);
}

bool Qwen4Model::ex_home_tables() {
  constexpr int E = M::kExperts;
  bool changed = false;
  for (int i = 0; i < M::kLayers; i++) {
    const bool want = ex_lnram_[size_t(i)] > 0;
    if (!want && ex_ltab_[size_t(i)]) {  // every matrix of the layer in a slot: each back into its own (cycles)
      bool moved = false;
      for (int m = 0; m < 3; m++) {
        const size_t eb = size_t(ex_eb_[i][m]);
        for (int e = 0; e < E; e++) {
          const int s = (i * E + e) * 3 + m;
          while (ex_occ_[size_t(s)] != s) {  // (the occupant x of s goes home to slot x, x's occupant comes to s)
            const int x = ex_occ_[size_t(s)], y = ex_occ_[size_t(x)];
            Q27_CUDA(cudaMemcpyAsync(ex_stage_, ex_home(x), eb, cudaMemcpyDeviceToDevice, s_));
            Q27_CUDA(cudaMemcpyAsync(ex_home(x), ex_home(s), eb, cudaMemcpyDeviceToDevice, s_));
            Q27_CUDA(cudaMemcpyAsync(ex_home(s), ex_stage_, eb, cudaMemcpyDeviceToDevice, s_));
            ex_occ_[size_t(x)] = x, ex_where_[size_t(x)] = x, ex_occ_[size_t(s)] = y, ex_where_[size_t(y)] = s;
            moved = true;
          }
        }
        for (int e = 0; e < E; e++) ex_tab_h_[size_t(i) * 3 * E + size_t(m) * E + e] = ex_home((i * E + e) * 3 + m);
      }
      if (moved) ex_tab_upload(i);  // (synchronizes)
    }
    if (ex_ltab_[size_t(i)] != char(want)) ex_ltab_[size_t(i)] = char(want), changed = true;
  }
  return changed;
}

bool Qwen4Model::ex_home_lend() {
  constexpr int E = M::kExperts;
  const size_t want = kExChunk / kExPage;
  if (ex_lent_ + kExChunk > lend_max_) return false;
  std::vector<std::pair<float, int>> cand;  // mapped pages by the use of their occupants
  for (size_t p = 0; p < ex_page_mats_.size(); p++) {
    if (!ex_va_->mapped(p)) continue;
    float s = 0;
    for (int slot : ex_page_mats_[p])
      if (ex_occ_[size_t(slot)] >= 0) s += ex_key(ex_occ_[size_t(slot)] / 3);
    cand.emplace_back(s, int(p));
  }
  if (cand.size() < want) return false;
  std::partial_sort(cand.begin(), cand.begin() + ptrdiff_t(want), cand.end());
  try {  // (the occupants of the pages, about a chunk and their ends, and the end of the last host chunk)
    host_ram_check(3 * kExChunk, "QWEN4_EXPERTS_LEND");
  } catch (const std::exception& e) {
    log("qwen4: no expert lent to the KV: %s", e.what());
    return false;
  }
  Q27_CUDA(cudaDeviceSynchronize());  // (no work in flight reads the pages)
  const bool first = ex_nram_ == 0;
  std::vector<char> touched(M::kLayers, 0);
  for (size_t k = 0; k < want; k++)
    for (int slot : ex_page_mats_[size_t(cand[k].second)]) {
      const int mat = ex_occ_[size_t(slot)];
      if (mat < 0) continue;
      const int i = mat / 3 / E, e = mat / 3 % E, m = mat % 3;
      uint8_t* h = ex_host_place(i, m);  // (mapped pinned memory: the same address on both sides, UVA)
      Q27_CUDA(cudaMemcpy(h, ex_home(slot), size_t(ex_eb_[i][m]), cudaMemcpyDeviceToHost));
      ex_tab_h_[size_t(i) * 3 * E + size_t(m) * E + e] = h;
      ex_occ_[size_t(slot)] = -1, ex_where_[size_t(mat)] = -1, touched[size_t(i)] = 1;
      ex_lnram_[size_t(i)]++, ex_nram_++;
    }
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  for (size_t k = 0; k < want; k++) ex_va_->unmap(size_t(cand[k].second));
  if (first && ex_cnt_) Q27_CUDA(cudaMemset(ex_cnt_, 0, size_t(M::kLayers) * E * 4));
  if (ex_home_tables() || first) graphs_drop();  // (a layer reads its table now; the steps count the routing)
  ex_lent_ += want * kExPage, ex_lends_++;
  return true;
}

bool Qwen4Model::ex_home_reclaim() {
  constexpr int E = M::kExperts;
  std::vector<std::pair<float, int>> cand;  // unmapped pages, those whose owners are in host memory and used first
  for (size_t p = 0; p < ex_page_mats_.size(); p++) {
    if (ex_va_->mapped(p)) continue;
    float s = 0;
    for (int slot : ex_page_mats_[p])
      if (ex_where_[size_t(slot)] < 0) s -= ex_key(slot / 3);
    cand.emplace_back(s, int(p));
  }
  if (cand.empty()) return false;
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const size_t n = std::min(cand.size(), std::min(kExChunk, fr > vram_keep_ ? fr - vram_keep_ : 0) / kExPage);
  if (!n) return false;
  std::partial_sort(cand.begin(), cand.begin() + ptrdiff_t(n), cand.end());
  Q27_CUDA(cudaDeviceSynchronize());
  for (size_t k = 0; k < n; k++) ex_va_->map(size_t(cand[k].second));
  std::vector<char> touched(M::kLayers, 0);
  for (size_t k = 0; k < n; k++)
    for (int slot : ex_page_mats_[size_t(cand[k].second)]) {
      if (ex_occ_[size_t(slot)] >= 0) continue;
      const int i = slot / 3 / E, m = slot % 3;
      const size_t b = size_t(ex_home(slot) - ex_va_->base()), eb = size_t(ex_eb_[i][m]);
      bool all = true;  // (every page the slot spans is mapped)
      for (size_t p = b / kExPage; p <= (b + eb - 1) / kExPage && all; p++) all = ex_va_->mapped(p);
      if (!all) continue;
      int mat = ex_where_[size_t(slot)] < 0 ? slot : -1;  // the owner, else the tensor's hottest in host memory
      for (int e = 0; e < E && mat != slot; e++) {
        const int c = (i * E + e) * 3 + m;
        if (ex_where_[size_t(c)] < 0 && (mat < 0 || ex_key(c / 3) > ex_key(mat / 3))) mat = c;
      }
      if (mat < 0) continue;
      const int e = mat / 3 % E;
      const uint8_t*& t = ex_tab_h_[size_t(i) * 3 * E + size_t(m) * E + e];
      uint8_t* h = const_cast<uint8_t*>(t);
      Q27_CUDA(cudaMemcpy(ex_home(slot), h, eb, cudaMemcpyDefault));
      ex_hfree_[size_t(i) * 3 + m].push_back(h);
      t = ex_home(slot);
      ex_occ_[size_t(slot)] = mat, ex_where_[size_t(mat)] = slot, touched[size_t(i)] = 1;
      ex_lnram_[size_t(i)]--, ex_nram_--;
    }
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  if (ex_home_tables() || !ex_nram_) graphs_drop();  // (a layer reads its experts directly again; no counting)
  ex_lent_ -= n * kExPage, ex_reclaims_++;
  return true;
}

void Qwen4Model::ex_home_adapt(int mode) {
  constexpr int L = M::kLayers, E = M::kExperts;
  struct Swap {
    float gain;
    int hot, cold;  // matrices: in host memory, in a slot
  };
  std::vector<Swap> cand;
  for (int i = 0; i < L; i++) {
    float* sc = &ex_score_[size_t(i) * E];
    const uint32_t* c = ex_cnt_h_ + size_t(i) * E;
    for (int e = 0; e < E; e++) {
      ex_seen_ += c[e];
      int r = 0;
      for (int m = 0; m < 3; m++) r += ex_where_[size_t((i * E + e) * 3 + m)] < 0;
      ex_seen_ram_ += c[e] * r / 3;
      sc[e] = sc[e] * kAdaptDecay + float(c[e]);
    }
    if (!ex_lnram_[size_t(i)]) continue;
    for (int m = 0; m < 3; m++) {
      int hot = -1, cold = -1;
      for (int e = 0; e < E; e++) {
        const bool ram = ex_where_[size_t((i * E + e) * 3 + m)] < 0;
        if (ram && (hot < 0 || sc[e] > sc[hot])) hot = e;
        if (!ram && (cold < 0 || sc[e] < sc[cold])) cold = e;
      }
      if (hot >= 0 && cold >= 0 && sc[hot] >= 2.f && sc[hot] > 1.5f * sc[cold] + 1.f)
        cand.push_back({sc[hot] - sc[cold], (i * E + hot) * 3 + m, (i * E + cold) * 3 + m});
    }
  }
  std::sort(cand.begin(), cand.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
  if (int(cand.size()) > 3 * ex_max_swaps_[mode]) cand.resize(size_t(3 * ex_max_swaps_[mode]));  // (3 a expert)
  std::vector<char> touched(L, 0);
  for (const Swap& w : cand) {
    const int i = w.hot / 3 / E, m = w.hot % 3, slot = ex_where_[size_t(w.cold)];
    const size_t eb = size_t(ex_eb_[i][m]);
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E + size_t(m) * E;
    uint8_t* v = ex_home(slot);
    uint8_t* r = const_cast<uint8_t*>(tab[w.hot / 3 % E]);  // mapped host memory
    Q27_CUDA(cudaMemcpyAsync(ex_stage_, v, eb, cudaMemcpyDeviceToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(v, r, eb, cudaMemcpyDefault, s_));
    Q27_CUDA(cudaMemcpyAsync(r, ex_stage_, eb, cudaMemcpyDefault, s_));
    tab[w.hot / 3 % E] = v, tab[w.cold / 3 % E] = r;
    ex_occ_[size_t(slot)] = w.hot, ex_where_[size_t(w.hot)] = slot, ex_where_[size_t(w.cold)] = -1;
    touched[size_t(i)] = 1, ex_swaps_++;
  }
  for (int i = 0; i < L; i++)
    if (touched[size_t(i)])
      Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[i].etab), ex_tab_h_ + size_t(i) * 3 * E,
                               size_t(3) * E * sizeof(void*), cudaMemcpyHostToDevice, s_));
}

bool Qwen4Model::ex_lend_chunk() {
  constexpr int E = M::kExperts;
  if (ex_home_) return lend_on_ && ex_home_lend();
  if (!lend_on_ || ex_lent_ + kExChunk > lend_max_) return false;
  int best = -1;
  float bk = 0;
  for (size_t k = 0; k < ex_chunk_items_.size(); k++) {
    if (!ex_va_->mapped(k) || ex_chunk_items_[k].empty()) continue;
    float s = 0;
    for (int id : ex_chunk_items_[k]) s += ex_key(id);
    if (best < 0 || s < bk) best = int(k), bk = s;
  }
  if (best < 0) return false;
  try {  // (at most two more host chunks: the experts of one chunk, and the end of the last one)
    host_ram_check(2 * kExChunk, "QWEN4_EXPERTS_LEND");
  } catch (const std::exception& e) {
    log("qwen4: no expert lent to the KV: %s", e.what());
    return false;
  }
  Q27_CUDA(cudaDeviceSynchronize());  // (no work in flight reads the chunk)
  if (ex_cnt_ && !ex_nram_) {  // (the first expert in RAM: the graphs now count the routing)
    Q27_CUDA(cudaMemset(ex_cnt_, 0, size_t(M::kLayers) * E * 4));
    graphs_drop();
  }
  std::vector<char> touched(M::kLayers, 0);
  for (int id : ex_chunk_items_[size_t(best)]) {
    const int i = id / E, e = id % E;
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E;
    for (int m = 0; m < 3; m++) {
      uint8_t* h = ex_host_place(i, m);
      Q27_CUDA(cudaMemcpy(h, tab[m * E + e], size_t(ex_eb_[i][m]), cudaMemcpyDeviceToHost));
      void* dp = nullptr;
      Q27_CUDA(cudaHostGetDevicePointer(&dp, h, 0));
      tab[m * E + e] = static_cast<const uint8_t*>(dp);
    }
    ex_ram_[size_t(id)] = 1, touched[size_t(i)] = 1, ex_nram_++;
  }
  ex_chunk_items_[size_t(best)].clear();
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  ex_va_->unmap(size_t(best));
  ex_lent_ += kExChunk, ex_lends_++;
  return true;
}

bool Qwen4Model::ex_reclaim_chunk() {
  constexpr int E = M::kExperts;
  if (ex_home_) return ex_home_reclaim();
  int k = -1;
  for (size_t c = 0; c < ex_chunk_items_.size() && k < 0; c++)
    if (!ex_va_->mapped(c)) k = int(c);
  if (k < 0) return false;
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  if (fr < kExChunk + vram_keep_) return false;
  std::vector<std::pair<float, int>> cand;  // the experts in RAM, the most used first
  for (int id = 0; id < M::kLayers * E; id++)
    if (ex_ram_[size_t(id)]) cand.emplace_back(-ex_key(id), id);
  std::sort(cand.begin(), cand.end());
  Q27_CUDA(cudaDeviceSynchronize());
  ex_va_->map(size_t(k));
  std::vector<char> touched(M::kLayers, 0);
  size_t off = 0;
  for (const auto& [nk, id] : cand) {
    const int i = id / E, e = id % E;
    const size_t sb = size_t(ex_eb_[i][0] + ex_eb_[i][1] + ex_eb_[i][2]);
    if (off + sb > kExChunk) continue;
    uint8_t* slot = ex_va_->base() + size_t(k) * kExChunk + off;
    off += sb;
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E;
    size_t mo = 0;
    for (int m = 0; m < 3; m++) {
      uint8_t* h = const_cast<uint8_t*>(tab[m * E + e]);
      Q27_CUDA(cudaMemcpy(slot + mo, h, size_t(ex_eb_[i][m]), cudaMemcpyDefault));
      ex_hfree_[size_t(i) * 3 + m].push_back(h);
      tab[m * E + e] = slot + mo;
      mo += size_t(ex_eb_[i][m]);
    }
    ex_ram_[size_t(id)] = 0, touched[size_t(i)] = 1, ex_nram_--;
    ex_chunk_items_[size_t(k)].push_back(id);
  }
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  if (!ex_nram_) graphs_drop();  // (none in RAM any more: no counting)
  ex_lent_ -= kExChunk, ex_reclaims_++;
  return true;
}

size_t Qwen4Model::kv_upto(size_t a) const {
  return kvr_cap_ ? size_t(kvr_lo_) * kv_bpp_[a] : SIZE_MAX;
}

bool Qwen4Model::kv_grow(bool lend) {
  if (!kv_vmm_ || pool_pages_ >= kv_cap_pages_) return false;
  const int to = std::min(kv_cap_pages_, pool_pages_ + kKvUnit);
  size_t need = 0;
  for (size_t a = 0; a < kv_va_.size(); a++) {
    const size_t c = kv_va_[a]->chunk();
    for (size_t i = 0; i < (size_t(to) * kv_bpp_[a] + c - 1) / c; i++) need += kv_va_[a]->mapped(i) ? 0 : c;
  }
  const size_t lent0 = ex_lent_;
  for (;;) {
    size_t fr = 0, tot = 0;
    Q27_CUDA(cudaMemGetInfo(&fr, &tot));
    if (fr >= need + vram_keep_) break;
    if (!lend || (!ex_stage_lend() && !ex_lend_chunk())) return false;
  }
  for (size_t a = 0; a < kv_va_.size(); a++) kv_va_[a]->resize(size_t(to) * kv_bpp_[a], kv_upto(a));
  for (int p = pool_pages_; p < to; p++) free_pages_.insert(p);
  log("qwen4: KV pool %d -> %d pages (%d tokens)%s, %.2f GiB of experts in RAM lent", pool_pages_, to,
      to * qw4::kPageTokens, ex_lent_ > lent0 ? " with VRAM from the experts" : "", ex_lent_ / 1073741824.0);
  pool_pages_ = to, kv_grows_++;
  return true;
}

void Qwen4Model::kv_compact() {
  const int n = kv_vmm_ ? kv_pages_total() : pool_pages_;
  std::vector<int> cref(size_t(n), 0);  // (references from checkpoints)
  for (const Ckpt& c : ckpts_)
    for (int p : c.h.pt) cref[size_t(p)]++;
  std::vector<int> to(size_t(n), -1);
  std::vector<int> from;  // (host pages from the top, then the pool's above where it started)
  for (int p = kvr_lo_ + kvr_pages_ - 1; p >= kvr_lo_ && kvr_pages_; p--) from.push_back(p);
  for (int p = pool_pages_ - 1; p >= kv_base_pages_; p--) from.push_back(p);
  int moved = 0;
  for (int p : from) {
    if (!page_refs_[p] || page_refs_[p] != cref[size_t(p)]) continue;
    const auto q = free_pages_.begin();
    if (q == free_pages_.end() || *q >= p) break;
    const int d = *q;
    free_pages_.erase(q);
    page_copy(d, p);  // (on s_; kv_shrink synchronizes before it unmaps)
    page_refs_[d] = page_refs_[p], page_refs_[p] = 0;
    free_pages_.insert(p);
    to[size_t(p)] = d, moved++;
  }
  if (!moved) return;
  for (Ckpt& c : ckpts_)
    for (int& p : c.h.pt)
      if (to[size_t(p)] >= 0) p = to[size_t(p)];
}

bool Qwen4Model::kv_ram_more() {
  if (kvr_pages_ >= kvr_cap_) return false;
  const int lo = kvr_lo_ + kvr_pages_, hi = lo + kvr_unit_;
  auto first = [&](size_t a) { return size_t(lo) * kv_bpp_[a] / kv_va_[a]->chunk(); };
  try {
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a]) kv_va_[a]->map(first(a), true, size_t(kvr_unit_) * kv_bpp_[a] / kv_va_[a]->chunk());
  } catch (const std::exception& e) {  // (out of pinned host memory: the unit back)
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a] && kv_va_[a]->mapped(first(a))) kv_va_[a]->unmap(first(a));
    log("qwen4: no more KV pages in host RAM: %s", e.what());
    kvr_cap_ = kvr_pages_;
    return false;
  }
  for (int p = lo; p < hi; p++) free_pages_.insert(free_pages_.end(), p);
  kvr_pages_ += kvr_unit_;
  log("qwen4: KV pages in host RAM %d -> %d (%d tokens)", kvr_pages_ - kvr_unit_, kvr_pages_,
      kvr_pages_ * qw4::kPageTokens);
  return true;
}

void Qwen4Model::kvs_prepare(int T) {
  stage_on_ = false, kvs_pref_ = nullptr;
  if (!kvs_cap_ || T <= kSpecMax || lanes_on_) return;
  kvs_host_.clear();
  for (size_t i = 0; i < pt_.size(); i++) {
    pt_stage_h_[i] = pt_[i];
    if (pt_[i] >= kvr_lo_) kvs_host_.push_back(int(i));
  }
  if (kvs_host_.empty()) return;
  kvs_all_ = int(kvs_host_.size()) <= kvs_cap_;
  if (kvs_all_) {  // (the same table for every layer: made once)
    kvs_runs_.clear(), kvs_new_.clear();
    int next = kvs_lo_;
    const int first_new = pos_ / qw4::kPageTokens;  // (the page of the forward's first position on: written by it)
    for (int i : kvs_host_) {
      const int p = pt_[size_t(i)];
      auto& runs = i < first_new ? kvs_runs_ : kvs_new_;
      if (!runs.empty() && runs.back()[0] + runs.back()[2] == p) runs.back()[2]++;
      else runs.push_back({p, next, 1});
      pt_stage_h_[size_t(i)] = next++;
    }
    Q27_CUDA(cudaMemcpyAsync(pt_stage_d_, pt_stage_h_, pt_.size() * sizeof(int), cudaMemcpyHostToDevice, s_));
  }
  stage_on_ = true;
}

void Qwen4Model::kvs_copy(State& S, int T) {
  const size_t kb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, true),
               vb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, false);
  if (!kvs_all_) {  // the host pages this layer's rows select most; the others read over PCIe
    const size_t n = pt_.size();
    Q27_CUDA(cudaMemsetAsync(kvs_hits_d_, 0, n * sizeof(int), s_));
    qw4::qsa_page_hits(sel_, nsel_, T, kvs_hits_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(kvs_hits_h_, kvs_hits_d_, n * sizeof(int), cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));  // (also: the previous layer's table upload is done with pt_stage_h_)
    std::vector<int> pick(kvs_host_);
    std::partial_sort(pick.begin(), pick.begin() + kvs_cap_, pick.end(),
                      [&](int a, int b) { return kvs_hits_h_[a] > kvs_hits_h_[b]; });
    pick.resize(size_t(kvs_cap_));
    std::sort(pick.begin(), pick.end());
    kvs_runs_.clear();
    for (int i : kvs_host_) pt_stage_h_[size_t(i)] = pt_[size_t(i)];
    int next = kvs_lo_, staged = 0;
    for (int i : pick) {
      if (!kvs_hits_h_[i]) continue;  // (no row reads it: left in host memory)
      const int p = pt_[size_t(i)];
      if (!kvs_runs_.empty() && kvs_runs_.back()[0] + kvs_runs_.back()[2] == p &&
          kvs_runs_.back()[1] + kvs_runs_.back()[2] == next)
        kvs_runs_.back()[2]++;
      else
        kvs_runs_.push_back({p, next, 1});
      pt_stage_h_[size_t(i)] = next++, staged++;
    }
    kvs_staged_ += staged, kvs_direct_ += int64_t(kvs_host_.size()) - staged;
    Q27_CUDA(cudaMemcpyAsync(pt_stage_d_, pt_stage_h_, n * sizeof(int), cudaMemcpyHostToDevice, s_));
  }
  auto copy = [&](const std::vector<std::array<int, 3>>& runs, cudaStream_t s) {
    for (const auto& r : runs) {
      Q27_CUDA(cudaMemcpyAsync(S.kc + size_t(r[1]) * kb, S.kc + size_t(r[0]) * kb, size_t(r[2]) * kb,
                               cudaMemcpyDeviceToDevice, s));
      Q27_CUDA(cudaMemcpyAsync(S.vc + size_t(r[1]) * vb, S.vc + size_t(r[0]) * vb, size_t(r[2]) * vb,
                               cudaMemcpyDeviceToDevice, s));
    }
  };
  if (!kvs_all_) {
    copy(kvs_runs_, s_);
    return;
  }
  if (kvs_pref_ == &S) Q27_CUDA(cudaStreamWaitEvent(s_, ev_sready_, 0));
  else copy(kvs_runs_, s_);
  kvs_pref_ = nullptr;
  copy(kvs_new_, s_);  // (after the layer's kv_store: on s_)
}

void Qwen4Model::kvs_prefetch(const State& S) {
  if (!stage_on_ || !kvs_all_ || kvs_runs_.empty()) return;
  Q27_CUDA(cudaEventRecord(ev_sfree_, s_));  // (the range's last reader, the previous attention, is on s_)
  Q27_CUDA(cudaStreamWaitEvent(ss_, ev_sfree_, 0));
  const size_t kb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, true),
               vb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, false);
  for (const auto& r : kvs_runs_) {
    Q27_CUDA(cudaMemcpyAsync(S.kc + size_t(r[1]) * kb, S.kc + size_t(r[0]) * kb, size_t(r[2]) * kb,
                             cudaMemcpyDeviceToDevice, ss_));
    Q27_CUDA(cudaMemcpyAsync(S.vc + size_t(r[1]) * vb, S.vc + size_t(r[0]) * vb, size_t(r[2]) * vb,
                             cudaMemcpyDeviceToDevice, ss_));
  }
  Q27_CUDA(cudaEventRecord(ev_sready_, ss_));
  kvs_pref_ = &S;
}

void Qwen4Model::kv_shrink() {
  if (!kv_vmm_) return;
  if (((ex_lent_ > 0 || ex_stage_lent_) && pool_pages_ > kv_base_pages_) || kvr_pages_) kv_compact();
  bool synced = false;
  auto sync = [&] {
    if (!synced) Q27_CUDA(cudaDeviceSynchronize());
    synced = true;
  };
  const int pool0 = pool_pages_, kvr0 = kvr_pages_;
  const size_t lent0 = ex_lent_;
  while (kvr_pages_ > 0) {  // (the top unit of host pages back when it is free)
    const int lo = kvr_lo_ + kvr_pages_ - kvr_unit_;
    const auto top = free_pages_.lower_bound(lo);
    if (int(std::distance(top, free_pages_.end())) != kvr_unit_) break;
    sync();
    free_pages_.erase(top, free_pages_.end());
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a]) kv_va_[a]->unmap(size_t(lo) * kv_bpp_[a] / kv_va_[a]->chunk());
    kvr_pages_ -= kvr_unit_;
  }
  while (pool_pages_ > kv_base_pages_) {  // (the top unit back when it is free and another unit's worth is)
    const int lo = kv_base_pages_ + (pool_pages_ - kv_base_pages_ - 1) / kKvUnit * kKvUnit, n = pool_pages_ - lo;
    const auto top = free_pages_.lower_bound(lo), end = free_pages_.lower_bound(pool_pages_);
    if (int(std::distance(free_pages_.begin(), top)) < kKvUnit) break;
    if (int(std::distance(top, end)) != n) break;
    sync();
    free_pages_.erase(top, end);
    for (size_t a = 0; a < kv_va_.size(); a++) kv_va_[a]->resize(size_t(lo) * kv_bpp_[a], kv_upto(a));
    pool_pages_ = lo, kv_shrinks_++;
  }
  if (kvr_pages_ != kvr0)
    log("qwen4: KV pages in host RAM %d -> %d", kvr0, kvr_pages_);
  while (ex_lent_ > 0 && ex_reclaim_chunk()) {
  }
  if (!ex_lent_) ex_stage_reclaim();
  if (pool_pages_ != pool0 || ex_lent_ != lent0)
    log("qwen4: KV pool %d -> %d pages, %.2f GiB of experts lent", pool0, pool_pages_, ex_lent_ / 1073741824.0);
}

void Qwen4Model::load_layer(const SafeTensors& f, int i, Layer& L) {
  {
    const std::string b = "blk." + std::to_string(i) + ".";
    const bool attn = i == M::kLayers || M::is_attn(i);
    L.hc_attn_norm = load_f32(f, b + "hc_attn_norm.weight", kHD);
    L.hc_ffn_norm = load_f32(f, b + "hc_ffn_norm.weight", kHD);
    load_linear(f, b + "hc_attn_down_inject.weight", L.hc_attn_down, M::kHcDownPad);
    load_linear(f, b + "hc_attn_up.weight", L.hc_attn_up);
    load_linear(f, b + "hc_ffn_down_inject.weight", L.hc_ffn_down, M::kHcDownPad);
    load_linear(f, b + "hc_ffn_up.weight", L.hc_ffn_up);
    if (attn) {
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
    L.router = load_router(f, {b + "ffn_gate_inp.weight", b + "ffn_gate_inp_shexp.weight"});
    if (!load_experts(f, i, L)) {
      dtag(kPoolWeights, "routed experts");
      load_linear(f, b + "ffn_gate_exps.weight", L.gate_e);
      load_linear(f, b + "ffn_up_exps.weight", L.up_e);
      load_linear(f, b + "ffn_down_exps.weight", L.down_e);
      dtag(kPoolWeights, "main model");
    }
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
}

// The buffers that do not depend on max_tokens first, then the context's (KV, the indexer's keys, the selection's
// work area) in what is left: max_tokens is lowered to fit with MAX_TOKENS_FIT=1, else a context that does not fit
// fails (beyond the free memory WSL2 / WDDM would move memory to system RAM without an error).
void Qwen4Model::alloc_buffers() {
  const int C = chunk_;
  dtag(kPoolAct, "work buffers");
  st_.resize(M::kLayers);
  int gl = 0;
  for (int i = 0; i < M::kLayers; i++)
    if (!M::is_attn(i)) st_[i].gi = gl++;
  if (mtp_) {
    const int R = std::max(C, int(kSpecMax));
    mtp_hin_ = dalloc_t<float>(size_t(R) * kHD);
    mtp_hv_ = dalloc_t<float>(size_t(kSpecMax) * kHD);
    mtp_hprev_ = dalloc_t<float>(kHD);
    mtp_tok_d_ = dalloc_t<int32_t>(R);
    mtp_chain_d_ = dalloc_t<int32_t>(1);
    mtp_out_d_ = dalloc_t<int32_t>(kSpecMax);
    mtp_pos_d_ = dalloc_t<int>(1);
  }
  if (const char* e = getenv("MAX_SEQS"); e && *e) nlanes_ = std::clamp(atoi(e), 1, kMaxLanes);
  // (a batched step's rows: at most kSpecMax per lane, kMaxBatchRows in all)
  vrows_ = std::min(kMaxBatchRows, int(kSpecMax) * nlanes_);
  const int GL = M::kGdnLayers, V = vrows_;
  dtag(kPoolState, "GDN and n-gram state");
  for (int c = 0; c < 2; c++) {
    conv_all_[c] = dalloc_t<float>(GL * kConvSt);
    ssm_all_[c] = dalloc_t<float>(GL * kSsmSt);
    ple_hist_[c] = dalloc_t<float>(size_t(kHD) * M::kPleHist);
    ple_prev_[c] = dalloc_t<int32_t>(2);
  }
  vraw_ = dalloc_t<float>(size_t(GL) * V * M::kConvDim);
  vq_ = dalloc_t<float>(size_t(GL) * V * M::kKHeads * M::kKDim);
  vk_ = dalloc_t<float>(size_t(GL) * V * M::kKHeads * M::kKDim);
  vv_ = dalloc_t<float>(size_t(GL) * V * M::kVHeads * M::kVDim);
  vg_ = dalloc_t<float>(size_t(GL) * V * M::kVHeads);
  vb_ = dalloc_t<float>(size_t(GL) * V * M::kVHeads);
  dtag(kPoolAct, "draft buffers");
  if (dflash_) df_alloc();
  dtag(kPoolAct, "work buffers");
  pos_d_ = dalloc_t<int>(1);
  zeros_ = dalloc_t<int32_t>(kMaxBatchRows);
  Q27_CUDA(cudaMemset(zeros_, 0, kMaxBatchRows * 4));
  {  // the shared expert's identity map and tile tables (tiles of gg_moe_vec_tile_rows() rows of expert 0)
    std::vector<int32_t> map(kMaxBatchRows);
    for (int i = 0; i < kMaxBatchRows; i++) map[i] = i;
    sh_map_ = dalloc_t<int32_t>(kMaxBatchRows);
    Q27_CUDA(cudaMemcpy(sh_map_, map.data(), kMaxBatchRows * 4, cudaMemcpyHostToDevice));
    const int tr = gg_moe_vec_tile_rows();
    std::vector<int4> tiles;
    sh_toff_.assign(kMaxBatchRows + 1, 0);
    for (int T = 1; T <= kMaxBatchRows; T++) {
      sh_toff_[T] = int(tiles.size());
      const int n = gg_moe_vec_tiles(T, 1);
      for (int t = 0; t < n; t++)
        tiles.push_back(t * tr < T ? make_int4(0, t * tr, T, 0) : make_int4(-1, 0, 0, 0));
    }
    sh_tiles_ = dalloc_t<int4>(tiles.size());
    Q27_CUDA(cudaMemcpy(sh_tiles_, tiles.data(), tiles.size() * sizeof(int4), cudaMemcpyHostToDevice));
  }
  io_ids_ = std::max(C, int(kSpecMax));
  Q27_CUDA(cudaHostAlloc(&h_io_, (size_t(io_ids_) + 2 * kSpecMax * 64 + 2 + kSpecMax) * 4, cudaHostAllocDefault));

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
  // skinny_gg's split partials: the largest over the projections (64 rows) that split K (one split writes the output
  // directly: the LM head's 248,320 rows, 61 MiB of partials, need none).
  const int shapes[][2] = {{M::kHcDownPad, kHD}, {kHD, M::kHcRank}, {kGdnIn, kD}, {kD, 4096}, {kQkv, kD},
                           {2 * M::kSharedInter, kD}, {kD, 512}, {M::kHcRank, kHD}, {M::kVocab, kD}};
  for (const auto& sh : shapes)
    if (const int sp = gg_splits(sh[0], sh[1]); sp > 1)
      skinny_ws_bytes_ = std::max(skinny_ws_bytes_, size_t(sp) * 64 * sh[0] * 4);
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
  attn_ws_ = static_cast<float*>(dalloc(qw4::qsa_attention_ws_bytes(C, nlanes_ > 1 ? vrows_ : 0)));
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
  if (const char* e = getenv("QWEN4_ROUTE_STATS"); e && *e) {
    rstat_path_ = e;
    const size_t nc = size_t(2) * M::kLayers * M::kExperts, nu = size_t(M::kLayers) * (kMaxBatchRows + 1) * 2;
    rstat_ = dalloc_t<uint32_t>(nc);
    runi_ = dalloc_t<unsigned long long>(nu);
    Q27_CUDA(cudaMemset(rstat_, 0, nc * 4));
    Q27_CUDA(cudaMemset(runi_, 0, nu * 8));
  }
  shg_ = dalloc_t<float>(size_t(C) * 2 * M::kSharedInter);
  sh_ = dalloc_t<float>(size_t(C) * kD);
  eg_ = dalloc_t<float>(A * M::kExpertInter);
  eu_ = dalloc_t<float>(A * M::kExpertInter);
  ey_ = dalloc_t<float>(A * kD);
  exq_ = dalloc_t<int8_t>(A * kD);
  exds_ = dalloc_t<float2>(A * kD / 32);
  ehq_ = dalloc_t<int8_t>(A * M::kExpertInter);
  shq_ = dalloc_t<int8_t>(size_t(kMaxBatchRows) * M::kSharedInter);
  shds_ = dalloc_t<float2>(size_t(kMaxBatchRows) * M::kSharedInter / 32);
  ehds_ = dalloc_t<float2>(A * M::kExpertInter / 32);
  etiles_ = dalloc_t<int4>(std::max(gg_moe_tiles(int(A), M::kExperts),
                                    gg_moe_vec_tiles(kMaxBatchRows * M::kExpertsUsed, M::kExperts)));

  prow_ = dalloc_t<int32_t>(size_t(C) * M::kPleHeads);
  if (!table_path_.empty()) {
    const int n = C * M::kPleHeads;
    ple_io_ = std::make_unique<PleIo>(table_path_, table_offset_, M::kPleRows, int(table_row_bytes_), n, ple_ids_);
    table_ = ple_io_->stage_dev();
    table_bytes_ = ple_io_->host_bytes();
    std::vector<int32_t> iota(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) iota[size_t(i)] = i;
    iota_d_ = dalloc_t<int32_t>(size_t(n));
    Q27_CUDA(cudaMemcpy(iota_d_, iota.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
    ple_seq_d_ = dalloc_t<unsigned>(1);
    Q27_CUDA(cudaMemset(ple_seq_d_, 0, 4));
    log("qwen4: n-gram table read from %s (%s)", table_path_.c_str(), ple_io_->describe().c_str());
  }
  pemb_ = dalloc_t<float>(size_t(C) * kD);
  xbf_ = dalloc_t<bf16>(size_t(C) * kD);
  rtmp_ = dalloc_t<float>(size_t(C) * kRouterPad);
  pkey_ = dalloc_t<float>(size_t(C) * kHD);
  pval_ = dalloc_t<float>(size_t(C) * kD);
  pscore_ = dalloc_t<float>(size_t(C) * M::kHc);

  logits_ = dalloc_t<float>(size_t(kLogitRows) * M::kVocab);
  top_i_ = dalloc_t<int32_t>(size_t(kLogitRows) * 64);
  top_l_ = dalloc_t<float>(size_t(kLogitRows) * 64);
  spec_out_d_ = dalloc_t<int32_t>(1 + kSpecMax);
  mask_dev_ = dalloc_t<uint32_t>(size_t(kMaskRows) * kMaskWords);
  Q27_CUDA(cudaHostAlloc(&mask_host_, size_t(kMaskRows) * kMaskWords * 4, cudaHostAllocDefault));
  memset(mask_host_, 0xFF, size_t(kMaskRows) * kMaskWords * 4);
  alloc_context();
  counts_d_ = dalloc_t<uint32_t>(M::kVocab);
  Q27_CUDA(cudaMemset(counts_d_, 0, size_t(M::kVocab) * 4));
  bias_ids_d_ = dalloc_t<int32_t>(kMaxBias);
  bias_vals_d_ = dalloc_t<float>(kMaxBias);
  eos_d_ = dalloc_t<int32_t>(2);
  Q27_CUDA(cudaMemcpy(eos_d_, kEos, sizeof kEos, cudaMemcpyHostToDevice));
  lp_d_ = dalloc_t<Logprobs>(1);
  Q27_CUDA(cudaHostAlloc(&lp_h_, sizeof(Logprobs), cudaHostAllocDefault));
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  static const char* kKvNames[] = {"f16", "fp8", "nvfp4", "fp8k_nvfp4v"};
  static const char* kIdxNames[] = {"fp32", "bf16", "fp8"};
  log("qwen4: ready, max_tokens %d, KV %s, indexer keys %s, prefill chunk %d, %.2f GiB of VRAM free", max_tokens_,
      kKvNames[int(kv_type_)], kIdxNames[int(idx_type_)], chunk_, fr / 1073741824.0);
}

namespace {

// Device bytes of the context of L tokens: per attention layer (and the MTP's) the K / V, the indexer's keys and
// their pooled groups; the selection's work area for chunks of C.
size_t context_bytes(int L, int C, bool mtp, KvType kv, qw4::IdxType it) {
  using M = Qwen4_35B_A3B;
  const size_t layer = size_t(L) * M::kKvHeads * (kv_row_bytes<M>(kv, true) + kv_row_bytes<M>(kv, false)) +
                       size_t(L) * M::kIdxDim * qw4::idx_raw_bytes(it) +
                       size_t(L / M::kGroup) * M::kIdxDim * qw4::idx_pooled_bytes(it);
  return layer * (M::kAttnLayers + (mtp ? 1 : 0)) + qw4::qsa_select_ws_bytes(C, L);
}

}  // namespace

void Qwen4Model::alloc_context() {
  alloc_areas();
  if (!slot_mem_.empty()) kvh_budget_ = kv_ram_budget();
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const char* m = getenv("WDDM_MARGIN_GIB");
  // the display driver's margin, and room for the CUDA graphs and the kernels' lazy work areas
  const double margin = (m && *m ? atof(m) : 0.6) + 0.5;
  const size_t avail = fr > size_t(margin * 1073741824.0) ? fr - size_t(margin * 1073741824.0) : 0;
  constexpr size_t P = qw4::kPageTokens;
  const size_t bpp[4] = {P * M::kKvHeads * kv_row_bytes<M>(kv_type_, true), P * M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
                         P * M::kIdxDim * qw4::idx_raw_bytes(idx_type_),
                         P / M::kGroup * M::kIdxDim * qw4::idx_pooled_bytes(idx_type_)};  // (kc, vc, idx_raw, idx_pooled)
  const size_t layers = size_t(M::kAttnLayers + (mtp_ ? 1 : 0));
  const size_t page_bytes = (bpp[0] + bpp[1] + bpp[2] + bpp[3]) * layers;
  const char* kr = getenv("QWEN4_KV_RAM_GIB");
  const double kv_ram = kr && *kr ? atof(kr) : 0.0;
  kv_vmm_ = lend_on_ || (kv_ram > 0 && VmmArea::supported());
  if (kv_ram > 0 && !kv_vmm_)
    log("qwen4: QWEN4_KV_RAM_GIB needs CUDA virtual memory management, missing here: the KV stays in VRAM");
  if (kv_vmm_) {  // the pool starts at what fits (MAX_TOKENS at most), may grow by lending (kv_grow), then into RAM
    constexpr size_t kGran = size_t(2) << 20;
    const size_t ws = qw4::qsa_select_ws_bytes(std::max(chunk_, vrows_), max_tokens_);
    const size_t slack = size_t(4 * layers) * kGran;  // (each array: whole 2 MiB chunks)
    size_t room = avail > ws + slack ? avail - ws - slack : 0;
    int fit = int(room / page_bytes);
    if (kv_ram > 0) {  // (all of it: MAX_TOKENS or more sequences than the VRAM holds)
      size_t u = 1024;  // (a unit of host pages: whole chunks of every array, one host allocation an array)
      for (size_t b : bpp) u = std::lcm(u, kGran / std::gcd(kGran, b));
      kvr_unit_ = int(u);
      const size_t hpage = (bpp[0] + bpp[1] + bpp[2]) * layers, ppage = bpp[3] * layers;
      kvr_cap_ = int(size_t(kv_ram * 1073741824.0) / hpage / u * u);
      // the staging range: QWEN4_KV_STAGE_MIB (default: as many pages as one sequence may have in host memory),
      // whole chunks of the K and V arrays
      size_t su = 1;
      for (int k = 0; k < 2; k++) su = std::lcm(su, kGran / std::gcd(kGran, bpp[k]));
      const char* se = getenv("QWEN4_KV_STAGE_MIB");
      const size_t one = size_t(max_tokens_ + 2 * kSpecMax) / P + 1;  // (the most host pages one sequence has)
      const size_t want = se && *se ? size_t(atof(se) * 1048576.0) / (bpp[0] + bpp[1]) : one;
      kvs_cap_ = int(std::min(size_t(kvr_cap_), (want + su - 1) / su * su));
      if (!kvr_cap_) log("qwen4: QWEN4_KV_RAM_GIB is less than one unit of host pages (%.2f GiB): none", u * hpage / 1073741824.0);
      const size_t take = size_t(kvr_cap_) * ppage + size_t(kvs_cap_) * (bpp[0] + bpp[1]) + slack;  // (pooled, staging)
      room = room > take ? room - take : 0;
      fit = int(room / page_bytes);
    }
    kv_base_pages_ = std::min(fit, max_tokens_ / int(P));
    kv_cap_pages_ = fit + int(lend_max_ / page_bytes);
    if (kvr_cap_) kvr_lo_ = (kv_cap_pages_ + kvr_unit_ - 1) / kvr_unit_ * kvr_unit_, kvs_lo_ = kvr_lo_ + kvr_cap_;
    if ((kv_cap_pages_ + kvr_cap_) * int(P) < max_tokens_) {
      const char* fit_env = getenv("MAX_TOKENS_FIT");
      const int L = (kv_cap_pages_ + kvr_cap_) * int(P) / 1024 * 1024;
      Q27_CHECK(fit_env && *fit_env == '1' && L >= std::max(1024, chunk_),
                "not enough VRAM: a context of " + std::to_string(max_tokens_) + " tokens needs more than the " +
                    std::to_string((kv_cap_pages_ + kvr_cap_) * int(P)) +
                    " the free VRAM, QWEN4_EXPERTS_LEND and QWEN4_KV_RAM_GIB give (MAX_TOKENS_FIT=1 lowers MAX_TOKENS)");
      log("qwen4: max_tokens %d is more than the free VRAM, QWEN4_EXPERTS_LEND and QWEN4_KV_RAM_GIB hold: lowered to "
          "%d (MAX_TOKENS_FIT)", max_tokens_, L);
      max_tokens_ = L;
    }
    Q27_CHECK(kv_base_pages_ >= 1, "not enough VRAM for the KV pool");
    vram_keep_ = size_t((m && *m ? atof(m) : 0.6) * 1073741824.0);
    log("qwen4: KV pool %d pages (%d tokens), growing to %d (%d tokens) with VRAM from the experts, %d (%d tokens, "
        "%.2f GiB) in host RAM, a prefill staging range of %d pages (%.0f MiB)", kv_base_pages_, kv_base_pages_ * int(P),
        kv_cap_pages_, kv_cap_pages_ * int(P), kvr_cap_, kvr_cap_ * int(P),
        double(kvr_cap_) * double((bpp[0] + bpp[1] + bpp[2]) * layers) / 1073741824.0, kvs_cap_,
        double(kvs_cap_) * double(bpp[0] + bpp[1]) / 1048576.0);
  } else if (context_bytes(max_tokens_, chunk_, mtp_, kv_type_, idx_type_) > avail) {
    const char* fit_env = getenv("MAX_TOKENS_FIT");
    const bool fit = fit_env && *fit_env == '1';
    int L = max_tokens_ / 1024 * 1024;
    while (L >= 1024 && context_bytes(L, chunk_, mtp_, kv_type_, idx_type_) > avail) L -= 1024;
    Q27_CHECK(fit && L >= std::max(1024, chunk_),
              "not enough VRAM: a context of " + std::to_string(max_tokens_) + " tokens needs " +
                  std::to_string(context_bytes(max_tokens_, chunk_, mtp_, kv_type_, idx_type_) >> 20) + " MiB, " +
                  std::to_string(avail >> 20) + " MiB are free (MAX_TOKENS_FIT=1 lowers MAX_TOKENS)");
    log("qwen4: max_tokens %d does not fit the free VRAM: lowered to %d (MAX_TOKENS_FIT)", max_tokens_, L);
    max_tokens_ = L;
  }
  const int L = max_tokens_;  // (a multiple of kPageTokens)
  pool_pages_ = kv_vmm_ ? kv_base_pages_ : L / qw4::kPageTokens;
  const size_t cells = size_t(pool_pages_) * qw4::kPageTokens;
  VmmArea* stage_owner[2] = {nullptr, nullptr};  // (the first layer's K and V arrays own the staging memory)
  auto arr = [&](size_t per_page, size_t bytes, int kind) -> void* {  // kind: 0 K, 1 V, 2 raw, 3 pooled keys
    if (!kv_vmm_) return dalloc(bytes);
    auto a = std::make_unique<VmmArea>();
    a->reserve(size_t(kv_pages_total()) * per_page, size_t(2) << 20);
    a->resize(size_t(pool_pages_) * per_page, kvr_cap_ ? size_t(kvr_lo_) * per_page : SIZE_MAX);
    const size_t c = a->chunk();
    if (kvr_cap_ && kind == 3)  // (the pooled keys of the host pages: VRAM, all at load)
      for (size_t i = size_t(kvr_lo_) * per_page / c; i < size_t(kvs_lo_) * per_page / c; i++) a->map(i);
    if (kvr_cap_ && kind < 2) {  // (the staging range)
      const size_t i = size_t(kvs_lo_) * per_page / c;
      if (!stage_owner[kind]) a->map(i, false, size_t(kvs_cap_) * per_page / c), stage_owner[kind] = a.get();
      else a->alias(i, *stage_owner[kind], i);
    }
    const bool host = kind < 3;
    kv_va_.push_back(std::move(a));
    kv_bpp_.push_back(per_page);
    kv_host_.push_back(host);
    return kv_va_.back()->base();
  };
  dtag(kPoolKv, "K / V and indexer keys");
  auto alloc_state = [&](State& S) {
    S.kc = static_cast<uint8_t*>(arr(bpp[0], cells * M::kKvHeads * kv_row_bytes<M>(kv_type_, true), 0));
    S.vc = static_cast<uint8_t*>(arr(bpp[1], cells * M::kKvHeads * kv_row_bytes<M>(kv_type_, false), 1));
    S.idx_raw = arr(bpp[2], cells * M::kIdxDim * qw4::idx_raw_bytes(idx_type_), 2);
    S.idx_pooled = arr(bpp[3], cells / M::kGroup * M::kIdxDim * qw4::idx_pooled_bytes(idx_type_), 3);
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) alloc_state(st_[i]);
  if (mtp_) alloc_state(mtp_st_);
  dtag(kPoolAct, "work buffers");
  sel_ws_ = static_cast<float*>(dalloc(qw4::qsa_select_ws_bytes(std::max(chunk_, vrows_), L)));
  const int tab = L / qw4::kPageTokens;
  pt_d_ = dalloc_t<int>(tab);
  Q27_CUDA(cudaHostAlloc(&pt_host_, size_t(tab) * sizeof(int), cudaHostAllocDefault));
  host_allocs_.push_back(pt_host_);
  if (kvr_cap_) {
    pt_stage_d_ = dalloc_t<int>(tab);
    Q27_CUDA(cudaHostAlloc(&pt_stage_h_, size_t(tab) * sizeof(int), cudaHostAllocDefault));
    host_allocs_.push_back(pt_stage_h_);
    kvs_hits_d_ = dalloc_t<int>(tab);
    Q27_CUDA(cudaHostAlloc(&kvs_hits_h_, size_t(tab) * sizeof(int), cudaHostAllocDefault));
    host_allocs_.push_back(kvs_hits_h_);
  }
  free_pages_.clear();
  for (int p = 0; p < pool_pages_; p++) free_pages_.insert(free_pages_.end(), p);
  kvh_page_bytes_ = page_bytes;
  page_refs_.assign(kv_vmm_ ? kv_pages_total() : pool_pages_, 0);
  pt_.clear();
}

int Qwen4Model::page_alloc() {
  while (free_pages_.empty())
    if (!kv_more()) throw KvFull("qwen4: the KV pool is out of pages");
  const int p = *free_pages_.begin();
  free_pages_.erase(free_pages_.begin());
  page_refs_[p] = 1;
  return p;
}

void Qwen4Model::page_unref(int p) {
  Q27_CHECK(page_refs_[p] > 0, "qwen4: page reference count below zero");
  if (--page_refs_[p] == 0) free_pages_.insert(p);
}

bool Qwen4Model::kv_more() {
  if (kvh_budget_ && evict_one(true, false)) return true;
  if (kv_grow(false)) return true;
  if (evict_one()) return true;
  return kv_grow(true) || kv_ram_more();
}

void Qwen4Model::page_copy(int dst, int src) {
  constexpr size_t P = qw4::kPageTokens;
  const size_t kb = M::kKvHeads * kv_row_bytes<M>(kv_type_, true), vb = M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
               rb = M::kIdxDim * qw4::idx_raw_bytes(idx_type_), pb = M::kIdxDim * qw4::idx_pooled_bytes(idx_type_);
  auto cp = [&](void* base, size_t bytes) {  // (bytes: one page's)
    char* b = static_cast<char*>(base);
    Q27_CUDA(cudaMemcpyAsync(b + dst * bytes, b + src * bytes, bytes, cudaMemcpyDeviceToDevice, s_));
  };
  auto layer = [&](State& S) {
    cp(S.kc, P * kb);
    cp(S.vc, P * vb);
    cp(S.idx_raw, P * rb);
    cp(S.idx_pooled, P / M::kGroup * pb);
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) layer(st_[i]);
  if (mtp_) layer(mtp_st_);
}

void Qwen4Model::page_xfer(int p, char* host, bool to_host) {
  constexpr size_t P = qw4::kPageTokens;
  const size_t kb = M::kKvHeads * kv_row_bytes<M>(kv_type_, true), vb = M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
               rb = M::kIdxDim * qw4::idx_raw_bytes(idx_type_), pb = M::kIdxDim * qw4::idx_pooled_bytes(idx_type_);
  size_t off = 0;
  auto cp = [&](void* base, size_t bytes) {  // (bytes: one page's)
    char* d = static_cast<char*>(base) + size_t(p) * bytes;
    if (to_host)
      Q27_CUDA(cudaMemcpyAsync(host + off, d, bytes, cudaMemcpyDeviceToHost, s_));
    else
      Q27_CUDA(cudaMemcpyAsync(d, host + off, bytes, cudaMemcpyHostToDevice, s_));
    off += bytes;
  };
  auto layer = [&](State& S) {
    cp(S.kc, P * kb);
    cp(S.vc, P * vb);
    cp(S.idx_raw, P * rb);
    cp(S.idx_pooled, P / M::kGroup * pb);
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) layer(st_[i]);
  if (mtp_) layer(mtp_st_);
  Q27_CHECK(off == kvh_page_bytes_, "qwen4: KV page bytes");
}

bool Qwen4Model::kvh_take(int n, std::vector<int>& out) {
  while (int(kvh_free_.size()) < n) {
    const size_t chunk = size_t(kKvhChunk) * kvh_page_bytes_;
    if ((kvh_chunks_.size() + 1) * chunk > kvh_budget_) return false;
    host_ram_check(chunk, "QJET_KV_RAM_GIB");
    char* m = nullptr;
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&m), chunk, cudaHostAllocDefault));
    const int base = int(kvh_chunks_.size()) * kKvhChunk;
    kvh_chunks_.push_back(m);
    for (int i = kKvhChunk - 1; i >= 0; i--) kvh_free_.push_back(base + i);
  }
  out.assign(kvh_free_.end() - n, kvh_free_.end());
  kvh_free_.resize(kvh_free_.size() - size_t(n));
  return true;
}

void Qwen4Model::ensure_pages(int end) {
  const int n = (std::min(end + 2 * kSpecMax, max_tokens_) + qw4::kPageTokens - 1) / qw4::kPageTokens;
  const int n0 = int(pt_.size());
  if (n <= n0) return;
  while (int(free_pages_.size()) < n - n0)
    if (!kv_more()) throw KvFull("qwen4: the KV pool is out of pages");
  for (int i = n0; i < n; i++) pt_.push_back(page_alloc());
  // (only entries past the ones queued copies read: a copy still in flight sees its own range unchanged)
  memcpy(pt_host_ + n0, pt_.data() + n0, size_t(n - n0) * sizeof(int));
  Q27_CUDA(cudaMemcpyAsync(pt_d_ + n0, pt_host_ + n0, size_t(n - n0) * sizeof(int), cudaMemcpyHostToDevice, s_));
}

void Qwen4Model::release_pages() {
  for (auto it = pt_.rbegin(); it != pt_.rend(); ++it) page_unref(*it);
  pt_.clear();
}

void Qwen4Model::route_stats_dump() {
  if (!rstat_) return;
  Q27_CUDA(cudaStreamSynchronize(s_));
  const size_t nc = size_t(2) * M::kLayers * M::kExperts, nu = size_t(M::kLayers) * (kMaxBatchRows + 1) * 2;
  std::vector<uint32_t> c(nc);
  std::vector<unsigned long long> u(nu);
  Q27_CUDA(cudaMemcpy(c.data(), rstat_, nc * 4, cudaMemcpyDeviceToHost));
  Q27_CUDA(cudaMemcpy(u.data(), runi_, nu * 8, cudaMemcpyDeviceToHost));
  if (std::all_of(c.begin(), c.end(), [](uint32_t v) { return v == 0; })) return;
  if (!ex_orig_.empty()) {  // (counted by the new numbers: back to the original ones)
    std::vector<uint32_t> o(c.size());
    for (size_t k = 0; k < c.size(); k++) {
      const size_t li = k / M::kExperts % M::kLayers;
      o[(k / M::kExperts) * M::kExperts + size_t(ex_orig_[li * M::kExperts + k % M::kExperts])] = c[k];
    }
    c.swap(o);
  }
  std::ofstream o(rstat_path_, std::ios::app);
  o << "{\"counts\":[";
  for (size_t i = 0; i < nc; i++) o << (i ? "," : "") << c[i];
  o << "],\"union\":[";
  for (size_t i = 0; i < nu; i++) o << (i ? "," : "") << u[i];
  o << "]}\n";
  Q27_CUDA(cudaMemset(rstat_, 0, nc * 4));
  Q27_CUDA(cudaMemset(runi_, 0, nu * 8));
}

void Qwen4Model::reset() {
  Q27_CUDA(cudaStreamSynchronize(s_));  // (the work using the pages and pt_host_ done)
  route_stats_dump();
  release_pages();
  kv_shrink();
  plan_.clear();  // (the checkpoints a prefill planned are its own)
  pos_ = 0, pending_ = 0, mtp_rows_ = 0, spec_k_ = 0;
  mtp_keep_ = true;
  hist_.clear();
  mm_clear();
  const int c = par_;
  Q27_CUDA(cudaMemsetAsync(conv_all_[c], 0, M::kGdnLayers * kConvSt * 4, s_));
  Q27_CUDA(cudaMemsetAsync(ssm_all_[c], 0, M::kGdnLayers * kSsmSt * 4, s_));
  Q27_CUDA(cudaMemsetAsync(ple_hist_[c], 0, size_t(kHD) * M::kPleHist * 4, s_));
  const int32_t eos[2] = {M::kPleEos, M::kPleEos};
  Q27_CUDA(cudaMemcpyAsync(ple_prev_[c], eos, 8, cudaMemcpyHostToDevice, s_));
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
  up_mix(up, norm, T);  // (xq_: x_, the sub-layer's input)
}

// x_ = hc_mix(h_, up(silu(lo_ / kHc))) and x_ as q8_1 in xq_ / xds_. More than 64 tokens with a Q8_0 up: one kernel
// (the gate stays on chip; its inputs in xq_'s rows past chunk_ * kD, which the outputs do not reach); else gemm_gg and
// mix_quant. The same values either way.
void Qwen4Model::up_mix(const LinearGg& up, const float* norm, int T) {
  if (T > 64 && up.type == GgType::kQ8_0 && up.in == M::kHcRank && up.out == kHD && !up.vtiled) {
    int8_t* aq = xq_ + size_t(chunk_) * kD;
    float2* ads = xds_ + size_t(chunk_) * kD / 32;
    qw4::act_quant(lo_, M::kHcDownPad, T, aq, ads, s_);
    qw4::hc_up_mix(aq, ads, up.w, h_, rinv_, norm, T, x_, xq_, xds_, s_);
    return;
  }
  qw4::act_quant(lo_, M::kHcDownPad, T, xq_, xds_, s_);
  mm(up, T, gate8_);
  qw4::mix_quant(h_, rinv_, norm, gate8_, T, x_, xq_, xds_, s_);
}

// The PLE rows (from the n-gram table in host memory, over PCIe) on the side stream from the start of the forward.
// QWEN4_PLE_IO=ssd: on a stream of their own (sp_), since a host node reads them from the file and s2_'s other work
// (layer 0's shared expert) must not wait behind it.
void Qwen4Model::ple_fetch(int T) {
  cudaStream_t sp = s2_;
  if (ple_io_) {
    sp = sp_;
    Q27_CUDA(cudaEventRecord(ev_pfork_, s_));
    Q27_CUDA(cudaStreamWaitEvent(sp, ev_pfork_, 0));
  } else {
    fork();
  }
  if (lanes_on_)  // (each lane from its own last two ids; the updated ones are not kept: commit replays them)
    each_lane([&](int, int r0, int k) {
      qw4::ple_rows(ids_d_ + r0, k, ple_prev_[par_], ple_prev_[1 - par_], ple_ids_, prow_ + r0 * M::kPleHeads, sp);
    });
  else
    qw4::ple_rows(ids_d_, T, ple_prev_[par_], ple_prev_[spec_ ? 1 - par_ : par_], ple_ids_, prow_, sp);
  const int n = T * M::kPleHeads;
  if (ple_io_) {  // (the rows from the file: ple_exchange waits for PleIo's thread; graphs keep it)
    qw4::ple_exchange(prow_, n, ple_io_->rows_dev(), ple_io_->ctl_dev(), ple_io_->ctl_dev() + 32, ple_seq_d_, sp);
    qw4::iq4nl_rows(table_, table_row_bytes_, iota_d_, n, M::kPleHeadDim, pemb_, sp);
    return;
  }
  qw4::iq4nl_rows(table_, table_row_bytes_, prow_, n, M::kPleHeadDim, pemb_, sp);
}

// QWEN4_PLE_IO=ssd: the prompt about to run, for reading its rows ahead (the two tokens before it from hist_).
void Qwen4Model::ple_hint(const int32_t* ids, int n) {
  if (!ple_io_ || n <= 1) return;
  const size_t h = hist_.size();
  const int32_t prev[2] = {h >= 2 ? hist_[h - 2] : -1, h >= 1 ? hist_[h - 1] : -1};
  ple_io_->hint(ids, n, prev);
}

void Qwen4Model::ple(const Layer& L, int T) {
  if (ple_io_) {  // (ple_fetch)
    Q27_CUDA(cudaEventRecord(ev_pjoin_, sp_));
    Q27_CUDA(cudaStreamWaitEvent(s_, ev_pjoin_, 0));
  } else {
    join();  // (ple_fetch)
  }
  // (a batched verify: gemv, every row as a single step's)
  if (T > kTcRows && !lanes_on_) {  // (prefill: x as BF16 on tensor cores)
    qw4::to_bf16(pemb_, kD, T, kD, xbf_, s_);
    gemm_bf16(T, kHD, kD, xbf_, L.ple_key, 1.f, nullptr, 0.f, pkey_, s_);
    gemm_bf16(T, kD, kD, xbf_, L.ple_value, 1.f, nullptr, 0.f, pval_, s_);
  } else {
    qw4::linear_bf16w(pemb_, kD, L.ple_key, T, kHD, kD, pkey_, lin_ws_[0], lin_ws_bytes_, s_, lanes_on_);
    qw4::linear_bf16w(pemb_, kD, L.ple_value, T, kD, kD, pval_, lin_ws_[0], lin_ws_bytes_, s_, lanes_on_);
  }
  float* keyn = xn_;
  float* query = conv_;
  qw4::rms_rows(pkey_, kD, T * M::kHc, kD, L.ple_nk, M::kHc, M::kEps, keyn, s_);
  qw4::rms_rows(h_, kD, T * M::kHc, kD, L.ple_nq, M::kHc, M::kEps, query, s_);
  qw4::ple_score(keyn, query, T, pscore_, s_);
  float* gated = gate8_;
  qw4::ple_gate(pval_, pscore_, T, gated, s_);
  float* normed = pkey_;  // (a verify's commit reads it)
  qw4::rms_rows(gated, kD, T * M::kHc, kD, L.ple_nc, M::kHc, M::kEps, normed, s_);
  if (lanes_on_) {
    qw4::PleLanes pl{};
    int max_k = 0;
    each_lane([&](int z, int r0, int k) {
      pl.n = z + 1;
      pl.r0[z] = r0;
      pl.k[z] = k;
      pl.hist[z] = ple_hist_[par_];
      max_k = std::max(max_k, k);
    });
    qw4::ple_out_lanes(h_, gated, normed, pl, L.ple_conv, max_k, s_);
  } else
    qw4::ple_out(h_, gated, normed, ple_hist_[par_], ple_hist_[spec_ ? 1 - par_ : par_], L.ple_conv, T, s_);
}

void Qwen4Model::gdn(int i, int T) {
  const Layer& L = layers_[i];
  State& S = st_[i];
  mm(L.qkvzba, T, qkvz_);
  const int gi = S.gi, c = par_;
  // the inputs kept per layer for the commit's replay (rows r0 ..), the states into the other copy
  auto keep = [&](int r0, int k) {
    const size_t V = size_t(vrows_), r = size_t(r0);
    float *q = vq_ + (gi * V + r) * M::kKHeads * M::kKDim, *kk = vk_ + (gi * V + r) * M::kKHeads * M::kKDim,
          *v = vv_ + (gi * V + r) * M::kVHeads * M::kVDim, *g = vg_ + (gi * V + r) * M::kVHeads,
          *b = vb_ + (gi * V + r) * M::kVHeads;
    qw4::gdn_prep(qkvz_ + r * kGdnIn, kGdnIn, conv_st(gi, c), conv_st(gi, 1 - c), vraw_ + (gi * V + r) * M::kConvDim,
                  L.conv_w, qkvz_ + r * kGdnIn + kQkvz, kGdnIn, L.ssm_a, L.dt, k, q, kk, v, g, b, s_);
    gdn_recurrent_to<M>(q, kk, v, g, b, k, 0, ssm_st(gi, c), lanes_on_ ? nullptr : ssm_st(gi, 1 - c), 0, 1,
                        go_ + r * M::kVHeads * M::kVDim, s_);
  };
  if (lanes_on_) {  // (each lane on its own state, not updated: commit replays into it; the other copy a scratch)
    qw4::GdnLanes gl{};
    each_lane([&](int z, int r0, int k) {
      gl.n = z + 1, gl.r0[z] = r0, gl.k[z] = k;
      gl.conv[z] = conv_st(gi, c), gl.conv_out[z] = conv_st(gi, 1 - c), gl.ssm[z] = ssm_st(gi, c);
    });
    const size_t V = size_t(vrows_);
    float *q = vq_ + gi * V * M::kKHeads * M::kKDim, *kk = vk_ + gi * V * M::kKHeads * M::kKDim,
          *v = vv_ + gi * V * M::kVHeads * M::kVDim, *g = vg_ + gi * V * M::kVHeads, *b = vb_ + gi * V * M::kVHeads;
    qw4::gdn_prep_lanes(qkvz_, kGdnIn, gl, vraw_ + gi * V * M::kConvDim, L.conv_w, qkvz_ + kQkvz, kGdnIn, L.ssm_a,
                        L.dt, q, kk, v, g, b, s_);
    qw4::gdn_recurrent_lanes(q, kk, v, g, b, gl, go_, s_);
  } else if (spec_) {
    keep(0, T);
  } else if (T <= 4) {
    qw4::gdn_prep(qkvz_, kGdnIn, conv_st(gi, c), conv_st(gi, c), nullptr, L.conv_w, qkvz_ + kQkvz, kGdnIn, L.ssm_a,
                  L.dt, T, gq_, gk_, gv_, gg_, gbeta_, s_);
    gdn_recurrent<M>(gq_, gk_, gv_, gg_, gbeta_, T, ssm_st(gi, c), go_, s_);
  } else {
    qw4::gdn_conv_split(qkvz_, kGdnIn, conv_st(gi, c), L.conv_w, qkvz_ + kQkvz, kGdnIn, L.ssm_a, L.dt, T, gq_, gk_,
                        gv_, gg_, gbeta_, s_);
    gdn_chunked<M>(gq_, gk_, gv_, gg_, gbeta_, T, pos_, ssm_st(gi, c), go_, chunk_ws_, s_);
  }
  qw4::gdn_out_norm(go_, qkvz_ + M::kConvDim, kGdnIn, L.ssm_norm, T, M::kEps, xq_, xds_, s_);
  mm(L.ssm_out, T, y_);
}

void Qwen4Model::qsa(const Layer& L, State& S, const int* pos, int T) {
  constexpr int HD = M::kHeadDim, IQ = M::kIdxHeads * M::kIdxDim;
  // The rows: this sequence's, or a batched verify's lanes, each at its position, on its pages, with its M-RoPE
  // (images).
  qw4::Rows R;
  if (lanes_on_)
    each_lane([&](int z, int r0, int k) {
      R.n = z + 1, R.r0[z] = r0, R.k[z] = k, R.pos[z] = pos_d_, R.pt[z] = pt_d_;
      R.mr[z] = vision_ ? mrope() : qw4::Mrope{};
    });
  else
    R = qw4::Rows::one(T, pos, pt_d_, vision_ ? mrope() : qw4::Mrope{});
  // The indexer and the selection on the side stream, beside the q / k / v GEMM.
  const bool select_all = lanes_on_ && lanes_select_all_;
  fork();
  qw4::linear_bf16w(x_, kD, L.idx_k, T, M::kIdxDim, kD, idxk_, lin_ws_[1], lin_ws_bytes_, s2_, lanes_on_);
  if (!select_all)
    qw4::linear_bf16w(x_, kD, L.idx_q, T, IQ, kD, idxq_, lin_ws_[1], lin_ws_bytes_, s2_, lanes_on_);
  // Keep the index keys for later steps, including steps past the selection budget.
  qw4::idx_store(idxk_, R, S.idx_raw, L.idx_k_norm, M::kEps, S.idx_pooled, idx_type_, s2_);
  if (!select_all) {
    qw4::norm_rope(idxq_, IQ, M::kIdxDim, M::kIdxHeads, M::kIdxDim, L.idx_q_norm, R, M::kEps, idxqn_, s2_);
    qw4::qsa_select(idxqn_, S.idx_pooled, idx_type_, R, max_tokens_, sel_, nsel_, sel_ws_, s2_);
  }
  mm(L.qkv, T, qg_);  // q | gate, k, v
  qw4::norm_rope(qg_, kQkv, 2 * HD, M::kHeads, HD, L.q_norm, R, M::kEps, qn_, s_);
  qw4::norm_rope(qg_ + kQg, kQkv, HD, M::kKvHeads, HD, L.k_norm, R, M::kEps, kn_, s_);
  qw4::kv_store(kn_, qg_ + kQg + kKv, kQkv, R, S.kc, S.vc, kv_type_, s_);
  join();
  // (no staging while lanes_on_, kvs_prepare: select_all never meets the host pages' staging)
  if (stage_on_) kvs_copy(S, T), R.pt[0] = pt_stage_d_;  // (the selection read the pooled keys: in VRAM)
  qw4::qsa_attention(qn_, qg_, kQkv, S.kc, S.vc, kv_type_, select_all ? nullptr : sel_, select_all ? nullptr : nsel_,
                     R, xq_, xds_, attn_ws_, s_);
  mm(L.o, T, y_);
}

void Qwen4Model::moe(const Layer& L, int T, int layer) {
  constexpr int E = M::kExpertsUsed, I = M::kExpertInter;
  const bool vec = T <= moe_vec_max_ && L.gate_e.type == L.up_e.type;
  if (vec) {  // the shared expert on the side stream, as one expert of gg_moe_* (id 0 for every token)
    fork();
    const uint8_t* up = L.sh_gu.w + gg_tiled_bytes(L.sh_gu.type, M::kSharedInter, kD);
    // Many rows (batched steps): tiles of rows decode each weight chunk once for the tile (the same per-row
    // arithmetic as gg_moe_gate_up / gg_moe_down; QWEN4_SH_GRP_MIN, 0 = never).
    static const int sh_grp_min = [] {
      if (const char* e = getenv("QWEN4_SH_GRP_MIN"); e && *e) return atoi(e);
      return 8;
    }();
    if (sh_grp_min > 0 && T >= sh_grp_min && T <= kMaxBatchRows) {
      const int4* tiles = sh_tiles_ + sh_toff_[T];
      gg_moe_grouped_vec_gate_up(L.sh_gu.type, T, 1, M::kSharedInter, kD, xq_, xds_, sh_map_, tiles, L.sh_gu.w, up,
                                 shq_, shds_, s2_);
      gg_moe_grouped_vec_down(L.sh_down.type, T, 1, kD, M::kSharedInter, shq_, shds_, tiles, L.sh_down.w, sh_, s2_);
    } else {
      gg_moe_gate_up(L.sh_gu.type, T, 1, M::kSharedInter, kD, xq_, xds_, zeros_, L.sh_gu.w, up, shq_, shds_, s2_);
      gg_moe_down(L.sh_down.type, T, kD, M::kSharedInter, shq_, shds_, zeros_, L.sh_down.w, sh_, s2_);
    }
  }
  // router | shared gate (a batched verify: gemv, every row as a single step's)
  if (T > kTcRows && !lanes_on_) {  // (prefill: x as BF16 on tensor cores)
    qw4::to_bf16(x_, kD, T, kD, xbf_, s_);
    gemm_bf16(T, kRouterPad, kD, xbf_, L.router, 1.f, nullptr, 0.f, rtmp_, s_);
    Q27_CUDA(cudaMemcpy2DAsync(rlog_, kRouter * 4, rtmp_, kRouterPad * 4, kRouter * 4, T, cudaMemcpyDeviceToDevice, s_));
  } else {
    qw4::linear_bf16w(x_, kD, L.router, T, kRouter, kD, rlog_, lin_ws_[0], lin_ws_bytes_, s_, lanes_on_);
  }
  qw4::moe_route(rlog_, kRouter, T, eids_, ew_, s_,
                 !ex_perm_d_.empty() && layer >= 0 && layer < M::kLayers ? ex_perm_d_[size_t(layer)] : nullptr);
  if (ex_cnt_ && ex_nram_ && layer >= 0 && L.etab && T <= moe_vec_max_)  // (graphs_drop when ex_nram_ turns 0 or not)
    qw4::moe_count(eids_, T * E, ex_cnt_ + size_t(layer) * M::kExperts, nullptr, s_);
  if (rstat_ && layer >= 0) {
    const int pre = T > moe_vec_max_ ? 1 : 0;
    qw4::moe_count(eids_, T * E, rstat_ + (size_t(pre) * M::kLayers + layer) * M::kExperts,
                   runi_ + (size_t(layer) * (kMaxBatchRows + 1) + (pre ? 0 : std::min(T, kMaxBatchRows))) * 2, s_);
  }
  if (!vec) {
    mm(L.sh_gu, T, shg_);
    silu_mul_quant_q8_1(shg_, shg_ + M::kSharedInter, 2 * M::kSharedInter, T, M::kSharedInter, ehq_, ehds_, s_);
    mm(L.sh_down, ehq_, ehds_, T, sh_);
  }
  const int A = T * E;
  // (the experts' placement, or null; ex_home_: only while some of the layer's matrices are lent)
  const uint8_t* const* tg = ex_home_ && layer >= 0 && layer < M::kLayers && !ex_ltab_[layer] ? nullptr : L.etab;
  const uint8_t* const* tu = tg ? tg + M::kExperts : nullptr;
  const uint8_t* const* td = tg ? tg + 2 * M::kExperts : nullptr;
  if (vec) {  // few tokens: the experts read on the device
    static const int grp_min = [] {
      if (const char* e = getenv("QWEN4_MOE_GRP_MIN"); e && *e) return atoi(e);
      return 16;
    }();
    if (T >= grp_min) {
      const int tiles = gg_moe_vec_tiles(A, M::kExperts);
      qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_vec_tile_rows(), tiles, eslot_, emap_, etiles_, s_);
      gg_moe_grouped_vec_gate_up(L.gate_e.type, A, M::kExperts, I, kD, xq_, xds_, emap_, etiles_, L.gate_e.w, L.up_e.w,
                                 ehq_, ehds_, s_, tg, tu);
      gg_moe_grouped_vec_down(L.down_e.type, A, M::kExperts, kD, I, ehq_, ehds_, etiles_, L.down_e.w, ey_, s_, td);
      join();
      moe_out(eslot_, T);
      return;
    }
    gg_moe_gate_up(L.gate_e.type, A, E, I, kD, xq_, xds_, eids_, L.gate_e.w, L.up_e.w, ehq_, ehds_, s_, tg, tu);
    gg_moe_down(L.down_e.type, A, kD, I, ehq_, ehds_, eids_, L.down_e.w, ey_, s_, td);
    join();
    moe_out(nullptr, T);
    return;
  }
  // Routed experts, many tokens: the assignments grouped by expert on the device, one grouped GEMM per projection.
  // (Experts in RAM: staged into VRAM ahead, ex_stage_issue.)
  const int sk = ex_stage_on_ && !ex_stage_lent_ && T >= ex_stage_min_ && layer >= 0 && L.etab ? ex_k_[layer] : -1;
  if (sk >= 0) {
    if (ex_staged_ < sk) ex_stage_issue(sk);  // (the chunk's first such layer: not ahead)
    Q27_CUDA(cudaStreamWaitEvent(s_, ev_copied_[sk % 2], 0));
    tg = ex_ptab_[layer], tu = tg + M::kExperts, td = tg + 2 * M::kExperts;
  }
  const int tiles = gg_moe_tiles(A, M::kExperts);
  qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_tile_rows(), tiles, eslot_, emap_, etiles_, s_);
  qw4::gather_q8_1(xq_, xds_, emap_, A, kD, exq_, exds_, s_);
  gg_moe_grouped(L.gate_e.type, A, M::kExperts, I, kD, exq_, exds_, etiles_, L.gate_e.w, eg_, s_, tg);
  gg_moe_grouped(L.up_e.type, A, M::kExperts, I, kD, exq_, exds_, etiles_, L.up_e.w, eu_, s_, tu);
  silu_mul_quant_q8_1(eg_, eu_, I, A, I, ehq_, ehds_, s_);
  gg_moe_grouped(L.down_e.type, A, M::kExperts, kD, I, ehq_, ehds_, etiles_, L.down_e.w, ey_, s_, td);
  if (sk >= 0) {
    Q27_CUDA(cudaEventRecord(ev_used_[sk % 2], s_));
    if (sk + 1 < int(ex_order_.size())) ex_stage_issue(sk + 1);  // (the next layer's copy beside this one's rest)
    else ex_staged_ = -1;                                         // (the next chunk starts over)
  }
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
  drop_pending();
  if (pos_ + T > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  ensure_pages(pos_ + T);
  kvs_prepare(T);
  if (mtp_) mtp_flush(ids[0] >= M::kVocab && !mm_spans_.empty() ? kImagePad : ids[0]);
  mm_chunk_ = upload_ids(ids, T);  // (ids_d_; image rows: the image pad, their table rows in mm_ids_d_)
  run(T);
  mm_chunk_ = false, stage_on_ = false;
  if (mtp_ && stop_ < 0) {  // the chunk's rows wait for the MTP (their last token: the next call's first)
    Q27_CUDA(cudaMemcpyAsync(mtp_hin_, h_, size_t(T) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
    if (T > 1) Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + 1, size_t(T - 1) * 4, cudaMemcpyDeviceToDevice, s_));
    mtp_cell_ = pos_, mtp_rows_ = T;
  }
  if (dflash_ && stop_ < 0) df_ctx(std::min(T, df_rows_));
  if (stop_ < 0) hist_.insert(hist_.end(), ids, ids + T);
  pos_ += T;
}

void Qwen4Model::run(int T) {
  qw4::iq4nl_rows(embed_, embed_row_bytes_, ids_d_, T, kD, x_, s_);
  if (mm_chunk_) qw4::mm_rows(mm_, mm_ids_d_, T, M::kVocab, kD, x_, s_);
  qw4::hc_repeat(x_, T, h_, s_);
  ple_fetch(T);
  auto next_attn = [](int i) {
    while (i < M::kLayers && !M::is_attn(i)) i++;
    return i;
  };
  if (stage_on_ && next_attn(0) < M::kLayers) kvs_prefetch(st_[next_attn(0)]);
  // The residual updates are fused with the next read's RMSNorm (combine_*rms_quant) except before the PLE layer.
  bool normed = false;
  for (int i = 0; i < M::kLayers; i++) {
    const Layer& L = layers_[i];
    if (i == M::kPleLayer) ple(L, T);
    hc_pre(L, true, T, normed);
    if (dflash_ && stop_ < 0 && df_tap_[i] >= 0) df_tap(i, T);
    if (M::is_attn(i)) {
      qsa(L, st_[i], pos_d_, T);
      if (stage_on_ && next_attn(i + 1) < M::kLayers) kvs_prefetch(st_[next_attn(i + 1)]);
    } else {
      gdn(i, T);
    }
    qw4::combine_rms_quant(h_, y_, lo_, M::kHcDownPad, T, L.hc_ffn_norm, M::kEps, rinv_, xq_, xds_, s_);
    hc_pre(L, false, T, true);
    next_norm_ = i + 1 == M::kPleLayer ? nullptr : i + 1 < M::kLayers ? layers_[i + 1].hc_attn_norm : out_norm_;
    moe(L, T, i);  // (combined into h_, and rms_quant with next_norm_)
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
  if (lanes_on_)
    each_lane([&](int, int, int k) { qw4::add_pos(pos_d_, k, s_); });
  else
    qw4::add_pos(pos_d_, T, s_);
}

// One token through a CUDA graph per k (captured after the first eager step with that k): the token from the pinned
// h_io_, the forward, the lm_head and the top-k; the launches do not depend on the position (pos_d_).
void Qwen4Model::decode_body(int k) {
  Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, 4, cudaMemcpyHostToDevice, s_));
  run(1);  // (leaves x_ in xq_ as q8_1)
  mm(lm_head_, 1, logits_);
  if (dflash_) df_ctx(1);
  if (k == 1)
    qw4::top1_logsoftmax(logits_, M::kVocab, top_i_, top_l_, attn_ws_, s_);
  else
    logsoftmax_topk(logits_, 1, M::kVocab, k, top_i_, top_l_, s_);
}

bool Qwen4Model::graphs_off() const {
  static const bool off = [] {
    const char* e = getenv("QWEN4_NO_GRAPH");
    return e && *e && *e != '0';
  }();
  return off;
}

bool Qwen4Model::decode_graph(int32_t id, int k, int32_t* ti, float* tl) {
  if (graphs_off()) return false;
  const int key = k * 2 + par_;  // (the graph holds the state copy's pointers)
  auto it = graphs_.find(key);
  if (it == graphs_.end()) {
    graphs_[key] = nullptr;  // eager this time (lazy initialisations outside the capture), captured next time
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
  int32_t* oi = io_ti();
  float* ol = io_tl();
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
  drop_pending();
  if (n == 1) {
    Q27_CHECK(ids[0] >= 0 && ids[0] < M::kVocab, "forward: token id out of range");
    if (pos_ + 1 > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    ensure_pages(pos_ + 1);
    if (mtp_) mtp_flush(ids[0]);  // (this step's cell stays unfilled)
    ex_adapt();
    int32_t ti[64];
    float tl[64];
    if (decode_graph(ids[0], k, ti, tl)) {
      hist_.push_back(ids[0]);
      sink(pos_++, ti, tl);
      return;
    }
  }
  std::vector<int32_t> ti(size_t(kLogitRows) * k);
  std::vector<float> tl(size_t(kLogitRows) * k);
  ple_hint(ids, n);
  for (int c0 = 0, T; c0 < n; c0 += T) {
    const int p0 = pos_;
    T = prefill_cut(std::min(chunk_, n - c0), n - c0 <= chunk_);
    forward(ids + c0, T);  // (leaves x_ in xq_ as q8_1)
    if (last_only && c0 + T < n) {
      prefill_done();
      continue;
    }
    for (int r0 = last_only ? T - 1 : 0; r0 < T; r0 += kLogitRows) {
      const int R = std::min(kLogitRows, T - r0);
      mm(lm_head_, xq_ + size_t(r0) * kD, xds_ + size_t(r0) * kD / 32, R, logits_);
      logsoftmax_topk(logits_, R, M::kVocab, k, top_i_, top_l_, s_);
      Q27_CUDA(cudaMemcpyAsync(ti.data(), top_i_, size_t(R) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(tl.data(), top_l_, size_t(R) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaStreamSynchronize(s_));
      for (int r = 0; r < R; r++) sink(p0 + r0 + r, ti.data() + size_t(r) * k, tl.data() + size_t(r) * k);
    }
    if (c0 + T < n) prefill_done();
  }
}

int Qwen4Model::prefill(const int32_t* ids, int n, int budget) {
  drop_pending();
  int done = 0;
  ple_hint(ids, n);
  while (n - done > chunk_ && done < budget) {  // (ending at the checkpoints the prefill plans)
    const int T = prefill_cut(chunk_, false);
    forward(ids + done, T);
    prefill_done();
    done += T;
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  return done;
}

void Qwen4Model::graph_run(std::map<int64_t, cudaGraphExec_t>& m, int64_t key, const std::function<void()>& body) {
  if (graphs_off()) return body();
  key += gtag_;  // (a bound lane's pointers)
  auto it = m.find(key);
  if (it == m.end()) {
    m[key] = nullptr;  // eager the first time (lazy initialisations outside the capture), captured the next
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

// ---------------------------------------------------------------- speculative verify

void Qwen4Model::drop_pending() {
  lanes_drafted_ = false;  // (any other call drops the lanes spec_draft_lanes drafted)
  if (!pending_) return;
  if (spec_k_ && smp_dev()) {  // (its counted tokens, its uniforms: the step runs again as it would have)
    if (penalized()) qw4::chain_count(counts_d_, spec_out_d_, -1, s_);
    spec_ctr_--;
  }
  // (an MTP-drafted step: its kept rows back, so the step drafts again as it would have; the draft rewrites the same
  // MTP cells. Without them the next step would run undrafted: the same tokens greedy, other ones sampled.)
  if (spec_k_ && spec_src_ == kMtp) mtp_rows_ = mtp_draft_rows_;
  pending_ = 0, spec_k_ = 0;  // (a spec step launched ahead goes with it)
  Q27_CUDA(cudaMemcpyAsync(pos_d_, &pos_, sizeof(int), cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pos_ is pageable: copied before the call returns)
}

// The k tokens from h_io_ through the forward with spec_ (the states into copy 1 - par_), the lm_head over the k
// rows and their top-k into top_i_ / top_l_.
void Qwen4Model::verify_body(int k, int topk, int src, int sk) {
  if (src == 0) {
    Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, size_t(k) * 4, cudaMemcpyHostToDevice, s_));
  } else {
    Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, 4, cudaMemcpyHostToDevice, s_));
    if (k > 1)
      Q27_CUDA(cudaMemcpyAsync(ids_d_ + 1, src == 1 ? mtp_out_d_ : df_out_, size_t(k - 1) * 4,
                               cudaMemcpyDeviceToDevice, s_));
  }
  spec_ = true;
  run(k);  // (leaves x_ in xq_ as q8_1)
  spec_ = false;
  if (mtp_) Q27_CUDA(cudaMemcpyAsync(mtp_hv_, h_, size_t(k) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
  mm(lm_head_, k, logits_);
  if (sk == kNoTop) return;  // (the sampler's kernels follow: sample_launch)
  if (sk > 0)
    topk_rows(logits_, k, M::kVocab, sk, top_l_, top_i_, s_);
  else if (k == 1 && topk == 1)
    qw4::top1_logsoftmax(logits_, M::kVocab, top_i_, top_l_, attn_ws_, s_);
  else
    logsoftmax_topk(logits_, k, M::kVocab, topk, top_i_, top_l_, s_);
}

// ids: the k tokens (src 0), or null with the first token in h_io_[0] and the drafts on the device (src 1 / 2).
void Qwen4Model::verify_launch(const int32_t* ids, int k, int topk, int src, int sk) {
  Q27_CHECK(k >= 1 && k <= kSpecMax && k <= chunk_, "verify: 1..kSpecMax tokens (and at most prefill_chunk)");
  Q27_CHECK(topk >= 1 && topk <= 64, "verify: topk 1..64");
  drop_pending();
  if (pos_ + k > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  ensure_pages(pos_ + k);
  if (src == 0) {
    for (int t = 0; t < k; t++) Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "verify: token id out of range");
    if (mtp_) mtp_flush(ids[0]);
    memcpy(h_io_, ids, size_t(k) * 4);
  } else if (mtp_) {
    mtp_flush(h_io_[0]);  // (none kept when the MTP drafted this block or spec steps use DFlash 2)
  }
  graph_run(vgraphs_, (((sk * 17 + k) * 65 + topk) * 3 + src) * 2 + par_, [&] { verify_body(k, topk, src, sk); });
  pend_src_ = src;
  if (!sk) {
    Q27_CUDA(cudaMemcpyAsync(io_ti(), top_i_, size_t(k) * topk * 4, cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaMemcpyAsync(io_tl(), top_l_, size_t(k) * topk * 4, cudaMemcpyDeviceToHost, s_));
  }
  pending_ = k;  // (pos_d_ is pos_ + k now)
}

void Qwen4Model::verify(const int32_t* ids, int k, int topk, int32_t* out_ids, float* out_logp) {
  verify_launch(ids, k, topk, 0);
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(out_ids, io_ti(), size_t(k) * topk * 4);
  memcpy(out_logp, io_tl(), size_t(k) * topk * 4);
}

// Copy 1 - par_ <- copy par_ after the first n verified tokens (their kept GDN inputs, conv inputs, PLE ids and
// normed rows); the position from io_cpos().
void Qwen4Model::commit_body(int n) {
  const int c = par_;
  const int GL = M::kGdnLayers, V = vrows_;
  Q27_CUDA(cudaMemcpyAsync(pos_d_, io_cpos(), sizeof(int), cudaMemcpyHostToDevice, s_));
  qw4::gdn_conv_commit(vraw_, V, n, conv_all_[c], conv_all_[1 - c], GL, s_);
  gdn_recurrent_to<M>(vq_, vk_, vv_, vg_, vb_, n, V, ssm_all_[c], ssm_all_[1 - c], int64_t(kSsmSt), GL, nullptr, s_);
  qw4::ple_commit(ids_d_, n, ple_prev_[c], ple_prev_[1 - c], pkey_, ple_hist_[c], ple_hist_[1 - c], s_);
}

void Qwen4Model::commit(int n) {
  Q27_CHECK(pending_ > 0 && n >= 0 && n <= pending_, "commit: n 0..k of the last verify");
  const int k = pending_;
  if (n == 0) {
    drop_pending();
    return;
  }
  pending_ = 0;
  // (the block's tokens: h_io_[0], then h_io_ (src 0) or the drafts copied to io_drafts() (a spec step's))
  hist_.push_back(h_io_[0]);
  const int32_t* rest = pend_src_ == 0 ? h_io_ + 1 : io_drafts();
  hist_.insert(hist_.end(), rest, rest + n - 1);
  if (n < k) {
    *io_cpos() = pos_ + n;
    graph_run(cgraphs_, n * 2 + par_, [&] { commit_body(n); });
  }
  // (n == k: copy 1 - par_ already holds the states after the k tokens, pos_d_ is pos_ + k)
  if (dflash_) graph_run(dgraphs_, n, [&] { df_ctx(n); });
  if (mtp_ && mtp_keep_) {  // the n rows wait for mtp_draft (tokens: the verified ones after them, then the next)
    Q27_CUDA(cudaMemcpyAsync(mtp_hin_, mtp_hv_, size_t(n) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
    if (n > 1) Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + 1, size_t(n - 1) * 4, cudaMemcpyDeviceToDevice, s_));
    mtp_cell_ = pos_, mtp_rows_ = n;
  }
  par_ ^= 1;
  pos_ += n;
}

// ---------------------------------------------------------------- MTP

void Qwen4Model::mtp_run(const float* hin, const int32_t* ids, int T, int row) {
  // input: h[t][s] = We enorm(embed(ids[t])) + Wh hnorm(hin[t])_s (hnorm: one RMS over the 4 streams)
  qw4::iq4nl_rows(embed_, embed_row_bytes_, ids, T, kD, x_, s_);
  qw4::rms_rows(x_, kD, T, kD, mtp_enorm_, 1, M::kEps, pemb_, s_);
  quant(pemb_, kD, T, kD);
  mm(mtp_we_, T, y_);
  qw4::rms_rows(hin, kHD, T, kHD, mtp_hnorm_, 1, M::kEps, xn_, s_);
  quant(xn_, kD, T * M::kHc, kD);
  mm(mtp_wh_, T * M::kHc, h_);
  qw4::hc_add(h_, y_, T, s_);
  hc_pre(mtp_l_, true, T, false);
  qsa(mtp_l_, mtp_st_, mtp_pos_d_, T);
  qw4::combine_rms_quant(h_, y_, lo_, M::kHcDownPad, T, mtp_l_.hc_ffn_norm, M::kEps, rinv_, xq_, xds_, s_);
  hc_pre(mtp_l_, false, T, true);
  next_norm_ = row >= 0 ? mtp_head_norm_ : nullptr;
  moe(mtp_l_, T);
  if (row < 0) return;
  Q27_CUDA(cudaMemcpyAsync(mtp_hprev_, h_ + size_t(row) * kHD, kHD * 4, cudaMemcpyDeviceToDevice, s_));
  // the head mixer (rms_quant with the head norm: in moe's combine), the lm_head of the row, its top-1
  mm(mtp_head_down_, T, lo_);
  qw4::act_quant(lo_, M::kHcRank, T, xq_, xds_, s_);
  mm(mtp_head_up_, T, gate8_);
  qw4::mix_quant(h_, rinv_, mtp_head_norm_, gate8_, T, x_, xq_, xds_, s_);
  const LinearGg& head = vocab_lm_.out ? vocab_lm_ : lm_head_;
  mm(head, xq_ + size_t(row) * kD, xds_ + size_t(row) * kD / 32, 1, logits_);
  qw4::top1_logsoftmax(logits_, head.out, top_i_, top_l_, attn_ws_, s_);
  if (vocab_lm_.out) qw4::map_ids(top_i_, 1, vocab_ids_d_, s_);
}

void Qwen4Model::mtp_flush(int32_t next) {
  if (!mtp_rows_) return;
  const int T = mtp_rows_;
  mtp_rows_ = 0;
  Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_ + T - 1, &next, 4, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(mtp_pos_d_, &mtp_cell_, 4, cudaMemcpyHostToDevice, s_));
  mtp_run(mtp_hin_, mtp_tok_d_, T, -1);
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pageable sources)
}

// The kept rows (tokens from mtp_tok_d_, the last one and the first cell from h_io_), then D - 1 chain steps.
void Qwen4Model::mtp_draft_body(int T, int D) {
  Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_ + T - 1, h_io_, 4, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(mtp_pos_d_, io_pos(), 4, cudaMemcpyHostToDevice, s_));
  mtp_run(mtp_hin_, mtp_tok_d_, T, T - 1);
  for (int j = 0; j < D; j++) {
    Q27_CUDA(cudaMemcpyAsync(mtp_out_d_ + j, top_i_, 4, cudaMemcpyDeviceToDevice, s_));
    if (j + 1 == D) break;
    Q27_CUDA(cudaMemcpyAsync(mtp_chain_d_, top_i_, 4, cudaMemcpyDeviceToDevice, s_));
    qw4::add_pos(mtp_pos_d_, j == 0 ? T : 1, s_);
    mtp_run(mtp_hprev_, mtp_chain_d_, 1, 0);
  }
}

void Qwen4Model::mtp_trim() {
  if (!mtp_ || mtp_rows_ <= kSpecMax) return;
  const int T = mtp_rows_;
  int32_t last_tok = 0;  // (the token of row T - 2 is the one after it: kept already)
  Q27_CUDA(cudaMemcpy(&last_tok, mtp_tok_d_ + T - 2, 4, cudaMemcpyDeviceToHost));
  mtp_rows_ = T - 1;
  mtp_flush(last_tok);
  Q27_CUDA(cudaMemcpyAsync(mtp_hin_, mtp_hin_ + size_t(T - 1) * kHD, kHD * 4, cudaMemcpyDeviceToDevice, s_));
  mtp_cell_ += T - 1, mtp_rows_ = 1;
}

int Qwen4Model::mtp_draft_launch(int32_t next, int D) {
  Q27_CHECK(mtp_, "mtp_draft: no MTP block loaded");
  Q27_CHECK(D >= 1 && D <= kSpecMax, "mtp_draft: D 1..kSpecMax");
  Q27_CHECK(next >= 0 && next < M::kVocab, "mtp_draft: token id out of range");
  Q27_CHECK(mtp_rows_ > 0, "mtp_draft: no rows kept (a prompt or a committed verify block first)");
  drop_pending();
  mtp_trim();  // (a prompt chunk: all but its last row now, the last one in the graph)
  const int T = mtp_draft_rows_ = mtp_rows_;
  D = std::min(D, max_tokens_ - (mtp_cell_ + T));
  Q27_CHECK(D >= 1, "mtp_draft: no room for drafts within max_tokens");
  ensure_pages(mtp_cell_ + T + D);
  h_io_[0] = next;
  *io_pos() = mtp_cell_;
  graph_run(mgraphs_, T * 64 + D, [&] { mtp_draft_body(T, D); });
  mtp_rows_ = 0;
  return D;
}

void Qwen4Model::mtp_draft(int32_t next, int D, int32_t* drafts) {
  D = mtp_draft_launch(next, D);
  Q27_CUDA(cudaMemcpyAsync(io_ti(), mtp_out_d_, size_t(D) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(drafts, io_ti(), size_t(D) * 4);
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

// C ABI of libq27.so, Qwen3.8-27B's library: the engine (used by the Python frontend and golden.py) and thin synchronous
// wrappers of the model-templated kernels for the unit tests (q27t_*; pointers are device pointers from torch). The
// model-independent entry points (the last error, videos, the other kernels) are common/capi.cc.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "capi.h"
#include "common.h"
#include "draft.h"
#include "kernels.h"
#include "model.h"
#include "video.h"

using namespace q27;
using namespace q27::capi;

namespace {

VisionPixels rgb_pixels(const uint8_t* rgb, const float* norm) {
  VisionPixels px;
  px.rgb = rgb;
  for (int c = 0; c < 3; c++) px.mean[c] = norm[c], px.std[c] = norm[3 + c];
  return px;
}

// The engine's options: the arguments of q27_create and the environment (docs/configuration.md).
Options engine_options(const char* model_dir, int max_tokens, int prefill_chunk, int kv_fp8, const char* draft_dir) {
  Options o;
  o.model_dir = model_dir;
  if (draft_dir && *draft_dir) o.draft_dir = draft_dir;
  if (max_tokens > 0) o.max_tokens = max_tokens;
  if (prefill_chunk > 0) o.prefill_chunk = prefill_chunk;
  o.logits_rows = std::min(o.logits_rows, o.prefill_chunk);
  Q27_CHECK(kv_fp8 >= 0 && kv_fp8 <= 3, "kv type: 0 BF16, 1 FP8, 2 NVFP4, 3 FP8 K + NVFP4 V");
  o.kv_type = KvType(kv_fp8);  // (kv_fp8: the KV type code; 1 / true stays FP8)
  // Prefix cache (docs/configuration.md): STATE_HOST_CACHE (GiB of pinned checkpoint slots; 0 / unset: off),
  // KV_POOL_TOKENS (0: what the VRAM budget leaves), CHECKPOINT_INTERVAL (tokens).
  if (const char* e = getenv("STATE_HOST_CACHE")) o.state_cache_gib = atof(e);
  if (const char* e = getenv("KV_POOL_TOKENS")) o.kv_pool_tokens = atoi(e);
  if (const char* e = getenv("CHECKPOINT_INTERVAL")) o.checkpoint_interval = atoi(e);
  // Vision tower (P4-12): VISION (off | bf16 | host | fp8), IMAGE_MAX_PIXELS, IMAGE_TOKENS (image tokens
  // per request).
  if (const char* e = getenv("VISION"); e && *e) {
    const std::string v = e;
    Q27_CHECK(v == "off" || v == "bf16" || v == "host" || v == "fp8", "VISION: off, bf16, host or fp8");
    o.vision = v == "bf16" ? 1 : v == "host" ? 2 : v == "fp8" ? 3 : 0;
  }
  if (const char* e = getenv("IMAGE_MAX_PIXELS")) o.image_max_pixels = atoi(e);
  if (const char* e = getenv("IMAGE_TOKENS")) o.image_tokens = atoi(e);
  // Several sequences (Phase 6): MAX_SEQS - 1 parking areas (unset / 1: one sequence at a time).
  if (const char* e = getenv("MAX_SEQS"); e && *e) o.park_slots = std::max(0, atoi(e) - 1);
  // MAX_TOKENS_FIT=1: lower max_tokens to what the VRAM budget fits (q27_max_tokens) instead of failing.
  if (const char* e = getenv("MAX_TOKENS_FIT"); e && *e) o.fit_max_tokens = atoi(e) != 0;
  if (const char* e = getenv("MIN_KV_TOKENS"); e && *e) o.min_kv_tokens = atoi(e);
  return o;
}

}  // namespace

namespace q27 {
void gdn_probe_read(long long* out);  // gdn.cuh (debug build with -DQ27_GDN_PROBE)
}

extern "C" {

void q27t_gdn_probe(long long* out) { q27::gdn_probe_read(out); }

// ---------------------------------------------------------------- engine

void* q27_create(const char* model_dir, int max_tokens, int prefill_chunk, int kv_fp8, const char* draft_dir) {
  Model* m = nullptr;
  guard([&] { m = new Model(engine_options(model_dir, max_tokens, prefill_chunk, kv_fp8, draft_dir)); });
  return m;
}

// The memory plan of q27_create(...) on a device with `free` of `total` bytes free after the CUDA context, without
// CUDA: nothing is allocated or loaded (the checkpoints' headers are read). Ask it with q27_memory_report,
// q27_max_tokens, q27_cache_stats and q27_device_memory, then q27_destroy it (the stats page's start settings).
void* q27_plan(const char* model_dir, int max_tokens, int prefill_chunk, int kv_fp8, const char* draft_dir, int64_t free,
               int64_t total) {
  Model* m = nullptr;
  guard([&] {
    Options o = engine_options(model_dir, max_tokens, prefill_chunk, kv_fp8, draft_dir);
    o.plan_only = true, o.plan_free = size_t(free), o.plan_total = size_t(total);
    m = new Model(o);
  });
  return m;
}

void q27_destroy(void* m) { delete static_cast<Model*>(m); }

int q27_reset(void* m) {
  return guard([&] { static_cast<Model*>(m)->reset(); });
}

int q27_pos(void* m) { return static_cast<Model*>(m)->pos(); }

// The context capacity (max_tokens, lowered by MAX_TOKENS_FIT when the VRAM budget does not fit it).
int q27_max_tokens(void* m) { return static_cast<Model*>(m)->max_tokens(); }

// Top-k next-token log-probs for every one of the n positions: out_ids / out_logp [n][k].
int q27_forward_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    auto* model = static_cast<Model*>(m);
    int p0 = model->pos();
    model->forward_topk(ids, n, k, [&](int pos, const int32_t* ti, const float* tl) {
      memcpy(out_ids + size_t(pos - p0) * k, ti, size_t(k) * 4);
      memcpy(out_logp + size_t(pos - p0) * k, tl, size_t(k) * 4);
    });
  });
}

// Runs n tokens and samples the next one (temperature <= 0: greedy; seed: the request's, the draw keyed by it and the
// token's position; presence / frequency: Model::forward_sample; logprobs >= 0: q27_logprobs answers with that many
// top entries; masked: by row 0 of q27_mask_rows; biased: the running sequence's q27_bias_set list).
int q27_forward_sample(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                       float min_p, float presence, float frequency, int logprobs, int32_t* out, int masked,
                       int biased) {
  return guard([&] {
    *out = static_cast<Model*>(m)->forward_sample(ids, n, temperature, top_k, top_p, seed, min_p, presence,
                                                  frequency, logprobs, masked != 0, biased != 0);
  });
}

// Grammar masks (Model::mask_rows): the pinned host rows the caller writes; *words per row, *rows of them.
void* q27_mask_rows(void* m, int* words, int* rows) {
  *words = Model::kMaskWords, *rows = Model::kMaskRows;
  return static_cast<Model*>(m)->mask_rows();
}

// Logprobs of the tokens the last q27_forward_sample / q27_spec_begin / q27_spec_step returned (lane -1), or of
// lane z of the last q27_spec_step_lanes (Model::logprobs): returns their count (0: none were asked for), lp[16] the
// tokens' own, top_id / top_lp [16][20] the top entries (the first *top of each are set: as many as were asked for).
int q27_logprobs(void* m, int lane, int* top, float* lp, int32_t* top_id, float* top_lp) {
  const Logprobs& l = static_cast<Model*>(m)->logprobs(lane);
  *top = l.n ? l.top : 0;
  memcpy(lp, l.lp, sizeof l.lp);
  memcpy(top_id, l.top_id, sizeof l.top_id);
  memcpy(top_lp, l.top_lp, sizeof l.top_lp);
  return l.n;
}

// The running sequence's logit bias, n (token, value) pairs, and min_tokens' eos_before (Model::bias_set).
int q27_bias_set(void* m, const int32_t* ids, const float* vals, int n, int eos_before) {
  return guard([&] { static_cast<Model*>(m)->bias_set(ids, vals, n, eos_before); });
}

// The running sequence's output so far as its penalty counts (Model::penalty_init).
int q27_penalty_init(void* m, const int32_t* ids, int n) {
  return guard([&] { static_cast<Model*>(m)->penalty_init(ids, n); });
}

// Speculative decoding: prompt + first token, then steps of 1..16 new tokens (out[16]; returns the count). masked: grammar
// masks (q27_mask_rows, q27_spec_draft); until >= 0: a step ends at that token (SpecSampling::stop[2]); biased: the
// running sequence's q27_bias_set list; ignore_eos: an end-of-sequence id does not end a step (SpecSampling).
// uniform is unused (every token, the first too, is drawn by the seed and its position: the same tokens as
// q27_forward_sample with the seed).
int q27_spec_begin(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                   float uniform, int max_new, float min_p, float presence, float frequency, int logprobs,
                   int32_t* out, int masked, int until, int biased, int ignore_eos) {
  return guard([&] {
    Q27_CHECK(logprobs <= kMaxTopLogprobs, "spec_begin: at most 20 top logprobs");
    SpecSampling smp{temperature, top_k, top_p, 0};  // paths 0: Q27_SPEC_PATHS
    smp.min_p = min_p, smp.pen.presence = presence, smp.pen.frequency = frequency;
    smp.logprobs = logprobs < 0 ? -1 : logprobs;
    smp.masked = masked != 0;
    smp.stop[2] = until;
    smp.biased = biased != 0;
    smp.ignore_eos = ignore_eos != 0;
    (void)uniform;
    *out = static_cast<Model*>(m)->spec_begin(ids, n, smp, seed, max_new);
  });
}

int q27_spec_step(void* m, int32_t* out) {
  int n = -1;
  if (int rc = guard([&] { n = static_cast<Model*>(m)->spec_step(out); }); rc != 0) return rc;
  return n;
}

// ahead 0: do not launch the next step before returning (another sequence runs next).
int q27_spec_step2(void* m, int32_t* out, int ahead) {
  int n = -1;
  if (int rc = guard([&] { n = static_cast<Model*>(m)->spec_step(out, ahead != 0); }); rc != 0) return rc;
  return n;
}

// A masked sequence's step, first part (Model::spec_draft): chain[16] (the first q27_spec_block are set) the verify
// tokens; q27_spec_step verifies.
int q27_spec_draft(void* m, int32_t* chain) {
  return guard([&] { static_cast<Model*>(m)->spec_draft(chain); });
}

// Masks of a decoding sequence from its next step on (Model::spec_set_masked; area -1: the running one).
int q27_spec_set_block(void* m, int area, int block) {
  return guard([&] { static_cast<Model*>(m)->spec_set_block(area, block); });
}
int q27_spec_set_masked(void* m, int area) {
  return guard([&] { static_cast<Model*>(m)->spec_set_masked(area); });
}

// Prompt chunks before q27_forward_sample / q27_spec_begin (*done: tokens run, see Model::prefill).
int q27_prefill(void* m, const int32_t* ids, int n, int budget, int spec, int* done) {
  return guard([&] { *done = static_cast<Model*>(m)->prefill(ids, n, budget, spec != 0); });
}

// Several sequences (Phase 6, Model::seq_*). Return 0, -1 on an error, -2 when the KV pool is full.
int q27_park_slots(void* m) { return static_cast<Model*>(m)->park_slots(); }
int q27_seq_park(void* m, int* area) {
  return guard([&] { *area = static_cast<Model*>(m)->seq_park(); });
}
int q27_seq_unpark(void* m, int area) {
  return guard([&] { static_cast<Model*>(m)->seq_unpark(area); });
}
int q27_seq_swap(void* m, int area) {
  return guard([&] { static_cast<Model*>(m)->seq_swap(area); });
}
int q27_seq_drop(void* m, int area) {
  return guard([&] { static_cast<Model*>(m)->seq_drop(area); });
}
// Device memory lent for video decoding (Model::kv_lend): *id is the loan, or -1 when the pool cannot spare it.
int q27_kv_lend(void* m, int64_t bytes, int* id) {
  return guard([&] { *id = static_cast<Model*>(m)->kv_lend(size_t(std::max<int64_t>(0, bytes))); });
}
int q27_kv_unlend(void* m, int id) {
  return guard([&] { static_cast<Model*>(m)->kv_unlend(id); });
}
int64_t q27_kv_lent(void* m) { return int64_t(static_cast<Model*>(m)->kv_lent()); }
int q27_seq_suspend(void* m, int area) {
  return guard([&] { static_cast<Model*>(m)->seq_suspend(area); });
}

// Batched speculative steps (P6-10, Model::spec_step_lanes): lanes[n] (-1: the running sequence, else a
// parking area); out [n][16] new tokens, counts [n]. 0, -1 on an error, -2 when the KV pool is full.
int q27_max_lanes(void* m) { return static_cast<Model*>(m)->max_lanes(); }
int q27_spec_step_lanes(void* m, const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  return guard([&] { static_cast<Model*>(m)->spec_step_lanes(lanes, n, out, counts); });
}
// Lanes with masks (Model::spec_draft_lanes): chain [n][16] (lane z's block rows, then -1).
int q27_spec_draft_lanes(void* m, const int32_t* lanes, int n, int32_t* chain) {
  return guard([&] { static_cast<Model*>(m)->spec_draft_lanes(lanes, n, chain); });
}

int q27_has_draft(void* m) { return static_cast<Model*>(m)->has_draft() ? 1 : 0; }
// Rows of a single sequence's speculative step (the draft block: 8 for DFlash2, up to 16 for DSpine; 0: no draft).
int q27_spec_block(void* m) { return static_cast<Model*>(m)->spec_block(); }
// Rows of the block of the step the last q27_spec_step returned (Q27_SPEC_ADAPT: 8 or the draft's block).
int q27_last_step_block(void* m) { return static_cast<Model*>(m)->last_step_block(); }
// Rows of lane z's block in the last q27_spec_step_lanes (0: no such lane).
int q27_last_lane_block(void* m, int z) { return static_cast<Model*>(m)->last_lane_block(z); }
int q27_last_lane_draft(void* m, int z) { return static_cast<Model*>(m)->last_lane_draft(z); }
// Tests of cut steps (Model::spec_set_draft_rows): the running sequence's single steps draft `rows` (0: as verified).
int q27_spec_set_draft_rows(void* m, int rows) {
  return guard([&] { static_cast<Model*>(m)->spec_set_draft_rows(rows); });
}

// Speculative counters since the last call: steps, lookup steps, tokens, batched-step graphs captured (out[4]).
int q27_spec_stats(void* m, int64_t* out) {
  return guard([&] { static_cast<Model*>(m)->spec_stats(out); });
}

// Prefix cache: resets the sequence, restores the deepest cached prefix of ids (*cached tokens) and plans
// checkpoints at at[0..nat) for the prefill of the rest; spec: the rest goes through q27_spec_begin.
int q27_prefix_begin(void* m, const int32_t* ids, int n, const int32_t* at, int nat, int spec, int* cached) {
  return guard([&] { *cached = static_cast<Model*>(m)->prefix_begin(ids, n, at, nat, spec != 0); });
}

int q27_checkpoint(void* m) {
  return guard([&] { static_cast<Model*>(m)->checkpoint(); });
}

// out[12]: lookups, hits, prompt tokens, cached tokens, saved, evicted, live checkpoints, free KV pages, pages
// only checkpoints hold, pool pages, KV pages of a parking area, state slots allocated.
int q27_cache_stats(void* m, int64_t* out) {
  return guard([&] { static_cast<Model*>(m)->cache_stats(out); });
}

// Allocates up to n more pinned state slots of the prefix cache (*added: how many; 0 once all are).
int q27_cache_grow(void* m, int n, int* added) {
  return guard([&] { *added = static_cast<Model*>(m)->grow_state_cache(n); });
}

// Memory (stats UI): the pool report (Model::memory_report) copied into buf[0..cap) with a terminating 0;
// returns its length (call again with a larger buffer when it is >= cap), or -1 on an error.
int q27_memory_report(void* m, char* buf, int cap) {
  std::string r;
  if (guard([&] { r = static_cast<Model*>(m)->memory_report(); }) != 0) return -1;
  if (cap > 0) {
    const size_t n = std::min(r.size(), size_t(cap - 1));
    memcpy(buf, r.data(), n);
    buf[n] = 0;
  }
  return int(r.size());
}

// out[4]: device bytes free now, total, free when the engine started, VRAM budget of the pools.
int q27_device_memory(void* m, int64_t* out) {
  return guard([&] { static_cast<Model*>(m)->device_memory(out); });
}

// Images (P4-12): spans [n][3] = (start, gh, gw) of the request (after q27_reset / q27_prefix_begin), the
// vision tower on image i (pixels [4 * gh * gw][1536] fp32, or the resized image [32 * gh][32 * gw][3] uint8
// with norm = mean[3], std[3]: VisionPixels), its embeddings [gh * gw][5120] BF16 (tests).
int q27_has_vision(void* m) { return static_cast<Model*>(m)->has_vision() ? 1 : 0; }
int q27_mm_set(void* m, const int32_t* spans, int n) {
  return guard([&] { static_cast<Model*>(m)->mm_set(spans, n); });
}
// Rows of mm_ for images i .. i + n - 1 from `row` on (in order): a request with more image tokens than
// IMAGE_TOKENS places and encodes the images of each prompt chunk before running it.
int q27_mm_place(void* m, int i, int n, int row) {
  return guard([&] { static_cast<Model*>(m)->mm_place(i, n, row); });
}
int q27_mm_encode(void* m, int i, const float* pixels) {
  return guard([&] {
    VisionPixels px;
    px.patches = pixels;
    static_cast<Model*>(m)->mm_encode(i, &px);
  });
}
int q27_mm_encode_rgb(void* m, int i, const uint8_t* rgb, const float* norm) {
  return guard([&] {
    const VisionPixels px = rgb_pixels(rgb, norm);
    static_cast<Model*>(m)->mm_encode(i, &px);
  });
}
// A video's frame pairs i .. i + n - 1 (spans of one grid): frames [2n] resized frames as in q27_mm_encode_rgb,
// the pair of span i + k being frames[2k], frames[2k + 1].
int q27_mm_encode_frames(void* m, int i, int n, const uint8_t* const* frames, const float* norm) {
  return guard([&] {
    std::vector<VisionPixels> px(std::max(n, 0));
    for (int k = 0; k < n; k++) {
      px[k] = rgb_pixels(frames[2 * k], norm);
      px[k].rgb2 = frames[2 * k + 1];
    }
    static_cast<Model*>(m)->mm_encode(i, px.data(), n);
  });
}
int q27_mm_embeds(void* m, int i, bf16* out) {
  return guard([&] { static_cast<Model*>(m)->mm_embeds(i, out); });
}

int q27_mm_put(void* m, int i, const bf16* in) {
  return guard([&] { static_cast<Model*>(m)->mm_put(i, in); });
}

int q27_debug_kv(void* m, int layer, int pos, int n, void* out) {
  return guard([&] { static_cast<Model*>(m)->debug_kv(layer, pos, n, out); });
}
int q27_debug_ssm(void* m, int gdn_layer, float* out) {
  return guard([&] { static_cast<Model*>(m)->debug_ssm(gdn_layer, out); });
}

int q27_configure(void* m) {
  return guard([&] { static_cast<Model*>(m)->configure(); });
}

int q27_profile_dump(void* m) {
  return guard([&] { static_cast<Model*>(m)->profile_dump(); });
}

// ---------------------------------------------------------------- kernels (tests)

// The BF16 patches [gh * gw][1536] (out, device) of host pixels: fp32 patches, or with rgb the image and norm.
int q27t_vision_pixels(const float* patches, const uint8_t* rgb, const float* norm, int gh, int gw, bf16* out) {
  return kernel([&] {
    VisionPixels px = rgb ? rgb_pixels(rgb, norm) : VisionPixels{};
    px.patches = patches;
    constexpr size_t kTmp = size_t(4) << 20;  // (small: several chunks or bands for the larger test images)
    static void* tmp = [] {
      void* x;
      Q27_CUDA(cudaMalloc(&x, kTmp));
      return x;
    }();
    vision_pixels(px, gh, gw, out, tmp, kTmp, ts());
  });
}
int q27t_gdn_decode_prep(const float* qkv, float* conv_state, const bf16* conv_w, const float* h, const bf16* wa,
                         const bf16* wb, float* q, float* k, float* v, float* a, float* b) {
  return kernel([&] { gdn_decode_prep<dims::M27>(qkv, conv_state, conv_w, h, wa, wb, q, k, v, a, b, ts()); });
}
int q27t_gdn_decode(const float* q, const float* k, const float* v, const float* a, const float* b, const bf16* A_log,
                    const bf16* dt_bias, float* state, const float* z, const bf16* norm_w, float eps, float* out,
                    uint8_t* q8, float in_scale) {
  return kernel([&] { gdn_decode<dims::M27>(q, k, v, a, b, A_log, dt_bias, state, z, norm_w, eps, out, q8, in_scale, ts()); });
}
int q27t_rmsnorm_quant(const float* x, const bf16* w, int T, float eps, float* out, int kind, float in_scale,
                       uint8_t* q, uint8_t* sf) {
  return kernel([&] { rmsnorm_quant<dims::M27>(x, w, T, eps, out, {QuantOut::Kind(kind), in_scale, q, sf}, ts()); });
}
// RMSNorm (FP8 activations into q) then in_proj_a / b as the GDN prefill runs them; h: [T][5120] scratch.
int q27t_norm_linear_bf16_pair(const float* x, const bf16* norm_w, float eps, const bf16* wa, const bf16* wb, int T,
                               float* h, uint8_t* q, float* oa, float* ob) {
  return kernel([&] {
    const bool fused = linear_bf16_pair_norm_ok(T);
    rmsnorm_quant<dims::M27>(x, norm_w, T, eps, fused ? nullptr : h, {QuantOut::kFp8, 1.f, q, nullptr}, ts(), nullptr, 0,
                  fused ? h : nullptr);
    if (fused)
      linear_bf16_pair(x, wa, wb, T, 48, dims::kHidden, oa, ob, ts(), h, norm_w);
    else
      linear_bf16_pair(h, wa, wb, T, 48, dims::kHidden, oa, ob, ts());
  });
}
int q27t_rmsnorm_quant_rows(const float* x, const bf16* w, int T, float eps, float* out, uint8_t* q, float* scale) {
  return kernel([&] { rmsnorm_quant<dims::M27>(x, w, T, eps, out, {QuantOut::kFp8Row, 1.f, q, nullptr, scale}, ts()); });
}
int q27t_rmsnorm_quant_q8_1(const float* x, const bf16* w, int T, float eps, float* out, int8_t* q, float2* ds) {
  return kernel([&] {
    rmsnorm_quant<dims::M27>(x, w, T, eps, out, {QuantOut::kQ8_1, 1.f, reinterpret_cast<uint8_t*>(q), nullptr,
                                      reinterpret_cast<float*>(ds)}, ts());
  });
}
int q27t_gdn_prep(const float* qkv, float* conv_state, const bf16* conv_w, const float* a, const float* b,
                  const bf16* A_log, const bf16* dt_bias, int T, float* q, float* k, float* v, float* g, float* beta) {
  return kernel([&] { gdn_prep<dims::M27>(qkv, dims::kConvDim, conv_state, conv_w, a, b, A_log, dt_bias, T, q, k, v, g, beta, ts()); });
}
int q27t_gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                       float* state, float* o) {
  return kernel([&] { gdn_recurrent<dims::M27>(q, k, v, g, beta, T, state, o, ts()); });
}
int q27t_gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                     float* state, float* o, void* ws) {
  return kernel([&] { gdn_chunked<dims::M27>(q, k, v, g, beta, T, pos0, state, o, ws, ts()); });
}
size_t q27t_gdn_chunk_ws_bytes(int T) { return gdn_chunk_ws_bytes<dims::M27>(T); }
int q27t_gdn_gated_norm(const float* o, const float* z, const bf16* w, int T, float eps, float* out, uint8_t* q8,
                        float in_scale) {
  return kernel([&] { gdn_gated_norm<dims::M27>(o, z, dims::kVHeads * dims::kVDim, w, T, eps, out, ts(), q8, in_scale); });
}
int q27t_attn_prep(const float* qg, const float* k, const float* v, const bf16* q_norm, const bf16* k_norm, int T,
                   int pos0, void* kc, void* vc, int kv_fp8, const int32_t* page_table, float* q_out) {
  return kernel([&] {
    DevInt pos(pos0);
    attn_prep<dims::M27>(qg, dims::kHeads * 2 * dims::kHeadDim, k, v, dims::kKvHeads * dims::kHeadDim, q_norm, k_norm, T, pos.p,
              {kc, vc}, KvType(kv_fp8), page_table, q_out, ts());
  });
}
int q27t_attention(const float* q, const float* qg, int T, int pos0, void* kc, void* vc, int kv_fp8,
                   const int32_t* page_table, float* out, void* ws, size_t ws_bytes) {
  return kernel([&] {
    // NVFP4 / K FP8 + V NVFP4 KV: a stage of its own, kept and grown (P7-8; QJET_ATTN_FP4_STAGE=0 converts per CTA).
    static void* stage = nullptr;
    static size_t cap = 0;
    const size_t sb = attention_prefill_stage_bytes<dims::M27>(pos0 + T, false);  // (K and V: any mode)
    if ((KvType(kv_fp8) == KvType::NVFP4 || KvType(kv_fp8) == KvType::FP8_NVFP4) && sb > cap) {
      Q27_CUDA(cudaStreamSynchronize(ts()));
      if (stage) Q27_CUDA(cudaFree(stage));
      Q27_CUDA(cudaMalloc(&stage, sb));
      cap = sb;
    }
    attention<dims::M27>(q, qg, T, pos0, {kc, vc}, KvType(kv_fp8), page_table, out, ws, ws_bytes, ts(), stage, cap);
  });
}
int q27t_attention_decode(const float* q, const float* qg, int T, int pos0, void* kc, void* vc, int kv_fp8,
                          const int32_t* page_table, float* out, void* ws, size_t ws_bytes) {
  return kernel([&] {
    DevInt pos(pos0);
    attention_decode<dims::M27>(q, qg, dims::kHeads * 2 * dims::kHeadDim, T, pos.p, {kc, vc}, KvType(kv_fp8),
                     page_table, out, ws, ws_bytes, ts());
  });
}
// GDN verify of T tokens on one layer: ptrs of the two input buffers (raw, k, v, ab each), the parity and the
// commit count of the previous verify (device ints).
int q27t_gdn_verify(const float* qkv, int ld, int T, float* conv_state, const bf16* conv_w, const float* h,
                    const bf16* wa, const bf16* wb, float* q, float* raw0, float* raw1, float* k0, float* k1, float* v0,
                    float* v1, float* ab0, float* ab1, const int32_t* par, const int32_t* ncommit, const bf16* A_log,
                    const bf16* dt_bias, float* state, const float* z, int ldz, const bf16* norm_w, float eps,
                    float* out, uint8_t* q8, float in_scale, int which) {
  return kernel([&] {
    // A chain of T rows as the tree; the committed state stays in `state` (both buffers).
    static SpecTree* tree = nullptr;
    static int32_t* zeros = nullptr;
    static int tree_T = -1;
    if (!tree) {
      Q27_CUDA(cudaMalloc(&tree, sizeof(SpecTree)));
      Q27_CUDA(cudaMalloc(&zeros, 64 * 4));
      std::vector<int32_t> idx(64);
      for (int i = 0; i < 64; i++) idx[i] = i % kSpecBlock;
      Q27_CUDA(cudaMemcpy(zeros, idx.data(), 64 * 4, cudaMemcpyHostToDevice));
      Q27_CUDA(cudaDeviceSynchronize());  // (the DMA of a pageable copy may land after the return)
    }
    if (tree_T != T) {
      SpecTree h{};
      h.n = std::max(T, 1), h.npaths = 1;
      for (int i = 0; i < kTreeMax; i++) {
        const int d = i < std::min(T, kSpecBlock) ? i : 0;
        h.depth[i] = int8_t(d);
        for (int j = 0; j <= d; j++) h.path[i][j] = int8_t(d ? j : i);
        h.owner[i] = int8_t(i < kSpecBlock ? 0 : -1);
      }
      h.leaf[0] = int8_t(std::max(0, std::min(T, kSpecBlock) - 1));
      Q27_CUDA(cudaMemcpy(tree, &h, sizeof h, cudaMemcpyHostToDevice));
      Q27_CUDA(cudaDeviceSynchronize());
      tree_T = T;
    }
    GdnSpec sp{};
    sp.raw[0] = raw0, sp.raw[1] = raw1, sp.k[0] = k0, sp.k[1] = k1, sp.v[0] = v0, sp.v[1] = v1, sp.ab[0] = ab0,
    sp.ab[1] = ab1;
    sp.par = par, sp.ncommit = ncommit, sp.cpath = zeros, sp.conv_state = conv_state;
    sp.st[0] = sp.st[1] = state, sp.sbuf = par, sp.tree = tree, sp.paths = 1;
    if (which & 1) gdn_verify_prep<dims::M27>(qkv, ld, T, conv_state, conv_w, h, wa, wb, q, sp, ts());
    if (which & 2) gdn_verify<dims::M27>(q, T, A_log, dt_bias, state, z, ldz, norm_w, eps, out, q8, in_scale, sp, ts());
  });
}

}  // extern "C"

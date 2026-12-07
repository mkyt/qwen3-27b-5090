// C ABI of libqwen4.so, the Qwen4 library. The engine entry points carry the same names and arguments as libq27.so's
// (engine/python/q27lib.py drives either): the ones golden.py and the server's engine process (frontend/worker.py)
// use. Parking areas (MAX_SEQS) with batched steps, grammar masks and vision; prefix checkpoints in free parking areas
// (prefix_begin); the model-independent entry points (the last error, videos, the shared kernels' wrappers) are
// common/capi.cc.
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "capi.h"
#include "common.h"
#include "model.h"

using namespace q27;
using namespace q27::capi;

extern "C" {

// model_dir: the model GGUF (or its directory); kv_type: the KvType code (0: f16, 1 FP8, 2 NVFP4, 3 K FP8 + V NVFP4);
// draft_dir: the drafters,
// comma-separated (the MTP GGUF or its directory, a DFlash 2 drafter's directory), null / empty: none.
void* q27_create(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir) {
  Qwen4Model* m = nullptr;
  guard([&] {
    Q27_CHECK(kv_type >= 0 && kv_type <= 3, "qwen4: KV type code 0..3");
    m = new Qwen4Model(model_dir, max_tokens > 0 ? max_tokens : 32768, prefill_chunk > 0 ? prefill_chunk : 1024,
                       draft_dir ? draft_dir : "", KvType(kv_type));
  });
  return m;
}

void q27_destroy(void* m) { delete static_cast<Qwen4Model*>(m); }

int q27_reset(void* m) {
  return guard([&] { static_cast<Qwen4Model*>(m)->reset(); });
}

int q27_pos(void* m) { return static_cast<Qwen4Model*>(m)->pos(); }

int q27_max_tokens(void* m) { return static_cast<Qwen4Model*>(m)->max_tokens(); }

// Top-k next-token log-probs for every one of the n positions: out_ids / out_logp [n][k].
int q27_forward_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    auto* model = static_cast<Qwen4Model*>(m);
    const int p0 = model->pos();
    model->forward_topk(ids, n, k, [&](int pos, const int32_t* ti, const float* tl) {
      memcpy(out_ids + size_t(pos - p0) * k, ti, size_t(k) * 4);
      memcpy(out_logp + size_t(pos - p0) * k, tl, size_t(k) * 4);
    });
  });
}

// The same for the last of the n positions only: out_ids / out_logp [k] (Qwen4 only).
int q27_forward_last_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    static_cast<Qwen4Model*>(m)->forward_topk(
        ids, n, k,
        [&](int, const int32_t* ti, const float* tl) {
          memcpy(out_ids, ti, size_t(k) * 4);
          memcpy(out_logp, tl, size_t(k) * 4);
        },
        true);
  });
}

// Prompt chunks before q27_forward_topk (*done: tokens run, see Qwen4Model::prefill).
int q27_prefill(void* m, const int32_t* ids, int n, int budget, int spec, int* done) {
  (void)spec;  // (the drafters' context is written by every forward)
  return guard([&] { *done = static_cast<Qwen4Model*>(m)->prefill(ids, n, budget); });
}

// Speculative verify (Qwen4 only, Qwen4Model::verify): the k tokens ids at the position, uncommitted, the top-k of
// every one of them to out_ids / out_logp [k][topk]. q27_commit keeps the first n (0..k) of them.
int q27_verify(void* m, const int32_t* ids, int k, int topk, int32_t* out_ids, float* out_logp) {
  return guard([&] { static_cast<Qwen4Model*>(m)->verify(ids, k, topk, out_ids, out_logp); });
}

int q27_commit(void* m, int n) {
  return guard([&] { static_cast<Qwen4Model*>(m)->commit(n); });
}

// MTP drafts (Qwen4Model::mtp_draft): the D greedy tokens after `next` (the token after the last committed one).
int q27_mtp_draft(void* m, int next, int D, int32_t* drafts) {
  return guard([&] { static_cast<Qwen4Model*>(m)->mtp_draft(next, D, drafts); });
}

// DFlash 2 drafts (Qwen4Model::dflash_draft): the 7 greedy tokens after `anchor` (the token after the last committed
// one).
int q27_dflash_draft(void* m, int anchor, int32_t* drafts) {
  return guard([&] { static_cast<Qwen4Model*>(m)->dflash_draft(anchor, drafts); });
}

namespace {

VisionPixels rgb_pixels(const uint8_t* rgb, const float* norm) {
  VisionPixels px;
  px.rgb = rgb;
  for (int c = 0; c < 3; c++) px.mean[c] = norm[c], px.std[c] = norm[3 + c];
  return px;
}

Qwen4Model::Sampling sampling(float temperature, int top_k, float top_p, float min_p, float presence, float frequency,
                              int logprobs, int biased) {
  Qwen4Model::Sampling smp;
  smp.temperature = temperature, smp.top_k = top_k, smp.top_p = top_p, smp.min_p = min_p;
  smp.presence = presence, smp.frequency = frequency, smp.logprobs = logprobs, smp.biased = biased != 0;
  return smp;
}

}  // namespace

// Speculative decoding (Qwen4Model::spec_begin / spec_step), libq27.so's signature: greedy or sampling (temperature,
// top_k, top_p, min_p, seed), presence / frequency penalties (q27_penalty_init), logprobs >= 0 (q27_logprobs), until
// >= 0 (a step ends at that token), biased (q27_bias_set), ignore_eos (an end-of-sequence id does not end the steps),
// masked (the grammar masks of q27_mask_rows; each step is then q27_spec_draft + q27_spec_step); uniform is unused
// (the first token's uniform comes from the seed).
int q27_spec_begin(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                   float uniform, int max_new, float min_p, float presence, float frequency, int logprobs,
                   int32_t* out, int masked, int until, int biased, int ignore_eos) {
  return guard([&] {
    (void)uniform;
    Qwen4Model::Sampling smp = sampling(temperature, top_k, top_p, min_p, presence, frequency, logprobs, biased);
    smp.seed = seed, smp.until = until, smp.ignore_eos = ignore_eos != 0, smp.masked = masked != 0;
    *out = static_cast<Qwen4Model*>(m)->spec_begin(ids, n, smp, max_new);
  });
}

// One token without speculative steps (Qwen4Model::forward_sample), libq27.so's signature; the uniform seeds the
// sampler's numbers.
int q27_forward_sample(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, float uniform,
                       float min_p, float presence, float frequency, int logprobs, int32_t* out, int masked,
                       int biased) {
  return guard([&] {
    Qwen4Model::Sampling smp = sampling(temperature, top_k, top_p, min_p, presence, frequency, logprobs, biased);
    smp.seed = uint64_t(double(uniform) * 9007199254740992.0), smp.masked = masked != 0;
    *out = static_cast<Qwen4Model*>(m)->forward_sample(ids, n, smp);
  });
}

// Grammar masks (Qwen4Model::mask_rows): the pinned rows the host writes; words per row, rows.
void* q27_mask_rows(void* m, int* words, int* rows) {
  *words = Qwen4Model::kMaskWords, *rows = Qwen4Model::kMaskRows;
  return static_cast<Qwen4Model*>(m)->mask_rows();
}

// A masked sequence's step, first part (Qwen4Model::spec_draft): chain[16] (the first q27_spec_block set; -1 past the
// step's drafts) the verify tokens; the host then writes their mask rows and calls q27_spec_step.
int q27_spec_draft(void* m, int32_t* chain) {
  return guard([&] {
    for (int i = 0; i < 16; i++) chain[i] = -1;
    static_cast<Qwen4Model*>(m)->spec_draft(chain);
  });
}

// Masks of the running sequence (area -1) or of a parked one from its next step on (Qwen4Model::spec_set_masked).
int q27_spec_set_masked(void* m, int area) {
  return guard([&] { static_cast<Qwen4Model*>(m)->spec_set_masked(area); });
}

// Logprobs of the tokens the last q27_spec_begin / q27_spec_step / q27_forward_sample returned (lane -1), or of lane z
// of the last q27_spec_step_lanes:
// returns their count (0: none were asked for), lp[16] the tokens' own, top_id / top_lp [16][20] the top entries.
int q27_logprobs(void* m, int lane, int* top, float* lp, int32_t* top_id, float* top_lp) {
  const Logprobs& l = static_cast<Qwen4Model*>(m)->logprobs(lane);
  *top = l.n ? l.top : 0;
  memcpy(lp, l.lp, sizeof l.lp);
  memcpy(top_id, l.top_id, sizeof l.top_id);
  memcpy(top_lp, l.top_lp, sizeof l.top_lp);
  return l.n;
}

int q27_penalty_init(void* m, const int32_t* ids, int n) {
  return guard([&] { static_cast<Qwen4Model*>(m)->penalty_init(ids, n); });
}

int q27_bias_set(void* m, const int32_t* ids, const float* vals, int n, int eos_before) {
  return guard([&] { static_cast<Qwen4Model*>(m)->bias_set(ids, vals, n, eos_before); });
}

// out[16]: the step's tokens; returns their count.
int q27_spec_step(void* m, int32_t* out) {
  int n = -1;
  if (int rc = guard([&] { n = static_cast<Qwen4Model*>(m)->spec_step(out); }); rc != 0) return rc;
  return n;
}

// ahead 0: do not launch the next step before returning.
int q27_spec_step2(void* m, int32_t* out, int ahead) {
  int n = -1;
  if (int rc = guard([&] { n = static_cast<Qwen4Model*>(m)->spec_step(out, ahead != 0); }); rc != 0) return rc;
  return n;
}

// The drafter of the next steps (Qwen4 only, Qwen4Model::spec_set_drafter): kind 0 none, 1 MTP, 2 DFlash 2; D drafts.
int q27_spec_set_drafter(void* m, int kind, int D) {
  return guard([&] { static_cast<Qwen4Model*>(m)->spec_set_drafter(kind, D); });
}

// Rows of a step's verify block with the drafter set, and of the step the last q27_spec_step returned.
int q27_spec_block(void* m) { return static_cast<Qwen4Model*>(m)->spec_block(); }
int q27_last_step_block(void* m) { return static_cast<Qwen4Model*>(m)->last_step_block(); }

// The server's engine process (frontend/worker.py): MAX_SEQS - 1 parking areas (Qwen4Model::seq_*), which hold
// the prefix cache (q27_checkpoint, q27_seq_suspend, q27_prefix_begin with its planned checkpoints `at`,
// q27_cache_grow; Qwen4Model's checkpoints), batched steps of up to MAX_SEQS sequences, no KV loans.
int q27_park_slots(void* m) { return static_cast<Qwen4Model*>(m)->park_slots(); }
int q27_seq_park(void* m, int* area) {
  return guard([&] { *area = static_cast<Qwen4Model*>(m)->seq_park(); });
}
int q27_seq_unpark(void* m, int area) {
  return guard([&] { static_cast<Qwen4Model*>(m)->seq_unpark(area); });
}
int q27_seq_swap(void* m, int area) {
  return guard([&] { static_cast<Qwen4Model*>(m)->seq_swap(area); });
}
int q27_seq_drop(void* m, int area) {
  return guard([&] { static_cast<Qwen4Model*>(m)->seq_drop(area); });
}
int q27_seq_suspend(void* m, int area) {
  return guard([&] { static_cast<Qwen4Model*>(m)->seq_suspend(area); });
}
// Batched steps (Qwen4Model::spec_step_lanes): lanes[n] (-1: the running sequence, else a parking area); out[16 z ..]
// lane z's tokens, counts[z] their number. q27_spec_draft_lanes first for masked lanes (chain[16 z ..]: lane z's
// verify tokens, then -1).
int q27_max_lanes(void* m) { return static_cast<Qwen4Model*>(m)->max_lanes(); }
int q27_spec_step_lanes(void* m, const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  return guard([&] { static_cast<Qwen4Model*>(m)->spec_step_lanes(lanes, n, out, counts); });
}
int q27_spec_draft_lanes(void* m, const int32_t* lanes, int n, int32_t* chain) {
  return guard([&] { static_cast<Qwen4Model*>(m)->spec_draft_lanes(lanes, n, chain); });
}
// Rows of lane z's block in the last q27_spec_step_lanes (0: no such lane), its drafts.
int q27_last_lane_block(void* m, int z) { return static_cast<Qwen4Model*>(m)->last_lane_block(z); }
int q27_last_lane_draft(void* m, int z) { return std::max(0, static_cast<Qwen4Model*>(m)->last_lane_block(z) - 1); }
int q27_prefix_begin(void* m, const int32_t* ids, int n, const int32_t* at, int nat, int spec, int* cached) {
  (void)spec;  // (every checkpoint has the drafters' context)
  return guard([&] { *cached = static_cast<Qwen4Model*>(m)->prefix_begin(ids, n, at, nat); });
}
int q27_checkpoint(void* m) {
  return guard([&] { static_cast<Qwen4Model*>(m)->checkpoint(); });
}
int q27_cache_grow(void* m, int n, int* added) {
  return guard([&] { *added = static_cast<Qwen4Model*>(m)->cache_grow(n); });
}
int q27_cache_stats(void* m, int64_t* out) {
  return guard([&] { static_cast<Qwen4Model*>(m)->cache_stats(out); });
}
int q27_memory_report(void* m, char* buf, int cap) {
  std::string r;
  if (guard([&] { r = static_cast<Qwen4Model*>(m)->memory_report(); }) != 0) return -1;
  if (cap > 0) {
    const size_t n = std::min(r.size(), size_t(cap - 1));
    memcpy(buf, r.data(), n);
    buf[n] = 0;
  }
  return int(r.size());
}
int q27_device_memory(void* m, int64_t* out) {
  return guard([&] { static_cast<Qwen4Model*>(m)->device_memory(out); });
}
int q27_kv_lend(void*, int64_t, int* id) {
  *id = -1;
  return 0;
}
int q27_kv_unlend(void*, int) { return 0; }
int64_t q27_kv_lent(void*) { return 0; }

// The drafters loaded: bit 0 the MTP, bit 1 DFlash 2.
int q27_has_draft(void* m) {
  auto* model = static_cast<Qwen4Model*>(m);
  return (model->has_mtp() ? 1 : 0) | (model->has_dflash() ? 2 : 0);
}

// Tests: the residual streams after layer `layer` (kLayers: the lm_head's input) for n tokens (Qwen4Model::forward_hidden).
int q27t_qwen4_hidden(void* m, const int32_t* ids, int n, int layer, float* out) {
  return guard([&] { static_cast<Qwen4Model*>(m)->forward_hidden(ids, n, layer, out); });
}


// Images (Qwen4Model::mm_*), libq27.so's signatures: spans [n][3] = (start, gh, gw) of the request (after q27_reset /
// q27_prefix_begin), the vision tower on image i (pixels [4 * gh * gw][1536] fp32, or the resized image [32 * gh][32 *
// gw][3] uint8 with norm = mean[3], std[3]), a video's frame pairs, the embeddings [gh * gw][2048] BF16 (tests).
int q27_has_vision(void* m) { return static_cast<Qwen4Model*>(m)->has_vision() ? 1 : 0; }
int q27_mm_set(void* m, const int32_t* spans, int n) {
  return guard([&] { static_cast<Qwen4Model*>(m)->mm_set(spans, n); });
}
int q27_mm_place(void* m, int i, int n, int row) {
  return guard([&] { static_cast<Qwen4Model*>(m)->mm_place(i, n, row); });
}
int q27_mm_encode(void* m, int i, const float* pixels) {
  return guard([&] {
    VisionPixels px;
    px.patches = pixels;
    static_cast<Qwen4Model*>(m)->mm_encode(i, &px);
  });
}
int q27_mm_encode_rgb(void* m, int i, const uint8_t* rgb, const float* norm) {
  return guard([&] {
    const VisionPixels px = rgb_pixels(rgb, norm);
    static_cast<Qwen4Model*>(m)->mm_encode(i, &px);
  });
}
int q27_mm_encode_frames(void* m, int i, int n, const uint8_t* const* frames, const float* norm) {
  return guard([&] {
    std::vector<VisionPixels> px(std::max(n, 0));
    for (int k = 0; k < n; k++) {
      px[k] = rgb_pixels(frames[2 * k], norm);
      px[k].rgb2 = frames[2 * k + 1];
    }
    static_cast<Qwen4Model*>(m)->mm_encode(i, px.data(), n);
  });
}
int q27_mm_embeds(void* m, int i, bf16* out) {
  return guard([&] { static_cast<Qwen4Model*>(m)->mm_embeds(i, out); });
}
int q27_mm_put(void* m, int i, const bf16* in) {
  return guard([&] { static_cast<Qwen4Model*>(m)->mm_put(i, in); });
}
// The width of an image embedding row (q27lib's mm_embeds / mm_put).
int q27_mm_dim(void*) { return Qwen4Model::M::kHidden; }

}  // extern "C"

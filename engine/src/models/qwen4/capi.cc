// C ABI of libqwen4.so, the Qwen4 library. The engine entry points carry the same names and arguments as libq27.so's
// (engine/python/q27lib.py drives either), so far the ones golden.py uses; the model-independent entry points (the
// last error, videos, the shared kernels' wrappers) are common/capi.cc.
#include <cstring>

#include "capi.h"
#include "common.h"
#include "model.h"

using namespace q27;
using namespace q27::capi;

extern "C" {

// model_dir: the model GGUF (or its directory); kv_type: 0 (f16 KV, the only one so far); draft_dir: the drafters,
// comma-separated (the MTP GGUF or its directory, a DFlash 2 drafter's directory), null / empty: none.
void* q27_create(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir) {
  Qwen4Model* m = nullptr;
  guard([&] {
    Q27_CHECK(kv_type == 0, "qwen4: only the default KV type (f16) so far");
    m = new Qwen4Model(model_dir, max_tokens > 0 ? max_tokens : 32768, prefill_chunk > 0 ? prefill_chunk : 1024,
                       draft_dir ? draft_dir : "");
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
  return guard([&] {
    Q27_CHECK(!spec, "qwen4: no draft model");
    *done = static_cast<Qwen4Model*>(m)->prefill(ids, n, budget);
  });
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

// Speculative decoding (Qwen4Model::spec_begin / spec_step), libq27.so's signature: greedy or sampling (temperature,
// top_k, top_p, min_p, seed) so far; penalties, logprobs, masks, until and bias must be off; uniform is unused (the
// first token's uniform comes from the seed); ignore_eos: the steps do not stop at an end-of-sequence id either way,
// the caller stops.
int q27_spec_begin(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                   float uniform, int max_new, float min_p, float presence, float frequency, int logprobs,
                   int32_t* out, int masked, int until, int biased, int ignore_eos) {
  return guard([&] {
    (void)uniform, (void)ignore_eos;
    Q27_CHECK(presence == 0.f && frequency == 0.f && logprobs < 0 && !masked && until < 0 && !biased,
              "qwen4: spec_begin without penalties, logprobs, masks, until or bias so far");
    *out = static_cast<Qwen4Model*>(m)->spec_begin(ids, n, temperature, top_k, top_p, min_p, seed, max_new);
  });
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

// The drafters loaded: bit 0 the MTP, bit 1 DFlash 2.
int q27_has_draft(void* m) {
  auto* model = static_cast<Qwen4Model*>(m);
  return (model->has_mtp() ? 1 : 0) | (model->has_dflash() ? 2 : 0);
}

// Tests: the residual streams after layer `layer` (kLayers: the lm_head's input) for n tokens (Qwen4Model::forward_hidden).
int q27t_qwen4_hidden(void* m, const int32_t* ids, int n, int layer, float* out) {
  return guard([&] { static_cast<Qwen4Model*>(m)->forward_hidden(ids, n, layer, out); });
}

}  // extern "C"

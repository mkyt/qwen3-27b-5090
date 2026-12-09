"""ctypes binding of the engine libraries (libq27.so / q27.dll: Qwen3.8-27B): the engine (Engine) and the kernel wrappers
used by the tests (call)."""

import array
import ctypes
import json
import os
import sys

# One engine library per model architecture (Phase M), picked by the checkpoint's config.json model_type.
MODEL_LIBS = {"qwen3_5": "q27", "qwen4_moe": "qwen4"}  # Qwen3.8-27B, Qwen4-35B-A3B
# A GGUF file's general.architecture -> the model_type it stands for (a GGUF has no config.json).
GGUF_ARCHS = {"qwen35": "qwen3_5", "qwen4exp": "qwen4_moe"}
DEFAULT_MODEL_TYPE = "qwen3_5"   # the kernel tests and a model directory without config.json
# Windows: the CMake build in engine/build (cmake -S engine -B engine/build); Linux: the dev image's /build.
_DEFAULT_DIR = (os.path.join(os.path.dirname(__file__), "../build") if os.name == "nt" else "/build/engine")


_WARNED = set()


def env(name, default=None):
    """An environment switch of the shared runtime (QJET_*): QJET_X, else its old name Q27_X with a one-time
    deprecation warning on stderr (the engine's qjet_env does the same for the switches it reads)."""
    v = os.environ.get(name)
    if v is not None:
        return v
    old = "Q27_" + name.removeprefix("QJET_")
    v = os.environ.get(old)
    if v is None:
        return default
    if old not in _WARNED:
        _WARNED.add(old)
        print(f"{old} is deprecated, use {name} (the old name will be removed)", file=sys.stderr)
    return v


def _file_name(name):
    return f"{name}.dll" if os.name == "nt" else f"lib{name}.so"


def gguf_architecture(path):
    """general.architecture of a GGUF file (llama.cpp writes it as the first key), else None."""
    import struct
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4 + 8 + 8)  # version, tensor count, key count
            (n,) = struct.unpack("<Q", f.read(8))
            key = f.read(n).decode("utf-8", "replace")
            (vtype,) = struct.unpack("<I", f.read(4))
            if key != "general.architecture" or vtype != 8:  # (8: a string)
                return None
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")
    except (OSError, struct.error):
        return None


def model_type(model_dir):
    """config.json's model_type of a model directory, or what a GGUF file's architecture stands for (None without
    either)."""
    if str(model_dir).endswith(".gguf"):
        return GGUF_ARCHS.get(gguf_architecture(model_dir))
    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            return json.load(f).get("model_type")
    except (OSError, ValueError):
        return None


def library_path(model_dir=None):
    """The engine library for a model directory (None: the default model). QJET_LIB names the library file for every
    model, or a directory that holds the models' libraries."""
    mt = (model_type(model_dir) if model_dir else None) or DEFAULT_MODEL_TYPE
    if mt not in MODEL_LIBS:
        raise RuntimeError(f"{model_dir}: no engine library for model_type {mt!r} (supported: {', '.join(MODEL_LIBS)})")
    path = env("QJET_LIB")
    if path and not os.path.isdir(path):
        return path
    return os.path.join(path or _DEFAULT_DIR, _file_name(MODEL_LIBS[mt]))


LIB_PATH = None  # the library loaded (lib())
# Draft vocabulary of the DFlash2 candidates (tools/draft_vocab.py); Q27_DRAFT_VOCAB=none: the full vocabulary.
DRAFT_VOCAB = os.path.join(os.path.dirname(__file__), "../../bench/draft-vocab/vocab-128k.txt")
# Draft vocabulary of the Qwen4 MTP drafts (QWEN4_MTP_VOCAB).
MTP_VOCAB = os.path.join(os.path.dirname(__file__), "../../bench/draft-vocab/vocab-64k.txt")

P, I, I64, F, SZ = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float, ctypes.c_size_t
SIGNATURES = {
    "q27_create": ([ctypes.c_char_p, I, I, I, ctypes.c_char_p], P),
    "q27_plan": ([ctypes.c_char_p, I, I, I, ctypes.c_char_p, I64, I64], P),
    "q27_spec_begin": ([P, P, I, F, I, F, ctypes.c_uint64, F, I, F, F, F, I, P, I, I, I, I], I),
    "q27_spec_draft": ([P, P], I),
    "q27_spec_set_masked": ([P, I], I),
    "q27_spec_draft_lanes": ([P, P, I, P], I),
    "q27_mask_rows": ([P, P, P], P),
    "q27_spec_step": ([P, P], I),
    "q27_spec_step2": ([P, P, I], I),
    "q27_prefill": ([P, P, I, I, I, P], I),
    "q27_park_slots": ([P], I),
    "q27_seq_park": ([P, P], I),
    "q27_seq_unpark": ([P, I], I),
    "q27_seq_swap": ([P, I], I),
    "q27_seq_drop": ([P, I], I),
    "q27_seq_suspend": ([P, I], I),
    "q27_kv_lend": ([P, I64, P], I),
    "q27_kv_unlend": ([P, I], I),
    "q27_kv_lent": ([P], I64),
    "q27_has_draft": ([P], I),
    "q27_spec_block": ([P], I),
    "q27_last_step_block": ([P], I),
    "q27_last_lane_block": ([P, I], I),
    "q27_last_lane_draft": ([P, I], I),
    "q27_spec_set_draft_rows": ([P, I], I),
    "q27_spec_set_block": ([P, I, I], I),
    "q27_max_lanes": ([P], I),
    "q27_max_tokens": ([P], I),
    "q27_spec_step_lanes": ([P, P, I, P, P], I),
    "q27_spec_stats": ([P, P], I),
    "q27_prefix_begin": ([P, P, I, P, I, I, P], I),
    "q27_checkpoint": ([P], I),
    "q27_cache_stats": ([P, P], I),
    "q27_cache_grow": ([P, I, P], I),
    "q27_memory_report": ([P, ctypes.c_char_p, I], I),
    "q27_device_memory": ([P, P], I),
    "q27_has_vision": ([P], I),
    "q27_mm_set": ([P, P, I], I),
    "q27_mm_place": ([P, I, I, I], I),
    "q27_mm_encode": ([P, I, P], I),
    "q27_mm_encode_rgb": ([P, I, P, P], I),
    "q27_mm_encode_frames": ([P, I, I, P, P], I),
    "q27_video_probe": ([P, I64, P], I),
    "q27_video_frames": ([P, I64, P, I, I, I, I, P, P], I),
    "q27_video_memory": ([P, I64, I, I, I, I, P], I),
    "q27_mm_embeds": ([P, I, P], I),
    "q27_mm_put": ([P, I, P], I),
    "q27_mm_dim": ([P], I),
    "q27_debug_kv": ([P, I, I, I, P], I),
    "q27_debug_ssm": ([P, I, P], I),
    "q27t_skinny_bf16": ([I, I, I, P, P, P, P, SZ], I),
    "q27t_gemm_bf16": ([I, I, I, P, P, P], I),
    "q27t_vision_pixels": ([P, P, P, I, I, P], I),
    "q27t_gemm_bf16_ex": ([I, I, I, P, P, F, P, F, P], I),
    "q27t_gdn_verify": ([P, I, I, P, P, P, P, P, P] + [P] * 8 + [P, P, P, P, P, P, I, P, F, P, P, F, I], I),
    "q27t_topk_rows": ([P, I, I, I, P, P], I),
    "q27_destroy": ([P], None),
    "q27_reset": ([P], I),
    "q27_pos": ([P], I),
    "q27_forward_topk": ([P, P, I, I, P, P], I),
    "q27_forward_last_topk": ([P, P, I, I, P, P], I),
    "q27_verify": ([P, P, I, I, P, P], I),
    "q27_commit": ([P, I], I),
    "q27_mtp_draft": ([P, I, I, P], I),
    "q27_dflash_draft": ([P, I, P], I),
    "q27_spec_set_drafter": ([P, I, I], I),
    "q27_forward_sample": ([P, P, I, F, I, F, ctypes.c_uint64, F, F, F, I, P, I, I], I),
    "q27_bias_set": ([P, P, P, I, I], I),
    "q27_logprobs": ([P, I, P, P, P, P], I),
    "q27_penalty_init": ([P, P, I], I),
    "q27_profile_dump": ([P], I),
    "q27_configure": ([P], I),
    "q27_last_error": ([], ctypes.c_char_p),
    "q27t_last_us": ([], F),
    "q27t_rmsnorm": ([P, P, I, I, F, I, P], I),
    "q27t_embed_gather": ([P, P, I, I, P], I),
    "q27t_quant_fp4": ([P, I, I, F, P, P], I),
    "q27t_quant_fp8": ([P, I64, F, P], I),
    "q27t_silu_mul": ([P, P, I64, P], I),
    "q27t_linear_bf16": ([P, P, I, I, I, P], I),
    "q27t_swizzle_sf": ([P, I, I, P], I),
    "q27t_swizzle_sf_glu": ([P, I, I, P, I], I),
    "q27t_sf_bytes": ([I64, I64], I64),
    "q27t_gemm_fp4": ([I, I, I, P, P, P, P, F, P, F, P], I),
    "q27t_gemm_fp8": ([I, I, I, P, P, F, P, F, P], I),
    "q27t_gemm_fp4_glu": ([I, I, I, P, P, P, P, F, F, F, P, P], I),
    "q27t_skinny_fp4_a4x2": ([I, I, I, P, P, P, P, F, P], I),
    "q27t_quant_fp4x2": ([P, P, I, I, F, F, P, P], I),
    "q27t_skinny_fp4": ([I, I, I, P, P, P, P, F, P, F, P, P, SZ], I),
    "q27t_skinny_fp4_x2": ([I, I, I, P, P, P, P, F, P, P, P, SZ, I], I),
    "q27t_skinny_fp8": ([I, I, I, P, P, F, P, F, P, P, SZ], I),
    "q27t_gemm_fp8_scaled": ([I, I, I, P, P, P, P, P, F, P], I),
    "q27t_skinny_fp8_scaled": ([I, I, I, P, P, P, P, P, F, P, P, SZ], I),
    "q27t_quant_fp8_rows": ([P, I64, I, I, P, P], I),
    "q27t_silu_mul_quant_fp8_rows": ([P, P, I64, I, I, P, P], I),
    "q27t_quant_q8_1": ([P, I64, I, I, P, P], I),
    "q27t_gg_tile": ([P, I, I, I, I64, P], I),
    "q27t_gg_tiled_bytes": ([I, I64, I64], I64),
    "q27t_skinny_gg": ([I, I, I, I, P, P, P, P, F, P, P, SZ], I),
    "q27t_gemm_gg": ([I, I, I, I, P, P, P, P, F, P], I),
    "q27t_gg_dequant": ([I, P, I, I, I64, P], I),
    "q27t_quant_q8_1_vtiled": ([P, I64, I, P, P], I),
    "q27t_silu_mul_quant_q8_1": ([P, P, I64, I, I, P, P], I),
    "q27t_rmsnorm_quant_q8_1": ([P, P, I, F, P, P, P], I),
    "q27t_rmsnorm_quant_rows": ([P, P, I, F, P, P, P], I),
    "q27t_dequant_fp8_rows": ([P, P, I, I, P], I),
    "q27t_bench_gemm": ([I, I, I, I, I, P, P, P, P, I64, I64, I, I, P, P, SZ, P], I),
    "q27t_bench_gg": ([I, I, I, I, P, P, P, I64, I, I, P, P, SZ, P], I),
    "q27t_gdn_prep": ([P, P, P, P, P, P, P, I, P, P, P, P, P], I),
    "q27t_gdn_recurrent": ([P, P, P, P, P, I, P, P], I),
    "q27t_gdn_chunked": ([P, P, P, P, P, I, I, P, P, P], I),
    "q27t_gdn_chunk_ws_bytes": ([I], SZ),
    "q27t_gdn_gated_norm": ([P, P, P, I, F, P, P, F], I),
    "q27t_gdn_decode_prep": ([P, P, P, P, P, P, P, P, P, P, P], I),
    "q27t_gdn_decode": ([P, P, P, P, P, P, P, P, P, P, F, P, P, F], I),
    "q27t_rmsnorm_quant": ([P, P, I, F, P, I, F, P, P], I),
    "q27t_silu_mul_quant_fp4": ([P, P, I64, I, I, F, P, P], I),
    "q27t_silu_mul_quant_fp4_bf16": ([P, P, I64, I, I, F, P, P], I),
    "q27t_silu_mul_quant_fp4_glu": ([P, I, I, F, F, F, P, P], I),
    "q27t_silu_mul_quant_fp4_glu_bf16": ([P, I, I, F, F, F, P, P], I),
    "q27t_gemm_fp4_bf16": ([I, I, I, P, P, P, P, F, P], I),
    "q27t_linear_bf16_pair": ([P, P, P, I, I, I, P, P], I),
    "q27t_norm_linear_bf16_pair": ([P, P, F, P, P, I, P, P, P, P], I),
    "q27t_attn_prep": ([P, P, P, P, P, I, I, P, P, I, P, P], I),
    "q27t_attention": ([P, P, I, I, P, P, I, P, P, P, SZ], I),
    "q27t_attention_decode": ([P, P, I, I, P, P, I, P, P, P, SZ], I),
    "q27t_logsoftmax_topk": ([P, I, I, I, P, P], I),
    "q27t_sample": ([P, I, I, F, I, F, P, P, F, P, F, F], I),
}

_lib = None


def lib(model_dir=None):
    """The engine library, loaded on the first call: the one for model_dir (library_path). One library per process:
    a later model_dir that needs another one raises."""
    global _lib, LIB_PATH
    if _lib is not None:
        if model_dir and library_path(model_dir) != LIB_PATH:
            raise RuntimeError(f"{model_dir} needs {library_path(model_dir)}, but {LIB_PATH} is loaded")
        return _lib
    LIB_PATH = library_path(model_dir)
    _lib = ctypes.CDLL(LIB_PATH)
    for name, (args, res) in SIGNATURES.items():
        try:
            fn = getattr(_lib, name)
        except AttributeError:  # an older build (QJET_LIB) without this entry point
            continue
        fn.argtypes, fn.restype = args, res
    return _lib


def _arg(x):
    if hasattr(x, "data_ptr"):
        return x.data_ptr()
    return x


def call(name, *args):
    """Calls a kernel wrapper; torch tensors are passed by data pointer. Raises on a CUDA / check error."""
    rc = getattr(lib(), name)(*map(_arg, args))
    if rc != 0:
        raise RuntimeError(f"{name}: {lib().q27_last_error().decode()}")


class KvFull(RuntimeError):
    """The KV pool cannot hold the running sequence's next positions (C API -2). Nothing ran for the failed
    part: free pages (park and suspend / drop another sequence) and retry. Engine.pos tells how far a
    prompt got."""


class Engine:
    """The engine: one running sequence, others parked (MAX_SEQS, Phase 6). Token ids are plain Python ints."""

    KV_TYPES = {"bf16": 0, "fp8": 1, "nvfp4": 2, "fp8k_nvfp4v": 3}

    def __init__(self, model_dir, max_tokens=32768, prefill_chunk=2048, kv_fp8=False, draft=None, kv_dtype=None):
        """kv_dtype: "bf16" | "fp8" | "nvfp4" | "fp8k_nvfp4v" (K FP8, V NVFP4) (default: kv_fp8 picks fp8 or bf16)."""
        self._create("q27_create", model_dir, max_tokens, prefill_chunk, kv_fp8, draft, kv_dtype)

    @classmethod
    def plan(cls, model_dir, free, total, max_tokens=32768, prefill_chunk=2048, kv_dtype="bf16", draft=None):
        """The memory plan of Engine(...) (with the same environment) on a device with `free` of `total` bytes free
        after the CUDA context, without CUDA: nothing is allocated or loaded. Its memory_report(), max_tokens,
        cache_stats() and device_memory() answer; close() it."""
        self = cls.__new__(cls)
        self._create("q27_plan", model_dir, max_tokens, prefill_chunk, False, draft, kv_dtype, int(free), int(total))
        return self

    def _create(self, fn, model_dir, max_tokens, prefill_chunk, kv_fp8, draft, kv_dtype, *extra):
        self.max_tokens = max_tokens
        self._masks = None
        if draft and "Q27_DRAFT_VOCAB" not in os.environ and os.path.exists(DRAFT_VOCAB):
            os.environ["Q27_DRAFT_VOCAB"] = os.path.abspath(DRAFT_VOCAB)
        if os.environ.get("Q27_DRAFT_VOCAB") == "none":
            os.environ["Q27_DRAFT_VOCAB"] = ""
        if draft and "QWEN4_MTP_VOCAB" not in os.environ and os.path.exists(MTP_VOCAB):
            os.environ["QWEN4_MTP_VOCAB"] = os.path.abspath(MTP_VOCAB)
        kv = self.KV_TYPES[kv_dtype] if kv_dtype else int(bool(kv_fp8))
        if not hasattr(lib(model_dir), fn):  # (Qwen4: no memory plan)
            raise RuntimeError(f"{fn}: not in {LIB_PATH}")
        self.h = getattr(lib(model_dir), fn)(str(model_dir).encode(), max_tokens, prefill_chunk, kv,
                                    str(draft).encode() if draft else None, *extra)
        if not self.h:
            raise RuntimeError(f"{fn}: {lib().q27_last_error().decode()}")
        self.max_tokens = lib().q27_max_tokens(self.h)  # (MAX_TOKENS_FIT=1 lowers it to what the VRAM fits)

    def close(self):
        if self.h:
            lib().q27_destroy(self.h)
            self.h = None

    def _check(self, rc, what):
        if rc == -2:
            raise KvFull(f"{what}: {lib().q27_last_error().decode()}")
        if rc != 0:
            raise RuntimeError(f"{what}: {lib().q27_last_error().decode()}")

    def reset(self):
        self._check(lib().q27_reset(self.h), "q27_reset")

    @property
    def pos(self):
        return lib().q27_pos(self.h)

    def forward_topk(self, ids, k=20):
        """Runs ids; returns per position a list of (token, logprob) for the k most likely next tokens."""
        n = len(ids)
        src = array.array("i", ids)
        out_i, out_l = array.array("i", bytes(4 * n * k)), array.array("f", bytes(4 * n * k))
        self._check(lib().q27_forward_topk(self.h, src.buffer_info()[0], n, k, out_i.buffer_info()[0],
                                           out_l.buffer_info()[0]), "q27_forward_topk")
        return [list(zip(out_i[p * k:(p + 1) * k], out_l[p * k:(p + 1) * k])) for p in range(n)]

    def forward_last_topk(self, ids, k=20):
        """Runs ids; returns (token, logprob) of the k most likely tokens after the last one (libqwen4 only)."""
        src = array.array("i", ids)
        out_i, out_l = array.array("i", bytes(4 * k)), array.array("f", bytes(4 * k))
        self._check(lib().q27_forward_last_topk(self.h, src.buffer_info()[0], len(ids), k, out_i.buffer_info()[0],
                                                out_l.buffer_info()[0]), "q27_forward_last_topk")
        return list(zip(out_i, out_l))

    def verify(self, ids, k=1):
        """Speculative verify (libqwen4 only): runs ids at the position without committing them; returns per token
        a list of (token, logprob) of the k most likely next tokens. commit(n) keeps the first n of them; any other
        call drops them."""
        n = len(ids)
        src = array.array("i", ids)
        out_i, out_l = array.array("i", bytes(4 * n * k)), array.array("f", bytes(4 * n * k))
        self._check(lib().q27_verify(self.h, src.buffer_info()[0], n, k, out_i.buffer_info()[0],
                                     out_l.buffer_info()[0]), "q27_verify")
        return [list(zip(out_i[p * k:(p + 1) * k], out_l[p * k:(p + 1) * k])) for p in range(n)]

    def commit(self, n):
        """Keeps the first n tokens of the last verify (libqwen4 only)."""
        self._check(lib().q27_commit(self.h, n), "q27_commit")

    def mtp_draft(self, next_token, d):
        """MTP drafts (libqwen4 with an MTP GGUF): the d greedy tokens after next_token."""
        out = array.array("i", bytes(4 * d))
        self._check(lib().q27_mtp_draft(self.h, next_token, d, out.buffer_info()[0]), "q27_mtp_draft")
        return list(out)

    def spec_set_drafter(self, kind, d):
        """The drafter of the next spec steps (libqwen4 only): kind "none", "mtp" or "dflash", d drafted tokens."""
        k = {"none": 0, "mtp": 1, "dflash": 2}[kind]
        self._check(lib().q27_spec_set_drafter(self.h, k, d), "q27_spec_set_drafter")

    def dflash_draft(self, anchor):
        """DFlash 2 drafts (libqwen4 with a DFlash 2 drafter): the 7 greedy tokens after anchor (the token after the
        last committed one)."""
        out = array.array("i", bytes(4 * 7))
        self._check(lib().q27_dflash_draft(self.h, anchor, out.buffer_info()[0]), "q27_dflash_draft")
        return list(out)

    def configure(self, **env):
        """Sets / clears (None) Q27_* environment switches and makes the engine re-read them (drops the
        captured decode graph). Compile-time switches still need another build."""
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        self._check(lib().q27_configure(self.h), "q27_configure")

    def profile_dump(self):
        """Prints the per-op GPU time since the last dump to stderr (needs Q27_PROFILE=1)."""
        self._check(lib().q27_profile_dump(self.h), "q27_profile_dump")

    def forward_sample(self, ids, temperature=0.0, top_k=20, top_p=1.0, seed=0, min_p=0.0, presence=0.0,
                       frequency=0.0, logprobs=-1, masked=False, biased=False):
        """Runs ids and returns the sampled next token (temperature <= 0: greedy). seed: the request's; the token at
        sequence index i is drawn by (seed, i), so the same seed gives the same tokens as spec_begin / spec_step
        (any drafter, depth or batch) and as earlier calls with it. presence / frequency:
        OpenAI's penalties by the sequence's output counts (penalty_init). logprobs >= 0: the token's logprobs
        with that many top entries are kept for logprobs(). masked: only the tokens row 0 of the grammar masks
        allows (mask_row). biased: the sequence's logit bias (bias_set) is added to the logits first."""
        src = array.array("i", ids)
        out = ctypes.c_int32()
        self._check(lib().q27_forward_sample(self.h, src.buffer_info()[0], len(ids), temperature, top_k, top_p,
                                             seed & (2**64 - 1), min_p, presence, frequency, logprobs, ctypes.byref(out),
                                             int(masked), int(biased)), "q27_forward_sample")
        return out.value

    def mask_row(self, i):
        """Grammar masks (structured output): (address, bytes) of row i of the pinned bitmasks the engine reads (bit
        t % 32 of 32-bit word t / 32: token t allowed). Row 8 z + j masks verify row j of lane z of a step (z = 0
        alone); forward_sample and spec_begin use row 0. Write them before the call that reads them."""
        if self._masks is None:
            words, rows = ctypes.c_int(), ctypes.c_int()
            base = lib().q27_mask_rows(self.h, ctypes.byref(words), ctypes.byref(rows))
            self._masks = (base, 4 * words.value, rows.value)
        base, size, rows = self._masks
        assert 0 <= i < rows
        return base + i * size, size

    def logprobs(self, lane=-1):
        """Logprobs of the tokens the last forward_sample / spec_begin / spec_step returned (lane -1), or of lane
        `lane` of the last spec_step_lanes: per token (logprob, [(id, logprob)] of the most likely entries, as many
        as the sampling asked for), the raw distribution (before the temperature, penalties and cuts). [] when the
        sampling asked for none."""
        top = ctypes.c_int()
        lp, ids, tlp = (ctypes.c_float * 16)(), (ctypes.c_int32 * 320)(), (ctypes.c_float * 320)()
        n = lib().q27_logprobs(self.h, lane, ctypes.byref(top), lp, ids, tlp)
        k = top.value
        return [(lp[i], list(zip(ids[20 * i:20 * i + k], tlp[20 * i:20 * i + k]))) for i in range(n)]

    def penalty_init(self, ids):
        """Sets the running sequence's penalty counts to its output so far (ids) before its first sampled
        token; forward_sample and the speculative steps count the tokens they output."""
        src = array.array("i", ids)
        self._check(lib().q27_penalty_init(self.h, src.buffer_info()[0], len(ids)), "q27_penalty_init")

    def bias_set(self, bias, eos_before=0):
        """Sets the running sequence's logit bias: {token id: value added to its logit} (at most 300 entries; {}:
        none), and min_tokens: the end-of-sequence ids are banned for the tokens at sequence positions below
        eos_before (0: none; the prompt's length + min_tokens). Used by the calls with biased=True; a parked sequence
        keeps its own."""
        ids = array.array("i", list(bias))
        vals = array.array("f", [float(v) for v in bias.values()])
        self._check(lib().q27_bias_set(self.h, ids.buffer_info()[0] if ids else None,
                                       vals.buffer_info()[0] if vals else None, len(ids), eos_before), "q27_bias_set")

    @property
    def has_masks(self):
        """Whether the library has grammar masks (structured output)."""
        return hasattr(lib(), "q27_mask_rows")

    @property
    def has_draft(self):
        return bool(lib().q27_has_draft(self.h))

    @property
    def spec_block(self):
        """Rows of a single sequence's speculative step: the last token and the drafted ones (DFlash2 8, DSpine up to
        16; batched steps take their lane's width, 2..16)."""
        return lib().q27_spec_block(self.h)

    @property
    def last_step_block(self):
        """Rows of the block of the step the last spec_step returned (the adaptive width: 8 or spec_block)."""
        return lib().q27_last_step_block(self.h)

    def spec_begin(self, ids, temperature=0.0, top_k=20, top_p=1.0, seed=0, uniform=0.5, max_new=0, min_p=0.0,
                   presence=0.0, frequency=0.0, logprobs=-1, masked=False, until=None, biased=False,
                   ignore_eos=False):
        """Speculative decoding: runs the prompt and returns the first token (also fills the draft context). seed:
        as forward_sample's (the same tokens with the same seed); uniform is unused.
        masked: grammar masks (mask_row; row 0 for the first token); each step is then spec_draft + spec_step.
        until: a token that ends a step as its last one (the end of the reasoning, before a forced output or a
        grammar; spec_set_masked clears it). biased: the sequence's logit bias (bias_set) on every step. ignore_eos:
        an end-of-sequence id does not end a step (it is fed like any token)."""
        src = array.array("i", ids)
        out = ctypes.c_int32()
        self._check(lib().q27_spec_begin(self.h, src.buffer_info()[0], len(ids), temperature, top_k, top_p,
                                         seed & (2**64 - 1), uniform, max_new, min_p, presence, frequency,
                                         logprobs, ctypes.byref(out), int(masked), -1 if until is None else until,
                                         int(biased), int(ignore_eos)),
                    "q27_spec_begin")
        return out.value

    def spec_draft(self):
        """A masked sequence's step, first part: drafts it and returns its spec_block verify tokens (the last token,
        then the drafted ones). Write mask rows 0.. (the grammar after each row's tokens), then spec_step verifies."""
        out = (ctypes.c_int32 * 16)()
        self._check(lib().q27_spec_draft(self.h, out), "q27_spec_draft")
        return [t for t in out[:self.spec_block] if t >= 0]  # (Qwen4: -1 past a step drafted shorter)

    def spec_set_masked(self, area=None):
        """Grammar masks for a decoding sequence (None: the running one, else a parking area) from its next step on,
        as spec_begin(masked=True) would have set (a step launched ahead is dropped)."""
        self._check(lib().q27_spec_set_masked(self.h, -1 if area is None else area), "q27_spec_set_masked")

    def spec_draft_lanes(self, lanes):
        """spec_draft for a batched step with masked lanes (spec_step_lanes follows): per lane its verify tokens (its
        block's rows: the host's mask rows of lane z are 16 z ..)."""
        n = len(lanes)
        src = (ctypes.c_int32 * n)(*[-1 if a is None else a for a in lanes])
        out = (ctypes.c_int32 * (16 * n))()
        self._check(lib().q27_spec_draft_lanes(self.h, src, n, out), "q27_spec_draft_lanes")
        return [[t for t in out[16 * z:16 * z + 16] if t >= 0] for z in range(n)]

    def spec_step(self, ahead=True):
        """One draft + verify step; returns the new tokens (1..spec_block). ahead=False: the next step is not launched
        before returning (the caller switches to another sequence next)."""
        out = (ctypes.c_int32 * 16)()
        n = lib().q27_spec_step2(self.h, out, int(ahead)) if not ahead else lib().q27_spec_step(self.h, out)
        if n < 0:
            self._check(n, "q27_spec_step")
        return list(out[:n])

    @property
    def max_lanes(self):
        """Sequences a batched step can run (MAX_SEQS with a draft model; 0 / 1: no batched steps)."""
        return lib().q27_max_lanes(self.h)

    def spec_step_lanes(self, lanes):
        """One batched speculative step (P6-10) of the decoding sequences `lanes` (None: the running one, else
        a parking area): the same tokens as a spec_step of each. Returns their new tokens (lists of 1..16)."""
        n = len(lanes)
        src = (ctypes.c_int32 * n)(*[-1 if a is None else a for a in lanes])
        out, counts = (ctypes.c_int32 * (16 * n))(), (ctypes.c_int32 * n)()
        self._check(lib().q27_spec_step_lanes(self.h, src, n, out, counts), "q27_spec_step_lanes")
        return [list(out[16 * z:16 * z + counts[z]]) for z in range(n)]

    def last_lane_block(self, z):
        """Rows of lane z's block in the last spec_step_lanes (0 for builds without the entry)."""
        return lib().q27_last_lane_block(self.h, z) if hasattr(lib(), "q27_last_lane_block") else 0

    def last_lane_draft(self, z):
        """Draft rows of lane z in the last spec_step_lanes (more than last_lane_block in a cut step, Q27_SPEC_CUT)."""
        return lib().q27_last_lane_draft(self.h, z)

    def spec_set_draft_rows(self, rows):
        """Tests of cut steps: the running sequence's single steps draft `rows` (0: as many as they verify) and verify
        the first rows of them (spec_set_block)."""
        self._check(lib().q27_spec_set_draft_rows(self.h, rows), "q27_spec_set_draft_rows")

    def spec_set_block(self, area, block):
        """Pins a decoding sequence's verify width (area None: the running one) for its single and batched steps."""
        self._check(lib().q27_spec_set_block(self.h, -1 if area is None else area, block), "q27_spec_set_block")

    def prefill(self, ids, budget, spec=False):
        """Prompt chunks of ids (the rest of the prompt) while more than one prefill chunk is left, at least
        `budget` tokens; returns the tokens run. The rest goes to forward_sample / spec_begin (spec: the latter)."""
        src = array.array("i", ids)
        out = ctypes.c_int()
        self._check(lib().q27_prefill(self.h, src.buffer_info()[0], len(ids), budget, int(spec), ctypes.byref(out)),
                    "q27_prefill")
        return out.value

    @property
    def park_slots(self):
        """Parking areas for other sequences (MAX_SEQS - 1)."""
        return lib().q27_park_slots(self.h)

    def seq_park(self):
        """Parks the running sequence; returns its area (the engine then has no sequence)."""
        out = ctypes.c_int()
        self._check(lib().q27_seq_park(self.h, ctypes.byref(out)), "q27_seq_park")
        return out.value

    def seq_unpark(self, area):
        """Drops the running sequence (if any) and resumes the one parked in `area`."""
        self._check(lib().q27_seq_unpark(self.h, area), "q27_seq_unpark")

    def seq_swap(self, area):
        """Parks the running sequence in `area` and resumes the one that was there."""
        self._check(lib().q27_seq_swap(self.h, area), "q27_seq_swap")

    def seq_drop(self, area):
        """Gives the pages of the sequence parked in `area` back."""
        self._check(lib().q27_seq_drop(self.h, area), "q27_seq_drop")

    def kv_lend(self, nbytes):
        """Lends `nbytes` of device memory out of the KV pool (video decoding); returns the loan id, or -1 when the
        pool cannot spare it (or is not VMM). Return it with kv_unlend."""
        out = ctypes.c_int()
        self._check(lib().q27_kv_lend(self.h, int(nbytes), ctypes.byref(out)), "q27_kv_lend")
        return out.value

    def kv_unlend(self, loan):
        self._check(lib().q27_kv_unlend(self.h, loan), "q27_kv_unlend")

    def kv_lent(self):
        """Bytes of the KV pool on loan now."""
        return lib().q27_kv_lent(self.h)

    def seq_suspend(self, area):
        """Saves the sequence parked in `area` as a prefix cache checkpoint, then drops it."""
        self._check(lib().q27_seq_suspend(self.h, area), "q27_seq_suspend")

    def prefix_begin(self, ids, at=(), spec=False):
        """Prefix cache (STATE_HOST_CACHE > 0): resets the sequence and restores the deepest cached prefix of
        ids; returns its length. Run ids[cached:] next (forward_sample, or spec_begin when spec); that prefill
        saves checkpoints at the positions in `at` (and at CHECKPOINT_INTERVAL multiples)."""
        src, pts = array.array("i", ids), array.array("i", sorted(at) or [0])
        out = ctypes.c_int()
        self._check(lib().q27_prefix_begin(self.h, src.buffer_info()[0], len(ids), pts.buffer_info()[0], len(at),
                                           int(spec), ctypes.byref(out)), "q27_prefix_begin")
        return out.value

    def checkpoint(self):
        """Saves a checkpoint of the sequence so far (e.g. after a generation)."""
        self._check(lib().q27_checkpoint(self.h), "q27_checkpoint")

    def cache_grow(self, n=1):
        """Allocates up to n more pinned state slots of the prefix cache (not allocated at startup; about 80 ms each
        on WSL2); returns how many (0: all are)."""
        out = ctypes.c_int()
        self._check(lib().q27_cache_grow(self.h, n, ctypes.byref(out)), "q27_cache_grow")
        return out.value

    def cache_stats(self):
        out = (ctypes.c_int64 * 24)()  # (room to spare: a library that writes fewer leaves the rest 0)
        self._check(lib().q27_cache_stats(self.h, out), "q27_cache_stats")
        keys = ("lookups", "hits", "prompt_tokens", "cached_tokens", "saved", "evicted", "checkpoints", "free_pages",
                "checkpoint_only_pages", "pool_pages", "park_pages", "slots_allocated", "ram_pages", "moved_to_ram",
                "back_from_ram", "pool_mapped_pages", "experts_lent_mib", "staging_lent_mib")
        return dict(zip(keys, out))

    def memory_report(self):
        """The memory pools: {"pools": [{"name", "host", "bytes", "items": [(what, bytes)]}], "slots": state cache
        slots, "checkpoint_bytes": bytes of one, "kv_page_bytes" (Qwen4)}. Fixed once the engine is created (with
        QWEN4_EXPERTS_LEND, cache_stats' pool_mapped_pages and experts_lent_mib give the KV pool and experts now)."""
        cap = 1 << 20
        while True:
            buf = ctypes.create_string_buffer(cap)
            n = lib().q27_memory_report(self.h, buf, cap)
            if n < 0:
                raise RuntimeError(f"q27_memory_report: {lib().q27_last_error().decode()}")
            if n < cap:
                break
            cap = n + 1
        pools, out = {}, {"pools": [], "slots": 0, "checkpoint_bytes": 0}
        for line in buf.value.decode().splitlines():
            f = line.split("\t")
            if f[0] == "pool":
                pools[f[1]] = {"name": f[1], "host": f[2] == "1", "bytes": int(f[3]), "items": []}
                out["pools"].append(pools[f[1]])
            elif f[0] == "item":
                pools[f[1]]["items"].append((f[2], int(f[3])))
            elif f[0] == "slots":
                out["slots"], out["checkpoint_bytes"] = int(f[1]), int(f[2])
            elif f[0] == "kvpage":  # (Qwen4: one KV page's bytes)
                out["kv_page_bytes"] = int(f[1])
        return out

    def device_memory(self):
        """{"free", "total"} device bytes now (cudaMemGetInfo), "free_at_start" (before the pools), "budget"."""
        out = (ctypes.c_int64 * 4)()
        self._check(lib().q27_device_memory(self.h, out), "q27_device_memory")
        return dict(zip(("free", "total", "free_at_start", "budget"), out))

    @property
    def has_vision(self):
        return bool(lib().q27_has_vision(self.h))

    @property
    def mm_dim(self):
        """Width of an image embedding row (the language model's hidden size)."""
        return lib().q27_mm_dim(self.h) if hasattr(lib(), "q27_mm_dim") else 5120

    def mm_set(self, spans):
        """Images of this request (after reset / prefix_begin): spans [(start, gh, gw)] with the merged grid."""
        flat = array.array("i", [v for sp in spans for v in sp] or [0])
        self._check(lib().q27_mm_set(self.h, flat.buffer_info()[0], len(spans)), "q27_mm_set")

    def mm_place(self, i, n, row):
        """Rows of the image table for images i .. i + n - 1 from `row` on, in order (mm_set places the images in
        order while they fit; more image tokens than IMAGE_TOKENS: the caller places each prompt chunk's images,
        reusing the rows of earlier ones, and encodes them before running the chunk)."""
        self._check(lib().q27_mm_place(self.h, i, n, row), "q27_mm_place")

    def mm_encode(self, i, pixel_values):
        """Runs the vision tower on image i: pixel_values [4 * gh * gw, 1536] (float32, numpy or CPU torch)."""
        import numpy as np

        pv = np.ascontiguousarray(np.asarray(pixel_values, dtype=np.float32))
        self._check(lib().q27_mm_encode(self.h, i, pv.ctypes.data), "q27_mm_encode")

    def mm_encode_rgb(self, i, rgb, norm):
        """Runs the vision tower on image i from the resized image: rgb [32 * gh][32 * gw][3] uint8 bytes, norm
        mean[3] + std[3] (the server's image processor; normalized and arranged into patches on the device)."""
        self._check(lib().q27_mm_encode_rgb(self.h, i, rgb, (ctypes.c_float * 6)(*norm)), "q27_mm_encode_rgb")

    def mm_encode_frames(self, i, frames, norm):
        """Runs the vision tower on a video's frame pairs, images i .. i + len(frames) // 2 - 1 (one grid): frames
        the resized frames as in mm_encode_rgb (bytes), two per pair, in order. Batched into few passes."""
        n = len(frames) // 2
        ptrs = (ctypes.c_char_p * (2 * n))(*frames[:2 * n])
        self._check(lib().q27_mm_encode_frames(self.h, i, n, ptrs, (ctypes.c_float * 6)(*norm)),
                    "q27_mm_encode_frames")

    def mm_embeds(self, i, rows):
        """Embeddings of image i as a uint16 (BF16 bits) numpy array [rows, hidden] (5120; Qwen4 2048)."""
        import numpy as np

        out = np.empty((rows, self.mm_dim), dtype=np.uint16)
        self._check(lib().q27_mm_embeds(self.h, i, out.ctypes.data), "q27_mm_embeds")
        return out

    def mm_put(self, i, embeds):
        """Replaces the embeddings of image i (uint16 BF16 bits [rows, mm_dim]; tests with another vision tower)."""
        import numpy as np

        e = np.ascontiguousarray(np.asarray(embeds, dtype=np.uint16))
        self._check(lib().q27_mm_put(self.h, i, e.ctypes.data), "q27_mm_put")

    def spec_stats(self):
        """Counters since the last call: {"steps", "lookup_steps", "tokens", "batch_captures"} (the last: graphs of
        batched steps captured, new or updated)."""
        out = (ctypes.c_int64 * 4)()
        self._check(lib().q27_spec_stats(self.h, out), "q27_spec_stats")
        return {"steps": out[0], "lookup_steps": out[1], "tokens": out[2], "batch_captures": out[3]}


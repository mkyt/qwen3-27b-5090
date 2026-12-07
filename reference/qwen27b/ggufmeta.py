"""GGUF weights named the way llama.cpp names them, and the metadata of a GGUF file, with the Python standard library
only (the API server, the Windows package's downloader and the planner use it; reference/qwen27b/gguf.py reads the
tensors).

A GGUF in WEIGHTS is one of
  - ORG/NAME:QUANT or ORG/NAME@REVISION:QUANT: the file of quantization QUANT in a Hugging Face repository, as
    llama.cpp's `-hf ORG/NAME:QUANT` picks it (e.g. unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL). ORG/NAME alone, for a
    repository of GGUF files, takes Q4_K_M as llama.cpp does, or the repository's only model file;
  - a path to a .gguf file.
The model is the one of the file's header (general.architecture): Qwen3.8-27B (qwen35) or Qwen4-35B-A3B (qwen4exp).
Either model needs nothing else: the tokenizer, the chat template and the end-of-turn tokens are made from the
GGUF's (tokenizer_json, paths.gguf_model_dir), whose vocabulary must be the model's (vocabulary_problem), and the
vision tower is the repository's mmproj GGUF (companions). Qwen4-35B-A3B comes as two files (the second holds the
n-gram table).
"""

import io
import pathlib
import re
import struct

GGUF_REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?:([\w.+-]+)")
DEFAULT_QUANT = "Q4_K_M"  # (llama.cpp's tag when none is given)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")
# general.architecture -> the model_type it stands for (engine/python/q27lib.py GGUF_ARCHS picks the library by it)
ARCHS = {"qwen35": "qwen3_5", "qwen4exp": "qwen4_moe"}
MODEL_NAMES = {"qwen3_5": "Qwen3.8-27B", "qwen4_moe": "Qwen4-35B-A3B"}

class NotThere(ValueError):
    """No file of the quantization among the files (pick): not downloaded, or not in the repository."""


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# The ggml types the engine runs (kernels.h GgType, and F32 for the norms and the GDN's small tensors); the others
# (F16 / BF16 matrices among them: unsloth's UD-Q8_K_XL) are refused before a download.
ENGINE_TYPES = {0: "F32", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
                16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
                23: "IQ4_XS", 29: "IQ1_M"}
GGML_NAMES = {1: "F16", 6: "Q5_0", 7: "Q5_1", 9: "Q8_1", 15: "Q8_K", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
              39: "MXFP4", **ENGINE_TYPES}


def parse(weights):
    """("repo", repo, revision or None, quant) for ORG/NAME[@REVISION]:QUANT, ("file", path) for a .gguf path, else
    None (ORG/NAME alone is a repository of either kind: paths.engine_target looks at what was downloaded)."""
    if weights.lower().endswith(".gguf"):
        return ("file", pathlib.Path(weights))
    m = GGUF_REPO.fullmatch(weights)
    return ("repo", m[1], m[2], m[3]) if m else None


def model_files(names):
    """The model files of a repository's listing: .gguf files except the vision projectors (mmproj), importance
    matrices (imatrix), llama.cpp's MTP drafts (mtp-*) and the later parts of split files."""
    out = []
    for n in names:
        stem = pathlib.PurePosixPath(n).name
        low = stem.lower()
        if not low.endswith(".gguf") or "mmproj" in low or "imatrix" in low or low.startswith("mtp-"):
            continue
        m = SPLIT.search(stem[:-5])
        if m and int(m[1]) != 1:
            continue
        out.append(n)
    return sorted(out)


def pick(names, quant):
    """The file of quantization `quant` among a repository's files, as llama.cpp matches a tag: a model file whose name
    ends with the tag (case-insensitive, after "-", "." or "_", before a split suffix), or the first part of the files
    in a folder named after it. quant None: Q4_K_M, else the only model file. ValueError lists the tags when none or
    several match. A split file is its first part (parts() names the others; check() says which models take one)."""
    files = model_files(names)
    if not files:
        raise NotThere("no GGUF model file in the repository")
    if quant is None:
        try:
            return pick(names, DEFAULT_QUANT)
        except NotThere:
            if len(files) == 1:
                return files[0]
            raise NotThere(f"no {DEFAULT_QUANT} file; name the quantization (ORG/NAME:QUANT): {', '.join(tags(files))}") from None
    q = quant.lower()
    hits = [f for f in files if file_tag(f).lower() == q]  # (Q4_K_XL is not UD-Q4_K_XL when both are there)
    if not hits:
        for f in files:
            p = pathlib.PurePosixPath(f)
            stem = SPLIT.sub("", p.name[:-5]).lower()
            if stem == q or any(stem.endswith(sep + q) for sep in "-._") or p.parent.name.lower() == q:
                hits.append(f)
    if not hits:
        raise NotThere(f"no {quant} file in the repository: {', '.join(tags(files))}")
    if len(hits) > 1:
        raise ValueError(f"several files match {quant}: {', '.join(hits)}")
    return hits[0]


def parts(name):
    """All the files of a split GGUF from its first part's name ("dir/m-00001-of-00002.gguf"), else [name]."""
    p = pathlib.PurePosixPath(name)
    m = SPLIT.search(p.name[:-5])
    if not m:
        return [name]
    stem = p.name[:m.start()]
    n = int(m[2])
    return [str(p.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf")) for i in range(1, n + 1)]


def companions(names, model_file, mmproj=True, mtp=True):
    """The files a model file of a repository comes with, by the repository's listing: the vision tower (the first
    mmproj*.gguf of its folder or the repository's top, as the engine looks for it: mmproj-BF16 before -F16 / -F32)
    and llama.cpp's MTP draft (mtp-*.gguf), for Qwen4-35B-A3B."""
    folder = str(pathlib.PurePosixPath(model_file).parent)
    out = []
    if mmproj:
        for where in dict.fromkeys((folder, ".")):
            found = sorted(n for n in names if str(pathlib.PurePosixPath(n).parent) == where
                           and pathlib.PurePosixPath(n).name.lower().startswith("mmproj") and n.lower().endswith(".gguf"))
            if found:
                out.append(found[0])
                break
    if mtp:
        found = sorted(n for n in names if pathlib.PurePosixPath(n).name.lower().startswith("mtp-") and n.lower().endswith(".gguf"))
        out += found[:1]
    return out


def file_tag(f):
    """The quantization tag of a model file: the folder of a split file, else the part of the name after the last
    "-" (with unsloth's "UD-" prefix), e.g. Qwen3.8-27B-UD-Q4_K_XL.gguf -> UD-Q4_K_XL."""
    p = pathlib.PurePosixPath(f)
    if SPLIT.search(p.name[:-5]) and p.parent.name:
        return p.parent.name
    parts = SPLIT.sub("", p.name[:-5]).split("-")
    return "-".join(parts[-2:]) if len(parts) > 2 and parts[-2].upper() == "UD" else parts[-1]


def tags(files):
    return sorted({file_tag(f) for f in files})


class Reader:
    """A GGUF header from a stream of bytes: `read(n)` -> bytes (a file, or ranged HTTP reads)."""

    def __init__(self, read):
        self._read = read

    def take(self, n):
        b = self._read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def scalar(self, t):
        fmt = _SCALAR[t]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.scalar(10)
        if n >= 1 << 30:
            raise ValueError("invalid GGUF string")
        return self.take(n).decode("utf-8", "replace")

    def value(self, t, skip=False):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.scalar(4), self.scalar(10)
            if et in _SCALAR and et != 7:
                size = struct.calcsize(_SCALAR[et])
                b = self.take(size * n)
                return None if skip else list(struct.unpack(f"<{n}{_SCALAR[et][1]}", b))
            return [self.value(et) for _ in range(n)]
        if t not in _SCALAR:
            raise ValueError(f"invalid GGUF value type {t}")
        return self.scalar(t)


def read_header(read):
    """(metadata {key: value}, tensors {name: (ggml type id, shape row-major)}) of a GGUF from `read(n)`."""
    r = Reader(read)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.scalar(4)
    if version not in (2, 3):
        raise ValueError(f"GGUF version {version}")
    n_tensors, n_kv = r.scalar(10), r.scalar(10)
    if n_tensors >= 1 << 20 or n_kv >= 1 << 20:
        raise ValueError("invalid GGUF header")
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        kv[key] = r.value(r.scalar(4))
    tensors = {}
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.scalar(10) for _ in range(r.scalar(4))]
        t = r.scalar(4)
        r.scalar(10)  # (offset)
        tensors[name] = (t, tuple(reversed(dims)))
    return kv, tensors


_cache = {}


def header(path):
    """read_header of a local file (cached by path, size and modification time)."""
    path = pathlib.Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _cache:
        with path.open("rb") as f:
            _cache[key] = read_header(io.BufferedReader(f, 1 << 20).read)
    return _cache[key]


# Qwen4-35B-A3B's small tensors the engine reads in F16 / BF16 (the indexer's projections and the n-gram embedding's
# key, value and convolution), as unsloth's GGUF has them
QWEN4_FLOATS = re.compile(r"\.(indexer\.[qk]_proj|ple_conv1d|ple_key|ple_value)\.weight$")


def model_type(kv):
    """The model_type a GGUF header stands for (ARCHS), or None."""
    return ARCHS.get(kv.get("general.architecture"))


def check(kv, tensors):
    """None if a GGUF header is of a model the server runs (Qwen3.8-27B's text model, or the first part of
    Qwen4-35B-A3B) with block types the engine runs, else why not (the engine checks the same, and every shape, when
    it loads the file)."""
    arch = kv.get("general.architecture")
    dims = (kv.get(f"{arch}.embedding_length"), kv.get(f"{arch}.block_count"))
    split = kv.get("split.count") or 1
    if arch == "qwen4exp":
        if dims[0] != 2048 or kv.get("qwen4exp.expert_count") != 256 or kv.get("qwen4exp.ple.eos_token_id") is None:
            return f"not Qwen4-35B-A3B (qwen4exp, {dims[0]} wide, {kv.get('qwen4exp.expert_count')} experts; " \
                   "expected 2048, 256)"
        if split != 2 or kv.get("split.no", 0) != 0:
            return "expected the first of two files, the second holding the n-gram table (as unsloth's GGUF of " \
                   f"Qwen4-35B-A3B; this file is {kv.get('split.no', 0) + 1} of {split})"
        if tensors.get("token_embd.weight", (None,))[0] != 20:
            return "the engine reads the token embedding in IQ4_NL (unsloth's UD-IQ1_S to UD-Q4_K_XL)"
        skip = "blk.40."  # (the MTP layer, if any, is read from llama.cpp's MTP file)
        floats = QWEN4_FLOATS
    elif arch == "qwen35" and dims[0] == 5120 and dims[1] in (64, 65):
        if split != 1:
            return f"split into {split} files, which the engine does not read for Qwen3.8-27B " \
                   "(llama-gguf-split --merge makes one file)"
        skip, floats = "blk.64.", None  # (the MTP layer is not read)
    else:
        return f"not a model the server runs (architecture {arch}, {dims[0]} wide, {dims[1]} layers; expected " \
               "Qwen3.8-27B's text model, qwen35 5120 wide with 64 layers, or Qwen4-35B-A3B, qwen4exp)"
    bad = sorted({GGML_NAMES.get(t, f"type {t}") for n, (t, _) in tensors.items()
                  if t not in ENGINE_TYPES and not n.startswith(skip) and not (floats and t in (1, 30) and floats.search(n))})
    if bad:
        return f"block types the engine does not run: {', '.join(bad)} (it runs " \
               f"{', '.join(v for v in ENGINE_TYPES.values() if '_' in v or v.startswith('IQ'))})"
    return None


def check_table(tensors):
    """None if the second file of a Qwen4-35B-A3B GGUF holds the n-gram table the engine reads (IQ4_NL), else why
    not."""
    t = tensors.get("per_layer_token_embd.weight")
    if t is None:
        return "the second file has no n-gram table (per_layer_token_embd.weight)"
    if t[0] != 20:
        return f"the n-gram table is {GGML_NAMES.get(t[0], t[0])}; the engine reads it in IQ4_NL (unsloth's UD-IQ1_S " \
               "to UD-Q4_K_XL)"
    return None


# Token ids the engines are built for (Qwen3.8-27B and Qwen4-35B-A3B share the vocabulary): the end of a turn, the
# vision marks and the reasoning marks.
QWEN_TOKENS = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>", 248053: "<|vision_start|>",
               248054: "<|vision_end|>", 248056: "<|image_pad|>", 248057: "<|video_pad|>", 248068: "<think>",
               248069: "</think>"}


def vocabulary_problem(kv):
    """None if a GGUF's vocabulary is Qwen's, as the engines read it (its tokenizer made by tokenizer_json, the ids of
    QWEN_TOKENS, a chat template), else why not."""
    try:
        tok = tokenizer_json(kv)
    except (ValueError, KeyError) as e:
        return str(e)
    tokens = kv["tokenizer.ggml.tokens"]
    if len(tokens) > 248320 or len(tok["model"]["vocab"]) != 248044:
        return f"another vocabulary than Qwen's ({len(tokens)} tokens, {len(tok['model']['vocab'])} of them normal)"
    bad = [f"{i}: {t}" for i, t in QWEN_TOKENS.items() if i >= len(tokens) or tokens[i] != t]
    if bad:
        return f"another vocabulary than Qwen's (expected {', '.join(bad)})"
    if not kv.get("tokenizer.chat_template"):
        return "no chat template (tokenizer.chat_template)"
    return None


def special_tokens(kv):
    """{bos_token: text, eos_token: ..., ...} of a GGUF's special token ids, as transformers passes them to a
    template."""
    tokens = kv.get("tokenizer.ggml.tokens") or []
    out = {}
    for name in ("bos", "eos", "unknown", "padding"):
        i = kv.get(f"tokenizer.ggml.{name}_token_id")
        if isinstance(i, int) and 0 <= i < len(tokens):
            out[{"unknown": "unk", "padding": "pad"}.get(name, name) + "_token"] = tokens[i]
    return out


# The pre-tokenizer of Qwen's byte-level BPE (Qwen3.5 / Qwen3.8 and Qwen4: llama.cpp's "qwen35" / "qwen4"), as
# tokenizer.json writes it.
QWEN_PRETOKENIZE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
PRETOKENIZERS = {"qwen35": QWEN_PRETOKENIZE, "qwen4": QWEN_PRETOKENIZE}
# Added tokens that are text in Qwen's tokenizers ("special": false, so decoding keeps them): the reasoning, tool call
# and code completion marks. A GGUF marks every added token as a control token.
TEXT_TOKENS = re.compile(r"</?(think|tool_call|tool_response)>|<\|fim_\w+\|>|<\|repo_name\|>|<\|file_sep\|>")


def tokenizer_json(kv):
    """A tokenizer.json (dict) of a GGUF's vocabulary, as Qwen's own: the byte-level BPE of tokenizer.ggml.tokens and
    merges, its control and user-defined tokens as added tokens (the unused padding entries are left out). ValueError
    for a vocabulary that is not Qwen's kind (another tokenizer model or pre-tokenizer)."""
    if kv.get("tokenizer.ggml.model") != "gpt2" or kv.get("tokenizer.ggml.pre") not in PRETOKENIZERS:
        raise ValueError(f"not a Qwen vocabulary (tokenizer.ggml.model {kv.get('tokenizer.ggml.model')}, "
                         f"pre {kv.get('tokenizer.ggml.pre')})")
    tokens, types, merges = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"], kv["tokenizer.ggml.merges"]
    vocab, added = {}, []
    for i, (t, ty) in enumerate(zip(tokens, types)):
        if ty == 1:  # (normal)
            vocab[t] = i
        elif ty in (3, 4):  # (control, user-defined)
            added.append({"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": not TEXT_TOKENS.fullmatch(t)})
    byte_level = {"add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": PRETOKENIZERS[kv["tokenizer.ggml.pre"]]}, "behavior": "Isolated",
                 "invert": False},
                dict(type="ByteLevel", **byte_level)]},
            "post_processor": dict(type="ByteLevel", **byte_level), "decoder": dict(type="ByteLevel", **byte_level),
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": vocab, "merges": [m.split(" ", 1) for m in merges]}}

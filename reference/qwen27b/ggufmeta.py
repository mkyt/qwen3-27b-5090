"""GGUF weights named the way llama.cpp names them, and the metadata of a GGUF file, with the Python standard library
only (the API server, the Windows package's downloader and the planner use it; reference/qwen27b/gguf.py reads the
tensors).

A GGUF in WEIGHTS is one of
  - ORG/NAME:QUANT or ORG/NAME@REVISION:QUANT: the file of quantization QUANT in a Hugging Face repository, as
    llama.cpp's `-hf ORG/NAME:QUANT` picks it (e.g. unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL). ORG/NAME alone, for a
    repository of GGUF files, takes Q4_K_M as llama.cpp does, or the repository's only model file;
  - a path to a .gguf file.
The rest the server reads (config.json, the tokenizer, the vision tower) comes from the gdnfp4 directory; the chat
template and its special tokens come from the GGUF (tokenizer.chat_template), whose vocabulary must be the model's.
"""

import io
import pathlib
import re
import struct

GGUF_REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?:([\w.+-]+)")
DEFAULT_QUANT = "Q4_K_M"  # (llama.cpp's tag when none is given)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")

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
    several match, and refuses split files (the engine reads one file)."""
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
    if SPLIT.search(pathlib.PurePosixPath(hits[0]).name[:-5]):
        raise ValueError(f"{hits[0]} is split into several files, which the engine does not read "
                         "(llama-gguf-split --merge makes one file)")
    return hits[0]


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


def check(kv, tensors):
    """None if a GGUF header is of Qwen3.8-27B's text model with block types the engine runs, else why not (the engine
    checks the same, and every shape, when it loads the file)."""
    arch = kv.get("general.architecture")
    dims = (kv.get(f"{arch}.embedding_length"), kv.get(f"{arch}.block_count"))
    if arch != "qwen35" or dims[0] != 5120 or dims[1] not in (64, 65):
        return f"not the Qwen3.8-27B text model (architecture {arch}, {dims[0]} wide, {dims[1]} layers; " \
               "expected qwen35, 5120, 64)"
    bad = sorted({GGML_NAMES.get(t, f"type {t}") for n, (t, _) in tensors.items()
                  if t not in ENGINE_TYPES and not n.startswith("blk.64.")})  # (the MTP layer is not read)
    if bad:
        return f"block types the engine does not run: {', '.join(bad)} (it runs " \
               f"{', '.join(v for v in ENGINE_TYPES.values() if '_' in v or v.startswith('IQ'))})"
    return None


def same_vocabulary(kv, tokenizer_json):
    """Whether a GGUF's tokens and merges are those of a tokenizer.json (parsed): its ids mean the same tokens, so
    the server's tokenizer encodes and decodes for it."""
    tokens, merges = kv.get("tokenizer.ggml.tokens"), kv.get("tokenizer.ggml.merges")
    if not isinstance(tokens, list) or not isinstance(merges, list):
        return False
    model = tokenizer_json["model"]
    want = dict(model.get("vocab", {}))
    want.update({t["content"]: t["id"] for t in tokenizer_json.get("added_tokens", ())})
    if any(i >= len(tokens) or tokens[i] != t for t, i in want.items()):
        return False
    own = [m if isinstance(m, str) else " ".join(m) for m in model.get("merges", ())]
    return own == merges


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

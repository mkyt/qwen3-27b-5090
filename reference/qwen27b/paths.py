"""Where the checkpoints are: the pinned Hugging Face revisions and their local directories (no PyTorch, so the
API server can use it)."""

import hashlib
import json
import os
import pathlib
import re
import tempfile

from . import ggufmeta

HF_HUB = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"

TARGET = ("nvidia/Qwen3.8-27B-NVFP4", "dbb8f445b3145f8a4c18ddc769f032d57d32867c")
DFLASH2 = ("incoai/Qwen3.8-27B-DFlash2", "015e795645c74b1a0eeef3b570031fb62e769bc5")
DSPINE = ("tencent/Qwen3.8-27B-DSpine-b16", "5f54174d301dbca65d9aa4448dc47e56732d9a12")  # draft (SPEC=dspine)
DRAFTS = {"dflash2": DFLASH2, "dspine": DSPINE}  # SPEC value -> draft checkpoint
# allfp4 candidate (Phase Q): every linear in NVFP4 (QAT), compressed-tensors; lm_head is the BF16 original,
# so the engine takes the NVFP4 lm_head of TARGET (Q27_LM_HEAD_CKPT).
QUASAR = ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", "15d2e47bffe5d8ad23928879f8f7d2f74909e259")
BF16 = ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")  # the original (Phase Q quality reference)
# The gdnfp4 weight profile as published: scripts/build-gdnfp4.sh + scripts/export_gdnfp4.py (the GDN projections in
# NVFP4, the rest as TARGET). The serve default; scripts/download-weights.sh fetches it.
GDNFP4 = ("juzbox/Qwen3.8-27B-NVFP4-GDN", "3e686408cf61c2b579c67ab21696c9fc94e41e25")
# A GGUF (Phase G): llama.cpp blocks, read by reference/qwen27b/gguf.py (repo, revision, file). The one measured
# (docs/benchmarks.md); WEIGHTS takes any GGUF of the model the way llama.cpp names it (ggufmeta), this one as GGUF_TESTED.
GGUF_Q4KXL = ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "Qwen3.8-27B-UD-Q4_K_XL.gguf")
GGUF_TESTED = f"{GGUF_Q4KXL[0]}@{GGUF_Q4KXL[1]}:UD-Q4_K_XL"
# Qwen4-35B-A3B (libqwen4), a GGUF named like any (WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL): the one measured
# and tested, unsloth's (the model file; the n-gram table is the second part next to it), its MTP block, and
# RadixArk's DFlash 2 drafter, which every Qwen4-35B-A3B GGUF uses. The tokenizer is made from the GGUF
# (gguf_model_dir).
QWEN4 = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c",
         "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
QWEN4_TESTED = f"{QWEN4[0]}@{QWEN4[1]}:UD-Q4_K_XL"
QWEN4_MTP = (QWEN4[0], QWEN4[1], "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
QWEN4_DFLASH2 = ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")
# Words in the repository names of the models served (the Windows fix of the links, unreadable_repos)
MODEL_WORDS = ("qwen3.8-27b", "qwen4-35b-a3b")


# Development copy on the Linux file system (gitignored): the HF cache on /mnt/d loads at ~1.1 GB/s,
# a copy here comes from the page cache. Used when present, e.g.
#   cp -L <HF cache>/models--nvidia--Qwen3.8-27B-NVFP4/snapshots/<rev>/* cache/weights/nvidia--Qwen3.8-27B-NVFP4/<rev>/
LOCAL_COPIES = pathlib.Path(__file__).resolve().parents[2] / "cache/weights"
# A local build of the gdnfp4 profile (scripts/build-gdnfp4.sh: a shard of NVFP4 GDN projections + links to TARGET),
# used when the published GDNFP4 is not downloaded. Its outputs are the same as the published one's.
GDNFP4_DIR = "allfp4-gdn"


def snapshot(repo: str, rev: str) -> pathlib.Path:
    local = LOCAL_COPIES / repo.replace("/", "--") / rev
    if (local / "config.json").is_file():
        return local
    path = HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not path.is_dir():
        raise FileNotFoundError(f"{repo}@{rev} is not in {HF_HUB} (scripts/download-weights.sh)")
    return path


def gguf_file(repo: str, rev: str, name: str) -> pathlib.Path:
    """A GGUF file of a pinned revision: the local copy (cache/weights/<repo>/<rev>/<name>) or the HF cache."""
    for base in (LOCAL_COPIES / repo.replace("/", "--") / rev, HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev):
        if (base / name).is_file():
            return base / name
    raise FileNotFoundError(f"{repo}@{rev}/{name} is not in {LOCAL_COPIES} or {HF_HUB}")


def draft_snapshot(spec: str | None = None) -> pathlib.Path:
    """The draft checkpoint of a SPEC value (dspine | dflash2; default $SPEC, else dspine, as the server)."""
    return snapshot(*DRAFTS[spec or os.environ.get("SPEC") or "dspine"])


PROFILES = ("gdnfp4", "nvidia", "quasar")


def qwen4_model() -> pathlib.Path:
    """The tested Qwen4-35B-A3B GGUF (QWEN4_TESTED), for the tests and scripts."""
    try:
        return gguf_file(*QWEN4)
    except FileNotFoundError:
        raise FileNotFoundError(f"{QWEN4_TESTED} is not downloaded: "
                                f"scripts/download_weights.py --weights {QWEN4_TESTED}") from None


def qwen4_tokenizer(gguf=None) -> pathlib.Path:
    """The tokenizer.json of a Qwen4-35B-A3B GGUF (default the tested one), as the server reads it."""
    return gguf_model_dir(gguf or qwen4_model()) / "tokenizer.json"


def qwen4_drafts(gguf=None, kind=None) -> str | None:
    """The drafters of a Qwen4-35B-A3B GGUF (default the tested one) downloaded, as the engine takes them
    (comma-separated: llama.cpp's MTP GGUF of its repository, the DFlash 2 directory), or None. kind "mtp" or
    "dflash": that drafter only (each takes VRAM from the KV: the MTP GGUF about 0.9 GiB and a KV layer, DFlash 2
    about 0.7 GiB)."""
    gguf = pathlib.Path(gguf or qwen4_model())
    out = []
    if kind in (None, "mtp"):
        for d in (gguf.parent, gguf.parent.parent):
            found = sorted(d.glob("mtp-*.gguf")) + sorted(d.glob("*/mtp-*.gguf"))
            if found:
                out.append(str(found[0]))
                break
    if kind in (None, "dflash"):
        try:
            out.append(str(snapshot(*QWEN4_DFLASH2)))
        except FileNotFoundError:
            pass
    return ",".join(out) or None


def qwen4_spec_drafts(gguf=None, spec=None) -> str | None:
    """The drafter a server of a Qwen4-35B-A3B GGUF loads for QWEN4_SPEC (`spec`, default the variable): the one it
    names (dflash:D, mtp:D), none for none; unset: DFlash 2, or the MTP GGUF when DFlash 2 is not downloaded."""
    spec = os.environ.get("QWEN4_SPEC", "") if spec is None else spec
    name = spec.split(":")[0]
    if name == "none":
        return None
    if name in ("dflash", "mtp"):
        return qwen4_drafts(gguf, name)
    return qwen4_drafts(gguf, "dflash") or qwen4_drafts(gguf, "mtp")


def gguf_model_type(path) -> str | None:
    """The model_type of a GGUF file's header (ggufmeta.ARCHS: qwen3_5, qwen4_moe), or None."""
    try:
        return ggufmeta.model_type(ggufmeta.header(path)[0])
    except (OSError, ValueError, KeyError):
        return None


def model_type(weights: str) -> str:
    """The model WEIGHTS name (qwen3_5: Qwen3.8-27B, qwen4_moe: Qwen4-35B-A3B): a GGUF's by its header, else
    Qwen3.8-27B's. FileNotFoundError when a GGUF is not downloaded."""
    gguf = gguf_path(weights)
    return (gguf_model_type(gguf) or "qwen3_5") if gguf else "qwen3_5"


# Files a Qwen4-35B-A3B GGUF stands for that the server reads from a model directory, made from its header
# (gguf_model_dir): the image processing of its vision tower (as Qwen3.8-27B's, the same ViT) and the video's.
_PREPROCESSOR = {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
                 "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor"}
PREPROCESSOR = dict(_PREPROCESSOR, size={"longest_edge": 16777216, "shortest_edge": 65536},
                    image_processor_type="Qwen2VLImageProcessorFast")
VIDEO_PREPROCESSOR = dict(_PREPROCESSOR, size={"longest_edge": 25165824, "shortest_edge": 4096},
                          video_processor_type="Qwen3VLVideoProcessor")
GGUF_DIR_VERSION = 1  # (made again when what gguf_model_dir writes changes)


def gguf_model_dir(gguf) -> pathlib.Path:
    """The model directory the server reads for a GGUF that brings its own tokenizer (Qwen4-35B-A3B): tokenizer.json
    (ggufmeta.tokenizer_json), tokenizer_config.json with the chat template, generation_config.json (the end-of-turn
    tokens and the sampling defaults), config.json (model_type and the GGUF) and the image processors' configs. Made
    once per file, under $HF_HOME/qjet/gguf/ (a temporary directory when that cannot be written)."""
    gguf = pathlib.Path(gguf).resolve()
    st = gguf.stat()
    key = hashlib.sha256(f"{GGUF_DIR_VERSION}\0{gguf}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()[:16]
    name = f"{gguf.name.removesuffix('.gguf')}-{key}"
    for base in (HF_HUB.parent / "qjet" / "gguf", pathlib.Path(tempfile.gettempdir()) / "qjet-gguf"):
        out = base / name
        if (out / "config.json").is_file():
            return out
        try:
            base.mkdir(parents=True, exist_ok=True)
            tmp = pathlib.Path(tempfile.mkdtemp(dir=base, prefix=".tmp-"))
        except OSError:
            continue
        _write_gguf_dir(gguf, tmp)
        try:
            os.replace(tmp, out)
        except OSError:  # (another process made it first)
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        return out
    raise OSError(f"cannot write the model directory of {gguf} ({HF_HUB.parent / 'qjet'})")


def _write_gguf_dir(gguf, out):
    kv, _ = ggufmeta.header(gguf)
    mt = ggufmeta.model_type(kv)
    tokens = kv.get("tokenizer.ggml.tokens") or []
    eos = [kv["tokenizer.ggml.eos_token_id"]]
    if "<|endoftext|>" in tokens and tokens.index("<|endoftext|>") not in eos:  # (generation_config.json's second)
        eos.append(tokens.index("<|endoftext|>"))
    gen = {"eos_token_id": eos, "do_sample": True}
    for k, name in (("temp", "temperature"), ("top_k", "top_k"), ("top_p", "top_p")):
        if isinstance(v := kv.get(f"general.sampling.{k}"), (int, float)):
            gen[name] = round(v, 6) if isinstance(v, float) else v
    special = ggufmeta.special_tokens(kv)
    files = {"tokenizer.json": ggufmeta.tokenizer_json(kv),
             "tokenizer_config.json": dict(special, chat_template=kv.get("tokenizer.chat_template") or ""),
             "generation_config.json": gen,
             "config.json": {"model_type": mt, "gguf": str(gguf), "name": kv.get("general.name")},
             "preprocessor_config.json": PREPROCESSOR, "video_preprocessor_config.json": VIDEO_PREPROCESSOR}
    for f, v in files.items():
        (out / f).write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
# Another checkpoint of the model on the Hugging Face Hub, e.g. a fine-tune quantized like NVIDIA's (modelopt) or
# QUASAR (compressed-tensors): "org/name" (its main branch) or "org/name@revision" (a commit, branch or tag).
HF_REPO = re.compile(r"[\w.-]+/[\w.-]+(@[\w.-]+)?")


def hf_repo(weights: str):
    """(repo, revision or None) if `weights` names a Hugging Face repository (not a profile or an existing path)."""
    if weights in PROFILES or not HF_REPO.fullmatch(weights) or pathlib.Path(weights).exists():
        return None
    repo, _, rev = weights.partition("@")
    return repo, rev or None


def commit_of(repo: str, rev: str | None = None) -> str:
    """The commit of a downloaded repository's commit, branch or tag (default main), through the cache's refs/, as
    huggingface_hub and scripts/download_weights.py record them."""
    rev = rev or "main"
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        ref = HF_HUB / f"models--{repo.replace('/', '--')}" / "refs" / rev
        if not ref.is_file():
            raise FileNotFoundError(f"{repo}@{rev} is not in {HF_HUB} (scripts/download_weights.py --weights {repo})")
        rev = ref.read_text(encoding="utf-8").strip()
    return rev


def repo_snapshot(repo: str, rev: str | None = None) -> pathlib.Path:
    """The downloaded snapshot of a repository at a commit, or at a branch or tag (default main)."""
    return snapshot(repo, commit_of(repo, rev))


def gguf_files(snap: pathlib.Path):
    """The .gguf files of a snapshot directory, relative ("dir/name.gguf")."""
    return sorted(str(f.relative_to(snap)).replace(os.sep, "/") for f in snap.rglob("*.gguf") if f.is_file())


def gguf_path(weights: str):
    """The GGUF file a WEIGHTS value names (ggufmeta: ORG/NAME[@REVISION]:QUANT, a .gguf path, or ORG/NAME of a
    downloaded repository of GGUF files), else None. FileNotFoundError when it is not downloaded, ValueError when the
    quantization names no single file."""
    spec = ggufmeta.parse(weights)
    if spec is None:
        repo = hf_repo(weights)
        if not repo:
            return None
        try:
            snap = repo_snapshot(*repo)
        except FileNotFoundError:
            return None
        files = gguf_files(snap)
        if (snap / "config.json").is_file() or not ggufmeta.model_files(files):
            return None
        return snap / ggufmeta.pick(files, None)
    if spec[0] == "file":
        if not spec[1].is_file():
            raise FileNotFoundError(f"{weights}: no such file")
        return spec[1]
    _, repo, rev, quant = spec
    missing = FileNotFoundError(f"{weights} is not downloaded (scripts/download_weights.py --weights {weights})")
    try:
        commit = commit_of(repo, rev)
    except FileNotFoundError:
        raise missing from None
    for snap in (LOCAL_COPIES / repo.replace("/", "--") / commit,
                 HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit):
        files = gguf_files(snap) if snap.is_dir() else []
        if ggufmeta.model_files(files):
            try:
                return snap / ggufmeta.pick(files, quant)
            except ggufmeta.NotThere:  # (several files match, or a split file: ValueError)
                pass
    raise missing


def gguf_problem(path, config_dir) -> str | None:
    """None if the server runs a GGUF with the model directory `config_dir` (its tokenizer and vision tower): the
    Qwen3.8-27B text model in block types the engine runs, with the vocabulary of config_dir's tokenizer.json; or
    Qwen4-35B-A3B in two files (its own tokenizer)."""
    try:
        kv, tensors = ggufmeta.header(path)
    except (OSError, ValueError, KeyError) as e:
        return f"{path}: {e}"
    why = ggufmeta.check(kv, tensors)
    if why:
        return why
    if ggufmeta.model_type(kv) == "qwen4_moe":
        rest = [pathlib.Path(path).with_name(pathlib.PurePosixPath(p).name) for p in ggufmeta.parts(pathlib.Path(path).name)[1:]]
        try:
            return ggufmeta.check_table(ggufmeta.header(rest[0])[1])
        except (OSError, ValueError, KeyError) as e:
            return f"the n-gram table, {rest[0].name}: {e}"
    key = (str(path), str(config_dir))
    if key not in _vocab_checked:
        tok = json.loads((pathlib.Path(config_dir) / "tokenizer.json").read_text(encoding="utf-8"))
        _vocab_checked[key] = ggufmeta.same_vocabulary(kv, tok)
    if not _vocab_checked[key]:
        return "another vocabulary than Qwen3.8-27B's (tokenizer.ggml.tokens / merges)"
    return None


_vocab_checked = {}


def downloaded_repos():
    """{weights value: snapshot} of the checkpoints of this model in the cache besides the profiles' (by config.json:
    Qwen3.8-27B's dimensions and a quantization config; the engine checks the rest when it plans them)."""
    pinned = {r for r, _ in (TARGET, QUASAR, GDNFP4, BF16, DFLASH2, DSPINE)}
    out = {}
    for base in sorted(HF_HUB.glob("models--*--*")):
        repo = base.name.removeprefix("models--").replace("--", "/", 1)
        if repo in pinned:
            continue
        refs = {(base / "refs" / r).read_text(encoding="utf-8").strip(): r
                for r in ("main",) if (base / "refs" / r).is_file()}
        for snap in sorted(base.glob("snapshots/*")):
            name = repo if refs.get(snap.name) == "main" else f"{repo}@{snap.name}"
            if is_model(snap):
                out[name] = snap
            elif not (snap / "config.json").exists():
                for f in ggufmeta.model_files(gguf_files(snap)):  # (GGUF files of the model: name:QUANT)
                    try:
                        if ggufmeta.check(*ggufmeta.header(snap / f)) is None:
                            out[f"{name}:{ggufmeta.file_tag(f)}"] = snap / f
                    except (OSError, ValueError, KeyError):
                        pass
    return out


def unreadable_repos():
    """The repositories of this model whose config.json is a link this system cannot follow (Windows, with the LX
    symlinks huggingface_hub leaves under WSL on a 9p mount of the drive: scripts/download_weights.py --fix-links)."""
    return [base.name.removeprefix("models--").replace("--", "/", 1) for base in sorted(HF_HUB.glob("models--*--*"))
            if any(w in base.name.lower() for w in MODEL_WORDS) and any(os.path.lexists(s / "config.json") and not (s / "config.json").is_file()
                                                           for s in base.glob("snapshots/*"))]


def is_model(path: pathlib.Path) -> bool:
    """Whether config.json describes a quantized Qwen3.8-27B (the engine's dims.h)."""
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    text = cfg.get("text_config", cfg)
    dims = (text.get("hidden_size"), text.get("num_hidden_layers"), text.get("vocab_size"), text.get("intermediate_size"))
    quantized = "quantization_config" in cfg or (path / "hf_quant_config.json").is_file()
    return dims == (5120, 64, 248320, 17408) and quantized


def engine_target(weights: str = "nvidia") -> pathlib.Path:
    """The model directory the engine opens for a weight profile (nvidia | gdnfp4 | quasar), a Hugging Face repository
    (hf_repo: "org/name[@revision]", downloaded) or a directory, e.g. one from scripts/quantize_proj.py. QUASAR keeps
    the BF16 original lm_head, so the engine reads TARGET's NVFP4 one (Q27_LM_HEAD_CKPT, set here); other BF16
    lm_heads are quantized at load. A GGUF (gguf_path: ORG/NAME[@REVISION]:QUANT or a .gguf file) for the text model,
    read by the engine through Q27_GGUF (set here), with gdnfp4's directory for config.json, the tokenizer and the
    vision tower."""
    if (gguf := gguf_path(weights)) and gguf_model_type(gguf) == "qwen4_moe":  # (the engine opens the GGUF itself)
        return gguf_model_dir(gguf)
    if gguf:  # Phase G: the text model from the GGUF (Q27_GGUF, set here); the rest from gdnfp4
        os.environ["Q27_GGUF"] = str(gguf)
        return engine_target("gdnfp4")
    if weights == "gdnfp4":  # Phase Q: GDN projections in NVFP4 (GPTQ), attention FP8
        try:
            return snapshot(*GDNFP4)
        except FileNotFoundError:
            path = LOCAL_COPIES / GDNFP4_DIR
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"{GDNFP4[0]}@{GDNFP4[1]} is not in {HF_HUB}: "
                                        "run scripts/download-weights.sh") from None
            return path
    if weights not in ("nvidia", "quasar"):
        repo = hf_repo(weights)
        return repo_snapshot(*repo) if repo else pathlib.Path(weights)
    if weights == "quasar":
        os.environ["Q27_LM_HEAD_CKPT"] = str(snapshot(*TARGET))
        return snapshot(*QUASAR)
    return snapshot(*TARGET)

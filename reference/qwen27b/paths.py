"""Where the checkpoints are: the pinned Hugging Face revisions and their local directories (no PyTorch, so the
API server can use it)."""

import json
import os
import pathlib
import re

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
# Qwen4-35B-A3B (WEIGHTS=qwen4, libqwen4): unsloth's GGUF (the model file; the n-gram table is the second part next
# to it) and its MTP block, and RadixArk's DFlash 2 drafter. The tokenizer is Qwen3.8-27B's (the same ids), from
# gdnfp4's directory.
QWEN4 = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c",
         "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
QWEN4_MTP = (QWEN4[0], QWEN4[1], "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
QWEN4_DFLASH2 = ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")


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


PROFILES = ("gdnfp4", "nvidia", "quasar", "qwen4")


def qwen4_model() -> pathlib.Path:
    """The Qwen4-35B-A3B GGUF the engine opens (QWEN4_GGUF names another first part of a split GGUF of it)."""
    if path := os.environ.get("QWEN4_GGUF"):
        return pathlib.Path(path)
    try:
        return gguf_file(*QWEN4)
    except FileNotFoundError:
        raise FileNotFoundError(f"{QWEN4[0]}@{QWEN4[1]}/{QWEN4[2]} (and its -00002-of-00002 part) is not downloaded: "
                                f"hf download {QWEN4[0]} --revision {QWEN4[1]} --include 'UD-Q4_K_XL/*' 'MTP/*' 'mmproj-BF16.gguf'") from None


def qwen4_tokenizer() -> pathlib.Path:
    """The tokenizer.json of Qwen4-35B-A3B (Qwen3.8-27B's: the same ids), as the server reads it."""
    return engine_target("qwen4") / "tokenizer.json"


def qwen4_drafts() -> str | None:
    """The drafters of Qwen4-35B-A3B downloaded, as the engine takes them (comma-separated: the MTP GGUF, the DFlash 2
    directory), or None."""
    out = []
    try:
        out.append(str(gguf_file(*QWEN4_MTP)))
    except FileNotFoundError:
        pass
    try:
        out.append(str(snapshot(*QWEN4_DFLASH2)))
    except FileNotFoundError:
        pass
    return ",".join(out) or None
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
    Qwen3.8-27B text model in block types the engine runs, with the vocabulary of config_dir's tokenizer.json."""
    try:
        kv, tensors = ggufmeta.header(path)
    except (OSError, ValueError, KeyError) as e:
        return f"{path}: {e}"
    why = ggufmeta.check(kv, tensors)
    if why:
        return why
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
            if "qwen3.8-27b" in base.name.lower() and any(os.path.lexists(s / "config.json") and not (s / "config.json").is_file()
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
    if weights == "qwen4":  # (the tokenizer and generation_config.json: Qwen3.8-27B's, the same; the model: qwen4_model)
        return engine_target("gdnfp4")
    if gguf := gguf_path(weights):  # Phase G: the text model from the GGUF (Q27_GGUF, set here); the rest from gdnfp4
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

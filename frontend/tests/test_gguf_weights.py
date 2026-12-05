"""GGUF weights named as llama.cpp names them (reference/qwen27b/ggufmeta.py, paths.gguf_path), their header checks,
and the chat template a GGUF brings (tokenizer.Tokenizer with a .gguf template). A small GGUF is written here; the
tests with the real file are skipped when it is not downloaded."""

import json
import pathlib
import struct
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT / "reference")]

from qwen27b import ggufmeta, paths  # noqa: E402

UNSLOTH = ["Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B-UD-Q4_K_M.gguf", "Qwen3.8-27B-Q8_0.gguf", "mmproj-F16.gguf",
           "imatrix_unsloth.gguf", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-Q4_0.gguf",
           "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]


def test_parse():
    assert ggufmeta.parse("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL") == ("repo", "unsloth/Qwen3.8-27B-GGUF", None, "UD-Q4_K_XL")
    assert ggufmeta.parse("a/b@v1.0:Q8_0") == ("repo", "a/b", "v1.0", "Q8_0")
    assert ggufmeta.parse("C:\\models\\x.GGUF") == ("file", pathlib.Path("C:\\models\\x.GGUF"))
    for w in ("gdnfp4", "a/b", "a/b@main", "/models/dir"):
        assert ggufmeta.parse(w) is None
    assert paths.hf_repo("a/b:Q8_0") is None  # (not a safetensors repository)


def test_pick_matches_like_llama_cpp():
    assert ggufmeta.model_files(UNSLOTH) == sorted(["BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "Qwen3.8-27B-Q4_0.gguf",
                                                    "Qwen3.8-27B-Q8_0.gguf", "Qwen3.8-27B-UD-Q4_K_M.gguf",
                                                    "Qwen3.8-27B-UD-Q4_K_XL.gguf"])
    assert ggufmeta.tags(ggufmeta.model_files(UNSLOTH)) == ["BF16", "Q4_0", "Q8_0", "UD-Q4_K_M", "UD-Q4_K_XL"]
    assert ggufmeta.pick(UNSLOTH, "UD-Q4_K_XL") == "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    assert ggufmeta.pick(UNSLOTH, "ud-q4_k_xl") == "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    assert ggufmeta.pick(UNSLOTH, "Q4_K_XL") == "Qwen3.8-27B-UD-Q4_K_XL.gguf"  # (the name ends with the tag)
    assert ggufmeta.pick(UNSLOTH, "Q4_0") == "Qwen3.8-27B-Q4_0.gguf"  # (not the MTP draft)
    assert ggufmeta.pick(UNSLOTH, None) == "Qwen3.8-27B-UD-Q4_K_M.gguf"  # (llama.cpp's Q4_K_M)
    assert ggufmeta.pick(["x-Q6_K.gguf", "mmproj-F16.gguf"], None) == "x-Q6_K.gguf"  # (the only model file)
    both = ["m-Q4_K_XL.gguf", "m-UD-Q4_K_XL.gguf"]
    assert ggufmeta.pick(both, "Q4_K_XL") == "m-Q4_K_XL.gguf" and ggufmeta.pick(both, "UD-Q4_K_XL") == "m-UD-Q4_K_XL.gguf"
    with pytest.raises(ggufmeta.NotThere, match="no Q6_K file.*UD-Q4_K_XL"):
        ggufmeta.pick(UNSLOTH, "Q6_K")
    with pytest.raises(ValueError, match="split"):
        ggufmeta.pick(UNSLOTH, "BF16")
    with pytest.raises(ValueError, match="several"):
        ggufmeta.pick(["a/m-Q8_0.gguf", "b/m-Q8_0.gguf"], "Q8_0")


def _value(v):
    if isinstance(v, str):
        b = v.encode()
        return struct.pack("<I", 8), struct.pack("<Q", len(b)) + b
    if isinstance(v, int):
        return struct.pack("<I", 4), struct.pack("<I", v)
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            items = b"".join(struct.pack("<Q", len(x.encode())) + x.encode() for x in v)
            return struct.pack("<I", 9), struct.pack("<IQ", 8, len(v)) + items
        return struct.pack("<I", 9), struct.pack("<IQ", 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    raise TypeError(v)


def write_gguf(path, kv, tensors):
    """A GGUF v3 header (no tensor data): kv {key: str | int | list}, tensors {name: (type, shape row-major)}."""
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(kv))]
    for k, v in kv.items():
        t, b = _value(v)
        out += [struct.pack("<Q", len(k)) + k.encode(), t, b]
    for name, (t, shape) in tensors.items():
        out += [struct.pack("<Q", len(name)) + name.encode(), struct.pack("<I", len(shape)),
                struct.pack(f"<{len(shape)}Q", *reversed(shape)), struct.pack("<IQ", t, 0)]
    path.write_bytes(b"".join(out))


TOKENIZER = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
             "added_tokens": [{"id": 3, "content": "<|im_end|>"}]}
KV = {"general.architecture": "qwen35", "qwen35.embedding_length": 5120, "qwen35.block_count": 65,
      "tokenizer.ggml.tokens": ["a", "b", "ab", "<|im_end|>", "[PAD4]"], "tokenizer.ggml.merges": ["a b"],
      "tokenizer.ggml.eos_token_id": 3, "tokenizer.chat_template": "{{ messages[0].content }}|{{ eos_token }}"}


def test_header_checks(tmp_path):
    f = tmp_path / "m-Q4_K_M.gguf"
    write_gguf(f, KV, {"blk.0.ffn_down.weight": (12, (5120, 17408)), "blk.64.nextn.eh_proj.weight": (3, (5120, 10240))})
    kv, tensors = ggufmeta.header(f)
    assert kv["tokenizer.ggml.tokens"][3] == "<|im_end|>" and tensors["blk.0.ffn_down.weight"] == (12, (5120, 17408))
    assert ggufmeta.check(kv, tensors) is None  # (the MTP layer's Q4_1 is not read)
    assert ggufmeta.check(kv, dict(tensors, x=(21, (1, 256)), y=(29, (1, 256)))) is None  # (IQ3_S, IQ1_M)
    assert "BF16" in ggufmeta.check(kv, dict(tensors, x=(30, (1, 256))))  # (a BF16 matrix: UD-Q8_K_XL)
    assert "not the Qwen3.8-27B" in ggufmeta.check(dict(kv, **{"general.architecture": "llama"}), tensors)
    assert ggufmeta.same_vocabulary(kv, TOKENIZER)
    assert not ggufmeta.same_vocabulary(dict(kv, **{"tokenizer.ggml.merges": ["b a"]}), TOKENIZER)
    assert not ggufmeta.same_vocabulary(dict(kv, **{"tokenizer.ggml.tokens": ["a", "b", "ba", "<|im_end|>"]}), TOKENIZER)
    assert ggufmeta.special_tokens(kv) == {"eos_token": "<|im_end|>"}
    with open(f, "rb") as fh:  # (the downloader reads the header through ranged requests: any read(n))
        assert ggufmeta.read_header(fh.read)[0] == kv
    with pytest.raises(ValueError, match="truncated"):
        ggufmeta.read_header(__import__("io").BytesIO(f.read_bytes()[:100]).read)


def test_gguf_path(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    commit = "c" * 40
    snap = hub / "models--org--m-GGUF" / "snapshots" / commit
    snap.mkdir(parents=True)
    write_gguf(snap / "m-Q8_0.gguf", KV, {})
    (hub / "models--org--m-GGUF" / "refs").mkdir()
    (hub / "models--org--m-GGUF" / "refs" / "main").write_text(commit)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    assert paths.gguf_path("org/m-GGUF:Q8_0") == snap / "m-Q8_0.gguf"
    assert paths.gguf_path(f"org/m-GGUF@{commit}:q8_0") == snap / "m-Q8_0.gguf"
    assert paths.gguf_path("org/m-GGUF") == snap / "m-Q8_0.gguf"  # (the only model file)
    with pytest.raises(FileNotFoundError, match="not downloaded.*--weights org/m-GGUF:Q6_K"):
        paths.gguf_path("org/m-GGUF:Q6_K")
    with pytest.raises(FileNotFoundError):
        paths.gguf_path("org/other:Q8_0")
    assert paths.gguf_path(str(snap / "m-Q8_0.gguf")) == snap / "m-Q8_0.gguf"
    assert paths.gguf_path("gdnfp4") is None
    assert {k: v for k, v in paths.downloaded_repos().items()} == {"org/m-GGUF:Q8_0": snap / "m-Q8_0.gguf"}


def test_tokenizer_takes_the_gguf_template(tmp_path):
    from tokenizer import Tokenizer

    try:
        own = paths.engine_target("gdnfp4")
    except FileNotFoundError as e:
        pytest.skip(str(e))
    f = tmp_path / "m.gguf"
    write_gguf(f, KV, {})
    tok = Tokenizer(own, template=f)
    assert tok.template_path == f and tok.template_note is None
    assert tok.render([{"role": "user", "content": "hi"}]) == "hi|<|im_end|>"
    kv = {k: v for k, v in KV.items() if k != "tokenizer.chat_template"}
    write_gguf(f, kv, {})
    f.touch()
    tok = Tokenizer(own, template=f)  # (no template in the GGUF: the directory's, with a note)
    assert "no chat template" in tok.template_note
    assert tok.render([{"role": "user", "content": "hi"}]) == Tokenizer(own).render([{"role": "user", "content": "hi"}])


def test_the_tested_gguf():
    # The pinned UD-Q4_K_XL: the server takes it, with unsloth's template (it merges system messages).
    import launch
    from tokenizer import Tokenizer

    try:
        gg = paths.gguf_path(paths.GGUF_TESTED)
        own = launch.model_dir(paths.GGUF_TESTED)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    assert gg.name == "Qwen3.8-27B-UD-Q4_K_XL.gguf" and own == paths.engine_target("gdnfp4")
    assert launch.gguf_check(paths.GGUF_TESTED) is None and launch.template_of(paths.GGUF_TESTED) == gg
    cfg_eos = json.loads((own / "generation_config.json").read_text())["eos_token_id"]
    tok = Tokenizer(own, template=gg)
    msgs = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}]
    assert "a\nb" in tok.render(msgs)
    assert ggufmeta.header(gg)[0]["tokenizer.ggml.eos_token_id"] in cfg_eos

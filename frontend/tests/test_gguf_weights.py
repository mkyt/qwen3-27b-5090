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
    assert ggufmeta.pick(UNSLOTH, "BF16") == "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"  # (check() refuses it)
    assert ggufmeta.parts("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf") == [
        "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]
    assert ggufmeta.parts("m-Q8_0.gguf") == ["m-Q8_0.gguf"]
    assert ggufmeta.companions(UNSLOTH + ["mmproj-BF16.gguf"], "Qwen3.8-27B-Q4_0.gguf") == [
        "mmproj-BF16.gguf", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"]
    assert ggufmeta.companions(UNSLOTH, "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", mtp=False) == ["mmproj-F16.gguf"]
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
    assert "not a model the server runs" in ggufmeta.check(dict(kv, **{"general.architecture": "llama"}), tensors)
    assert "split into 2 files" in ggufmeta.check(dict(kv, **{"split.count": 2}), tensors)
    assert ggufmeta.model_type(kv) == "qwen3_5"
    assert ggufmeta.special_tokens(kv) == {"eos_token": "<|im_end|>"}
    with open(f, "rb") as fh:  # (the downloader reads the header through ranged requests: any read(n))
        assert ggufmeta.read_header(fh.read)[0] == kv
    with pytest.raises(ValueError, match="truncated"):
        ggufmeta.read_header(__import__("io").BytesIO(f.read_bytes()[:100]).read)


def qwen_vocabulary():
    """tokenizer.ggml.* of a vocabulary shaped as Qwen's: 248,044 normal tokens, the added ones at their ids, padding."""
    tokens = [f"t{i}" for i in range(248044)] + [f"<|x{i}|>" for i in range(248044, 248077)]
    for i, t in ggufmeta.QWEN_TOKENS.items():
        tokens[i] = t
    types = [1] * 248044 + [3] * 33 + [5] * (248320 - 248077)
    tokens += [f"[PAD{i}]" for i in range(248077, 248320)]
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": [], "tokenizer.ggml.eos_token_id": 248046,
            "tokenizer.chat_template": "{{ messages[0].content }}|{{ eos_token }}"}


def test_vocabulary_problem():
    kv = qwen_vocabulary()
    assert ggufmeta.vocabulary_problem(kv) is None
    tokens = list(kv["tokenizer.ggml.tokens"])
    tokens[248056], tokens[248057] = tokens[248057], tokens[248056]
    assert "248056: <|image_pad|>" in ggufmeta.vocabulary_problem(dict(kv, **{"tokenizer.ggml.tokens": tokens}))
    assert "248043 of them normal" in ggufmeta.vocabulary_problem(
        dict(kv, **{"tokenizer.ggml.token_type": [3] + kv["tokenizer.ggml.token_type"][1:]}))
    assert "no chat template" in ggufmeta.vocabulary_problem(dict(kv, **{"tokenizer.chat_template": ""}))
    assert "not a Qwen vocabulary" in ggufmeta.vocabulary_problem(dict(kv, **{"tokenizer.ggml.pre": "llama-bpe"}))


def test_qwen35_gguf_model_dir(tmp_path, monkeypatch):
    # A GGUF of Qwen3.8-27B needs no other checkpoint: the server's directory is made from its header, its
    # config.json names the GGUF for the engine, and the downloader takes the repository's mmproj along.
    import launch

    hub = tmp_path / "hub"
    commit = "e" * 40
    snap = hub / "models--org--m-GGUF" / "snapshots" / commit
    snap.mkdir(parents=True)
    write_gguf(snap / "m-Q4_K_M.gguf", dict(KV, **qwen_vocabulary()), {"blk.0.ffn_down.weight": (12, (5120, 17408))})
    (hub / "models--org--m-GGUF" / "refs").mkdir()
    (hub / "models--org--m-GGUF" / "refs" / "main").write_text(commit)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    w = "org/m-GGUF:Q4_K_M"
    d = paths.engine_target(w)
    assert d.parent == tmp_path / "qjet" / "gguf" and paths.model_type(w) == "qwen3_5" and not launch.is_qwen4(w)
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["model_type"] == "qwen3_5" and cfg["gguf"] == str(snap / "m-Q4_K_M.gguf")
    assert json.loads((d / "generation_config.json").read_text())["eos_token_id"] == [248046, 248044]
    assert launch.gguf_check(w) is None and launch.model_dir(w) == d
    assert ggufmeta.companions(UNSLOTH, "Qwen3.8-27B-UD-Q4_K_XL.gguf", mtp=False) == ["mmproj-F16.gguf"]


QWEN4_KV = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2048, "qwen4exp.block_count": 41,
            "qwen4exp.expert_count": 256, "qwen4exp.ple.eos_token_id": 3, "split.count": 2, "split.no": 0,
            "general.name": "Qwen4-35B-A3B", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
            "tokenizer.ggml.tokens": ["a", "b", "ab", "<|endoftext|>", "<|im_end|>", "<think>", "[PAD6]"],
            "tokenizer.ggml.token_type": [1, 1, 1, 3, 3, 3, 5], "tokenizer.ggml.merges": ["a b"],
            "tokenizer.ggml.eos_token_id": 4, "tokenizer.chat_template": "{{ messages[0].content }}|{{ eos_token }}"}
QWEN4_TENSORS = {"token_embd.weight": (20, (7, 2048)), "blk.0.ffn_down_exps.weight": (12, (256, 2048, 512)),
                 "blk.0.indexer.q_proj.weight": (30, (512, 2048)), "blk.0.ple_conv1d.weight": (1, (4, 128))}


def test_qwen4_header_checks():
    assert ggufmeta.check(QWEN4_KV, QWEN4_TENSORS) is None and ggufmeta.model_type(QWEN4_KV) == "qwen4_moe"
    assert "BF16" in ggufmeta.check(QWEN4_KV, dict(QWEN4_TENSORS, **{"blk.0.attn_q.weight": (30, (1, 2048))}))
    assert "IQ4_NL" in ggufmeta.check(QWEN4_KV, dict(QWEN4_TENSORS, **{"token_embd.weight": (8, (7, 2048))}))
    assert "first of two files" in ggufmeta.check(dict(QWEN4_KV, **{"split.count": 1}), QWEN4_TENSORS)
    assert "first of two files" in ggufmeta.check(dict(QWEN4_KV, **{"split.no": 1}), QWEN4_TENSORS)
    assert "not Qwen4-35B-A3B" in ggufmeta.check(dict(QWEN4_KV, **{"qwen4exp.expert_count": 128}), QWEN4_TENSORS)
    assert ggufmeta.check_table({"per_layer_token_embd.weight": (20, (512, 128))}) is None
    assert "Q8_0" in ggufmeta.check_table({"per_layer_token_embd.weight": (8, (512, 128))})
    assert "no n-gram table" in ggufmeta.check_table({})


def test_qwen4_tokenizer_json():
    from tokenizers import Tokenizer as RustTokenizer

    tj = ggufmeta.tokenizer_json(QWEN4_KV)
    assert tj["model"]["vocab"] == {"a": 0, "b": 1, "ab": 2} and tj["model"]["merges"] == [["a", "b"]]
    assert [(t["id"], t["content"], t["special"]) for t in tj["added_tokens"]] == [
        (3, "<|endoftext|>", True), (4, "<|im_end|>", True), (5, "<think>", False)]  # (no [PAD6])
    tok = RustTokenizer.from_str(json.dumps(tj))
    assert tok.encode("ab<think>", add_special_tokens=False).ids == [2, 5]
    with pytest.raises(ValueError, match="not a Qwen vocabulary"):
        ggufmeta.tokenizer_json(dict(QWEN4_KV, **{"tokenizer.ggml.pre": "llama-bpe"}))


def test_qwen4_gguf_model_dir(tmp_path, monkeypatch):
    import launch
    from tokenizer import Tokenizer

    hub = tmp_path / "hub"
    commit = "d" * 40
    snap = hub / "models--org--q4-GGUF" / "snapshots" / commit
    (snap / "Q4").mkdir(parents=True)
    (snap / "MTP").mkdir()
    write_gguf(snap / "Q4" / "q4-Q4-00001-of-00002.gguf", QWEN4_KV, QWEN4_TENSORS)
    write_gguf(snap / "Q4" / "q4-Q4-00002-of-00002.gguf", {"split.count": 2, "split.no": 1},
               {"per_layer_token_embd.weight": (20, (512, 128))})
    write_gguf(snap / "MTP" / "mtp-q4-Q8_0.gguf", {}, {})
    (hub / "models--org--q4-GGUF" / "refs").mkdir()
    (hub / "models--org--q4-GGUF" / "refs" / "main").write_text(commit)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    monkeypatch.setattr(ggufmeta, "vocabulary_problem", lambda kv: None)  # (a toy vocabulary: test_vocabulary_problem)
    w = "org/q4-GGUF:Q4"
    gg = snap / "Q4" / "q4-Q4-00001-of-00002.gguf"
    assert paths.gguf_path(w) == gg and paths.model_type(w) == "qwen4_moe" and launch.is_qwen4(w)
    assert paths.model_type("gdnfp4") == "qwen3_5" and not launch.is_qwen4("org/other:Q4")
    d = paths.engine_target(w)
    assert d.parent == tmp_path / "qjet" / "gguf" and paths.engine_target(w) == d  # (made once)
    assert json.loads((d / "config.json").read_text())["model_type"] == "qwen4_moe"
    assert json.loads((d / "generation_config.json").read_text())["eos_token_id"] == [4, 3]
    assert (d / "preprocessor_config.json").is_file() and (d / "video_preprocessor_config.json").is_file()
    assert launch.gguf_check(w) is None and launch.template_of(w) == gg and launch.default_max_seqs(w) == 4
    tok = Tokenizer(d, template=gg)
    assert tok.render([{"role": "user", "content": "ab"}]) == "ab|<|im_end|>" and tok.encode("ab") == [2]
    assert paths.qwen4_drafts(gg).split(",")[0] == str(snap / "MTP" / "mtp-q4-Q8_0.gguf")
    # (the server loads the drafter QWEN4_SPEC names alone; unset: DFlash 2, here not downloaded, so the MTP GGUF)
    mtp = str(snap / "MTP" / "mtp-q4-Q8_0.gguf")
    assert paths.qwen4_drafts(gg, "dflash") is None and paths.qwen4_drafts(gg, "mtp") == mtp
    assert paths.qwen4_spec_drafts(gg, "") == mtp and paths.qwen4_spec_drafts(gg, "mtp:2") == mtp
    assert paths.qwen4_spec_drafts(gg, "none") is None and paths.qwen4_spec_drafts(gg, "dflash:7") is None
    (snap / "Q4" / "q4-Q4-00002-of-00002.gguf").unlink()
    assert "n-gram table" in launch.gguf_check(w)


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
    # The pinned UD-Q4_K_XL: the server takes it alone, with unsloth's template (it merges system messages).
    import launch
    from tokenizer import Tokenizer, fingerprint

    try:
        gg = paths.gguf_path(paths.GGUF_TESTED)
        own = launch.model_dir(paths.GGUF_TESTED)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    assert gg.name == "Qwen3.8-27B-UD-Q4_K_XL.gguf" and json.loads((own / "config.json").read_text())["gguf"] == str(gg)
    assert launch.gguf_check(paths.GGUF_TESTED) is None and launch.template_of(paths.GGUF_TESTED) == gg
    assert json.loads((own / "generation_config.json").read_text())["eos_token_id"] == [248046, 248044]
    tok = Tokenizer(own, template=gg)
    msgs = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}]
    assert "a\nb" in tok.render(msgs)
    try:  # (the same tokenizer as the original checkpoint's)
        assert fingerprint(own) == fingerprint(paths.engine_target("gdnfp4"))
    except FileNotFoundError:
        pass

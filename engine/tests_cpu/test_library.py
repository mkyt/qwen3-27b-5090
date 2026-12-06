"""The engine library a model directory loads (q27lib.library_path): by config.json's model_type (Phase M)."""

import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import q27lib  # noqa: E402

NAME = "q27.dll" if os.name == "nt" else "libq27.so"


def model(tmp_path, model_type):
    d = tmp_path / str(model_type)
    d.mkdir()
    if model_type:
        (d / "config.json").write_text(json.dumps({"model_type": model_type}))
    return d


def test_by_model_type(tmp_path, monkeypatch):
    monkeypatch.setenv("QJET_LIB", str(tmp_path))  # a directory: the model's library in it
    assert q27lib.library_path(model(tmp_path, "qwen3_5")) == os.path.join(str(tmp_path), NAME)
    assert q27lib.library_path(None) == os.path.join(str(tmp_path), NAME)  # (the kernel tests)
    assert q27lib.library_path(model(tmp_path, None)) == os.path.join(str(tmp_path), NAME)  # no config.json
    with pytest.raises(RuntimeError, match="no engine library for model_type 'llama'"):
        q27lib.library_path(model(tmp_path, "llama"))


def test_file_overrides(tmp_path, monkeypatch):
    f = tmp_path / "custom.so"
    f.write_bytes(b"")
    monkeypatch.setenv("QJET_LIB", str(f))  # a file: used as it is
    assert q27lib.library_path(model(tmp_path, "qwen3_5")) == str(f)


def test_default_dir(monkeypatch):
    monkeypatch.delenv("QJET_LIB", raising=False)
    monkeypatch.delenv("Q27_LIB", raising=False)
    assert q27lib.library_path() == os.path.join(q27lib._DEFAULT_DIR, NAME)


def test_old_name(tmp_path, monkeypatch, capsys):
    """The shared runtime's switches were Q27_*: the old name still works (with a warning) unless QJET_* is set."""
    monkeypatch.delenv("QJET_LIB", raising=False)
    monkeypatch.setenv("Q27_LIB", str(tmp_path / "old.so"))
    monkeypatch.setattr(q27lib, "_WARNED", set())
    assert q27lib.library_path() == str(tmp_path / "old.so")
    assert "Q27_LIB is deprecated, use QJET_LIB" in capsys.readouterr().err
    monkeypatch.setenv("QJET_LIB", str(tmp_path / "new.so"))
    assert q27lib.library_path() == str(tmp_path / "new.so")

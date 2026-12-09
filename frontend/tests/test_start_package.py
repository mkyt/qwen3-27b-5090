"""The settings of the Windows package (scripts/windows/start_package.py, scripts/windows/package.toml; the tray app
applies the same rules through frontend/config.py)."""

import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/windows"))
sys.path.insert(0, str(ROOT / "frontend"))

import config  # noqa: E402
import start_package as sp  # noqa: E402

PACKAGE = ROOT / "scripts/windows/package.toml"


def test_the_environment_of_the_server(tmp_path):
    env, notes = sp.server_env({"PORT": "8001", "PATH": "x", "HF_HOME": "/elsewhere"}, str(tmp_path))
    assert env["PORT"] == "8001" and env["PATH"] == "x" and "HF_HOME" not in env and "not used" in notes[0]
    assert env["QJET_CONFIG"] == os.path.join(str(tmp_path), "qjet.toml") and env["QJET_LAUNCHER"] == "start"
    assert sp.server_env({}, str(tmp_path), "tray")[0]["QJET_LAUNCHER"] == "tray"


def resolve(tmp_path, text="", launcher="start", **env):
    (tmp_path / "qjet.toml").write_text(text)
    environ = {"QJET_CONFIG": str(tmp_path / "qjet.toml"), "QJET_LAUNCHER": launcher, **env}
    return config.Config(environ=environ, package=PACKAGE).resolve()


def test_the_package_defaults(tmp_path):
    r = resolve(tmp_path)
    assert r.profile == "qwen3.8-27b" and r.sources["profile"] == "package"
    assert r["server.host"] == "127.0.0.1" and r.sources["server.host"] == "package"
    assert r["server.hf_home"] == os.path.join(str(tmp_path), "huggingface")  # (from the folder of qjet.toml)
    assert r["server.engine_autostart"] is True and r["server.idle_unload_s"] == 0
    r = resolve(tmp_path, launcher="tray")
    assert r["server.engine_autostart"] is False and r["server.idle_unload_s"] == 1800
    assert r.environ()["ENGINE_AUTOSTART"] == "0" and r.environ()["ENGINE_IDLE_UNLOAD_S"] == "1800"


def test_qjet_toml_and_the_environment_win_over_the_package(tmp_path):
    r = resolve(tmp_path, '[server]\nidle_unload_s = 60\nhf_home = "D:/hf"\n', launcher="tray", PORT="8002")
    assert r["server.idle_unload_s"] == 60 and r.sources["server.idle_unload_s"] == "global"
    assert r["server.port"] == 8002 and sp.settings_notes(r) == ["PORT=8002 from the environment (over qjet.toml)"]
    assert r["server.hf_home"] == "D:/hf" or os.path.isabs(r["server.hf_home"])
    r = resolve(tmp_path, 'profile = "qwen4-35b"\n')
    assert r.profile == "qwen4-35b" and r.sources["profile"] == "global"


def test_an_older_package_settings_ini_becomes_qjet_toml(tmp_path):
    ini = tmp_path / "settings.ini"
    ini.write_text("; comment\n[env]\nPORT=8003\nMAX_SEQS=2\nHF_HOME=D:\\weights\n", encoding="utf-16")
    path = tmp_path / "qjet.toml"
    assert config.adopt_legacy(path, ini) and not config.adopt_legacy(path, ini)  # (once: qjet.toml stays)
    r = config.Config(environ={}, path=path, package=PACKAGE).resolve()
    assert r["server.port"] == 8003 and r["engine.max_seqs"] == 2 and r.profile == "custom"
    assert r["server.hf_home"] == "D:\\weights" or r["server.hf_home"].endswith("D:\\weights")
    assert not config.adopt_legacy(tmp_path / "other.toml", tmp_path / "missing.ini")

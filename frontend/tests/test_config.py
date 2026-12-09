"""The settings files (config.py): profiles, layers, the environment, writing, migration and the schema against the
code."""

import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import config  # noqa: E402
from chat import QWEN4_EFFORT, REASONING_EFFORT, anthropic_template_kwargs, template_kwargs  # noqa: E402


def cfg(tmp_path, text="", environ=None):
    path = tmp_path / "qjet.toml"
    path.write_text(text, encoding="utf-8")
    return config.Config(environ=environ or {}, path=path)


def test_shipped_profiles_resolve():
    c = config.Config(environ={}, path="/nonexistent/qjet.toml")
    names = c.names()
    assert {"qwen3.8-27b", "qwen3.8-27b-gguf", "qwen4-35b", "qwen4-35b-1m"} <= set(names)
    for e in c.profiles():
        assert "error" not in e, e
        assert e["description"]
    r = c.resolve("qwen4-35b-1m")
    assert r.family == "qwen4_moe"
    assert r["engine.max_tokens"] == 1048576 and r["engine.kv_dtype"] == "fp8" and r["engine.max_seqs"] == 4
    assert r.sources["engine.kv_dtype"] == "profile qwen4-35b" and r.sources["engine.max_tokens"] == "profile qwen4-35b-1m"
    assert r["model.served_model_name"] == "qwen4-35b-a3b"  # (the family's default)
    assert config.Config(environ={}, path="/nonexistent").resolve("qwen3.8-27b").family == "qwen3_5"


def test_no_profile_is_the_built_in_defaults(tmp_path):
    """Without a file or QJET_PROFILE nothing is set: the server runs as before profiles."""
    r = cfg(tmp_path).resolve()
    assert r.profile is None
    assert all(v is None for v in r.environ().values())


def test_layers(tmp_path):
    text = """
profile = "mine"

[server]
port = 8100

[profiles.mine]
extends = "qwen4-35b"

[profiles.mine.engine]
max_seqs = 8

[profiles.mine.request_defaults]
temperature = 0.6
chat_template_kwargs = { enable_thinking = false }

[profiles.mine.env]
QWEN4_EXPERTS_ADAPT = "0"
"""
    c = cfg(tmp_path, text, environ={"MAX_TOKENS": "131072", "KV_DTYPE": "", "QJET_PROFILE": ""})
    r = c.resolve()
    assert r.profile == "mine"
    assert r["server.port"] == 8100 and r.sources["server.port"] == "global"
    assert r["engine.max_seqs"] == 8 and r.sources["engine.max_seqs"] == "profile mine"
    assert r["engine.max_tokens"] == 131072 and r.sources["engine.max_tokens"] == "environment"
    assert r["engine.kv_dtype"] == "fp8"  # (an empty variable is unset)
    assert r.request_defaults()["temperature"] == 0.6
    env = r.environ()
    assert env["PORT"] == "8100" and env["MAX_SEQS"] == "8" and env["WEIGHTS"].startswith("unsloth/Qwen4")
    assert "MAX_TOKENS" not in env  # (the environment's own stays as it is)
    assert env["QWEN4_EXPERTS_ADAPT"] == "0"
    assert env["MIN_SEQ_TPS"] is None  # (a built-in default stays unset: the code has it)
    assert c.resolve("qwen3.8-27b")["engine.max_seqs"] == 8
    assert cfg(tmp_path, text, environ={"QJET_PROFILE": "qwen3.8-27b"}).resolve().profile == "qwen3.8-27b"


def test_chat_template_kwargs_merge_key_by_key(tmp_path):
    text = """
[profiles.a.request_defaults]
chat_template_kwargs = { enable_thinking = false, x = 1 }

[profiles.b]
extends = "a"

[profiles.b.request_defaults]
chat_template_kwargs = { y = 2 }
"""
    assert cfg(tmp_path, text).resolve("b")["request_defaults.chat_template_kwargs"] == {"enable_thinking": False, "x": 1, "y": 2}


def test_user_profile_of_a_shipped_name_extends_it(tmp_path):
    text = """
[profiles.qwen4-35b]
extends = "qwen4-35b"

[profiles.qwen4-35b.engine]
max_seqs = 2
"""
    r = cfg(tmp_path, text).resolve("qwen4-35b")
    assert r["engine.max_seqs"] == 2 and r["engine.kv_dtype"] == "fp8"


@pytest.mark.parametrize("text,match", [
    ("[profiles.a.engine]\nmax_seq = 2\n", "did you mean 'max_seqs'"),
    ("[profiles.a.engine]\nmax_seqs = 9\n", "from 1 to 8"),
    ("[profiles.a.engine]\nkv_dtype = 'fp4'\n", "one of"),
    ("[profiles.a.model]\nvision = true\n", "one of"),
    ("[profiles.a]\nengin = {}\n", "did you mean 'engine'"),
    ("[engine]\nmax_seqs = 2\n", r"\[profiles.NAME.engine\]"),
    ("[server]\nprot = 1\n", "did you mean 'port'"),
    ("[profiles.a]\nextends = 'b'\n[profiles.b]\nextends = 'a'\n", "goes round"),
    ("[profiles.a]\nextends = 'nope'\n", "no profile 'nope'"),
    ("x = = 1\n", "qjet.toml"),
])
def test_errors_name_the_setting(tmp_path, text, match):
    with pytest.raises(config.ConfigError, match=match):
        cfg(tmp_path, text).resolve("a")


def test_environ_switch():
    """The environment's own variables stay; a profile switch unsets what the previous profile set."""
    env = {"MAX_TOKENS": "65536", "KV_DTYPE": "", "PATH": "/bin"}
    e = config.Environ(env)
    assert "KV_DTYPE" not in env
    c = config.Config(environ=dict(env), path="/nonexistent")
    e.apply(c.resolve("qwen4-35b-1m"))
    assert env["QWEN4_KV_RAM_GIB"] == "12" and env["MAX_TOKENS"] == "65536" and env["KV_DTYPE"] == "fp8"
    e.apply(c.resolve("qwen3.8-27b"))
    assert "QWEN4_KV_RAM_GIB" not in env and env["KV_DTYPE"] == "nvfp4" and env["WEIGHTS"] == "gdnfp4"
    assert env["MAX_TOKENS"] == "65536" and env["PATH"] == "/bin"
    # (a switch resolves against the environment the server started with: the variables the previous profile set
    # are not the environment's own, and would otherwise win)
    assert config.Config(environ=dict(env), path="/nonexistent").resolve("qwen4-35b")["model.weights"] == "gdnfp4"
    r = config.Config(environ=e.own, path="/nonexistent").resolve("qwen4-35b")
    e.apply(r)
    assert env["WEIGHTS"].startswith("unsloth/Qwen4") and env["KV_DTYPE"] == "fp8"


def test_set_value_keeps_comments(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("# my settings\n\n[server]\n# the port\nport = 8000\n", encoding="utf-8")
    config.set_value(path, "server.port", 8100)
    config.set_value(path, "profile", "qwen4-35b")
    config.set_value(path, "engine.max_seqs", 2, profile="qwen4-35b")
    config.set_value(path, "request_defaults.chat_template_kwargs", {"enable_thinking": False}, profile="qwen4-35b")
    text = path.read_text(encoding="utf-8")
    assert "# my settings" in text and "# the port" in text and "port = 8100" in text
    assert text.index('profile = "qwen4-35b"') < text.index("[server]")
    r = config.Config(environ={}, path=path).resolve()
    assert r.profile == "qwen4-35b" and r["engine.max_seqs"] == 2 and r["engine.kv_dtype"] == "fp8"
    config.set_value(path, "engine.max_seqs", None, profile="qwen4-35b")
    assert "max_seqs" not in path.read_text(encoding="utf-8")
    with pytest.raises(config.ConfigError, match="from 1 to 8"):
        config.set_value(path, "engine.max_seqs", 0, profile="qwen4-35b")
    with pytest.raises(config.ConfigError, match="no profile"):
        config.set_value(path, "profile", "nope")
    assert config.Config(environ={}, path=path).resolve().profile == "qwen4-35b"


def test_migrate(tmp_path):
    ini = tmp_path / "settings.ini"
    ini.write_text("; comment\n[env]\nWEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL\nPORT=8100\nMAX_SEQS=2\n"
                   "QWEN4_EXPERTS_ADAPT=0\nQ27_NO_GRAPH=1\n", encoding="utf-8")
    text = config.migrate(config.read_env_file(ini))
    path = tmp_path / "qjet.toml"
    path.write_text(text, encoding="utf-8")
    r = config.Config(environ={}, path=path).resolve()
    assert r.profile == "custom" and r["server.port"] == 8100 and r["engine.max_seqs"] == 2
    assert r["engine.kv_dtype"] == "fp8" and r["engine.experts_adapt"] == "0" and r.raw_env == {"Q27_NO_GRAPH": "1"}


def test_profile_kwargs_under_the_requests():
    profile = {"chat_template_kwargs": {"enable_thinking": False, "x": 1}, "reasoning_effort": None}
    assert template_kwargs({}, True, REASONING_EFFORT, profile) == {"enable_thinking": False, "x": 1}
    # (the request's reasoning replaces the profile's; its other keys stay)
    kw = template_kwargs({"reasoning_effort": "low"}, True, REASONING_EFFORT, profile)
    assert kw == {"x": 1, "reasoning_effort": "low", "enable_thinking": True}
    kw = template_kwargs({"chat_template_kwargs": {"x": 2}}, True, REASONING_EFFORT, profile)
    assert kw == {"enable_thinking": False, "x": 2}
    kw = anthropic_template_kwargs({"thinking": {"type": "enabled"}}, True, REASONING_EFFORT, profile)
    assert kw == {"x": 1, "enable_thinking": True}
    # a default effort, unless the request sets its reasoning
    eff = {"chat_template_kwargs": None, "reasoning_effort": "low"}
    assert template_kwargs({}, True, QWEN4_EFFORT, eff) == {"reasoning_effort": "low", "enable_thinking": True}
    assert template_kwargs({"reasoning_effort": "xhigh"}, True, QWEN4_EFFORT, eff)["reasoning_effort"] == "xhigh"
    assert template_kwargs({}, True, QWEN4_EFFORT, {"reasoning_effort": "none"}) == {"enable_thinking": False}


def test_sampling_defaults_of_the_profile():
    import server

    d = dict(server.DEFAULTS, temperature=0.6, min_p=0.05)
    s = server.sampling_of({}, defaults=d)
    assert s["temperature"] == 0.6 and s["top_p"] == 0.95 and s["top_k"] == 20 and s["min_p"] == 0.05
    assert server.sampling_of({"temperature": 0, "min_p": 0}, defaults=d)["temperature"] == 0.0
    assert server.sampling_of({"min_p": 0}, defaults=d)["min_p"] == 0.0
    assert server.sampling_of({})["temperature"] == 1.0


def test_schema_defaults_are_the_codes():
    """A built-in default the schema documents is the one the code applies when the variable is unset."""
    import launch
    import server

    assert server.DEFAULTS["temperature"] == 1.0 and server.DEFAULTS["top_p"] == 0.95 and server.DEFAULTS["top_k"] == 20
    assert config.BY_KEY["engine.max_seqs"].default == {"qwen3_5": launch.default_max_seqs("gdnfp4"), "qwen4_moe": 4}
    assert config.BY_KEY["engine.kv_dtype"].default["qwen3_5"] == launch.default_kv_dtype("gdnfp4")
    assert config.BY_KEY["engine.max_tokens"].default == launch.MAX_CONTEXT
    assert config.BY_KEY["engine.max_tokens"].hi == launch.QWEN4_MAX_CONTEXT
    assert config.BY_KEY["engine.max_seqs"].hi == launch.MAX_SEQS
    assert config.BY_KEY["engine.act_a4x2"].choices == launch.CHOICES["act_a4x2"]
    assert config.BY_KEY["model.vision"].choices == launch.CHOICES["vision"]
    assert config.BY_KEY["engine.kv_dtype"].choices == launch.CHOICES["kv_dtype"]
    assert config.BY_KEY["model.spec"].choices == launch.CHOICES["spec"]
    for k, v in launch.ENGINE_ENV_DEFAULTS.items():
        s = config.BY_ENV[k]
        assert s.to_env(s.default_for("qwen4_moe")) == v, k


def test_compose_passes_every_profile_setting_unset_by_default():
    """compose.yaml passes each variable of the schema (except the ones it publishes and the Windows package's), empty
    when unset: a default there would be the environment's, and win over every profile."""
    compose = (ROOT / "compose.yaml").read_text()
    serve = compose[compose.index("\n  serve:"):]
    serve = serve[:serve.index("\n    healthcheck:")]
    outside = {"HOST", "PORT", "HF_HOME", "OPEN_UI"}
    for s in config.SCHEMA:
        if not s.env or s.env in outside:
            continue
        m = re.search(rf"^\s+{s.env}: \$\{{{s.env}:-(.*?)\}}", serve, re.M)
        assert m, f"compose.yaml does not pass {s.env}"
        assert m.group(1) == "" or m.group(1).startswith("${"), f"{s.env} has a default in compose.yaml: {m.group(1)}"


def test_schema_markdown_lists_every_setting():
    md = config.schema_markdown()
    for s in config.SCHEMA:
        assert f"`{s.name if s.section != 'server' else s.name}`" in md or f"`{s.key}`" in md, s.key


def test_docs_have_the_schema():
    """docs/configuration.md has the tables `config.py schema` prints (run it and paste them after a change)."""
    docs = (ROOT / "docs/configuration.md").read_text(encoding="utf-8")
    assert config.schema_markdown().replace("#### ", "##### ") in docs


def test_vars_and_set_vars_as_the_tray_app_uses_them(tmp_path):
    path = tmp_path / "qjet.toml"
    package = tmp_path / "package.toml"
    package.write_text('profile = "qwen3.8-27b"\n[server]\nhost = "127.0.0.1"\n')
    cfg = lambda: config.Config(environ={}, path=path, package=package)  # noqa: E731
    v = config.vars_answer(cfg())
    assert v["profile"] == "qwen3.8-27b" and v["vars"]["QJET_PROFILE"]["value"] == "qwen3.8-27b"
    assert v["vars"]["MAX_SEQS"] == {"value": "8", "source": "profile qwen3.8-27b", "global": False, "in_file": True}
    assert v["vars"]["HOST"]["source"] == "package" and not v["vars"]["HOST"]["in_file"]
    assert any(p["name"] == "qwen4-35b" for p in v["profiles"])
    # (the profile of the package is not in the file: the change goes into a user profile that extends it)
    config.PACKAGE_FILE, saved = package, config.PACKAGE_FILE
    try:
        assert config.set_vars(path, {"vars": {"MAX_SEQS": "2", "PORT": "8005", "HOST": None}}) == [
            "engine.max_seqs", "server.port", "server.host"]
        r = cfg().resolve()
        assert r["engine.max_seqs"] == 2 and r["server.port"] == 8005 and r.sources["server.host"] == "package"
        assert "[profiles.qwen3.8-27b]" in path.read_text() or '[profiles."qwen3.8-27b"]' in path.read_text()
        assert config.set_vars(path, {"profile": "qwen4-35b", "vars": {"MAX_SEQS": "1"}}) == ["profile", "engine.max_seqs"]
        r = cfg().resolve()
        assert r.profile == "qwen4-35b" and r["engine.max_seqs"] == 1
        with pytest.raises(config.ConfigError):
            config.set_vars(path, {"vars": {"NOT_A_SETTING": "1"}})
    finally:
        config.PACKAGE_FILE = saved


def test_a_profile_name_with_a_dot_is_quoted(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("[profiles.qwen3.8-27b.engine]\nmax_seqs = 2\n")
    with pytest.raises(config.ConfigError, match='quoted'):
        config.Config(environ={}, path=path)
    path.write_text("")
    config.set_value(path, "engine.max_seqs", 2, "qwen3.8-27b")
    assert '[profiles."qwen3.8-27b".engine]' in path.read_text()
    config.set_value(path, "engine.max_seqs", 3, "qwen3.8-27b")  # (finds the quoted header again)
    assert path.read_text().count("max_seqs") == 1
    assert config.Config(environ={}, path=path).resolve("qwen3.8-27b")["engine.max_seqs"] == 3


def test_a_variable_over_the_file_is_noted(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("[server]\nport = 9000\nhost = \"127.0.0.1\"\n")
    r = config.Config(environ={"PORT": "8000", "HOST": "127.0.0.1"}, path=path, package=False).resolve()
    assert r["server.port"] == 8000 and r.sources["server.port"] == "environment"
    assert [n for n in r.notes if "PORT=8000" in n] and not [n for n in r.notes if "HOST" in n]  # (the same value: no note)


def test_the_image_pins_the_address_inside_the_container():
    text = (ROOT / "Dockerfile").read_text()
    assert "HOST=0.0.0.0" in text and "PORT=8000" in text and "HF_HOME=/hf" in text

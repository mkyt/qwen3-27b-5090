"""Settings of QJet: the global settings and the profiles (TOML), the environment, and the schema of both.

A setting comes from, the later winning:
  1. the built-in default (by model family: Qwen3.8-27B "qwen3_5", Qwen4-35B-A3B "qwen4_moe"); in the Windows package,
     its package.toml (the defaults of the package: `profile`, [server], and [launcher.NAME] for QJET_LAUNCHER=NAME),
  2. the global settings ([server] of the user's file),
  3. the profile (a shipped one in frontend/profiles/, or [profiles.NAME] of the user's file; `extends` another),
  4. the environment (a variable that is set and not empty),
  5. the stats page and the admin API, until the engine restarts with another profile or the server restarts,
  6. for [request_defaults] only: what a request sends (a table such as chat_template_kwargs key by key).

The user's file is QJET_CONFIG, by default config/qjet.toml in the checkout (the Windows package: qjet.toml next to
the program). A relative server.hf_home is from the folder of that file. Without one, and without a profile chosen (`profile` in it or QJET_PROFILE), the server runs on the
built-in defaults, as before profiles existed.

The server applies the resolved settings to its environment (apply_environ): the code reads the variables, as it
always has, and the engine process inherits them. Built-in defaults are not written there: unset variables keep
their meaning in the code (e.g. IMAGE_TOKENS: what the prefill chunk needs); the schema documents them, and the tests
check that it says what the code does.

Command line (the tray app and start.cmd use it too; --json for machines):
  python frontend/config.py show [--profile NAME]   the resolved settings and where each comes from
  python frontend/config.py list                    the profiles
  python frontend/config.py env [--profile NAME]    the variables the server would set (NAME=VALUE lines)
  python frontend/config.py set KEY VALUE [--profile NAME]   write a value into the user's file (unset: --unset)
  python frontend/config.py migrate FILE            a qjet.toml from an .env or settings.ini
  python frontend/config.py vars [--profile NAME] [--legacy FILE]   by variable: value, source, profiles (the tray
                                                    app; --legacy: first a qjet.toml from that settings.ini if none)
  python frontend/config.py set-vars                write {"profile": NAME, "vars": {VARIABLE: text or null}} (JSON
                                                    in QJET_SET_REQUEST): global ones in [server], the rest in the profile
  python frontend/config.py schema                  the settings as Markdown tables (docs/configuration.md)
"""

import argparse
import difflib
import json
import os
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "frontend/profiles"
PACKAGE_FILE = ROOT / "package.toml"  # (the Windows package's defaults; none in a checkout)
FAMILIES = ("qwen3_5", "qwen4_moe")
QWEN4 = "qwen4_moe"


class ConfigError(ValueError):
    pass


class Setting:
    """One setting: its TOML key (section.name), its variable, its type and built-in default (a value, or {family:
    value}; None: unset, the code decides), what a change takes (now: at once through the admin API; engine: an
    engine restart; server: a server restart) and a line of documentation."""

    def __init__(self, key, env, kind, default=None, apply="engine", doc="", choices=None, lo=None, hi=None,
                 family=None, auto=None):
        self.key, self.env, self.kind, self.default, self.apply, self.doc = key, env, kind, default, apply, doc
        self.choices, self.lo, self.hi, self.family = choices, lo, hi, family
        self.auto = auto  # what an unset value means, for the documentation (default None)
        self.section, self.name = key.split(".", 1) if "." in key else ("", key)

    def default_for(self, family):
        if isinstance(self.default, dict):
            return self.default.get(family, self.default.get("qwen3_5"))
        return self.default

    def check(self, value, where):
        """The value in its type; ConfigError names `where` and what is expected."""
        k = self.kind
        if value is None:
            return None
        bad = ConfigError(f"{where}: {self.expects()}, got {value!r}")
        if k == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, int) and value in (0, 1):
                return bool(value)
            raise bad
        if k == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
                else:
                    raise bad
        elif k == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise bad
            value = float(value)
        elif k in ("str", "choice"):
            if not isinstance(value, str):
                raise bad
            if k == "choice" and value not in self.choices:
                raise bad
        elif k == "list":
            if isinstance(value, str):
                value = [v.strip() for v in value.split(",") if v.strip()]
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise bad
        elif k == "table":
            if not isinstance(value, dict):
                raise bad
        if k in ("int", "float") and ((self.lo is not None and value < self.lo) or (self.hi is not None and value > self.hi)):
            raise bad
        return value

    def expects(self):
        k = self.kind
        if k == "choice":
            return "one of " + ", ".join(repr(c) for c in self.choices)
        rng = ""
        if self.lo is not None or self.hi is not None:
            lo = "" if self.lo is None else f"{self.lo:g}"
            hi = "" if self.hi is None else f"{self.hi:g}"
            rng = f" from {lo} to {hi}" if lo and hi else f" >= {lo}" if lo else f" <= {hi}"
        return {"bool": "true or false", "int": "an integer", "float": "a number", "str": "a string",
                "list": "a list of strings", "table": "a table"}[k] + rng

    def to_env(self, value):
        """The variable's text for a value (None: unset)."""
        if value is None:
            return None
        if self.kind == "bool":
            return "1" if value else "0"
        if self.kind == "float":
            return f"{value:g}"
        if self.kind == "list":
            return ",".join(value)
        return str(value)

    def from_env(self, text):
        """A value from the variable's text (as the code reads it); ConfigError when it does not parse."""
        k = self.kind
        try:
            if k == "bool":
                return text.strip() not in ("0", "false", "False", "off")
            if k == "int":
                return int(text)
            if k == "float":
                return float(text)
            if k == "list":
                return [v.strip() for v in text.split(",") if v.strip()]
        except ValueError:
            raise ConfigError(f"{self.env}={text!r}: {self.expects()}") from None
        return text


S = Setting
KV_DTYPES = ("nvfp4", "fp8k_nvfp4v", "fp8", "bf16")
SCHEMA = [
    # ---- global: the server and the machine
    S("profile", "QJET_PROFILE", "str", None, "engine", "The profile the engine starts with (none: the built-in defaults)"),
    S("server.host", "HOST", "str", None, "server", "Address to listen on (0.0.0.0: the network; /admin has no "
      "authentication). With Docker, the address published on the host: set it in .env", auto="0.0.0.0 run directly; "
      "127.0.0.1 with Docker and the Windows package"),
    S("server.port", "PORT", "int", 8000, "server", "Port of the API and the web UI (Docker: set it in .env)", lo=1, hi=65535),
    S("server.hf_home", "HF_HOME", "str", None, "server", "Hugging Face cache the weights are downloaded to and loaded from "
      "(Docker: ./hf, a symlink moves it)", auto="the Hugging Face default; Windows package: huggingface in its folder"),
    S("server.trusted_origins", "TRUSTED_ORIGINS", "list", None, "server", "Web origins whose pages may POST from a "
      "browser, besides the server's own (`*`: any)"),
    S("server.engine_autostart", "ENGINE_AUTOSTART", "bool", True, "server", "Load the engine at the start (false: at "
      "the first request, or from /ui)", auto="true; the tray app: false"),
    S("server.idle_unload_s", "ENGINE_IDLE_UNLOAD_S", "float", 0.0, "now", "Seconds without a request after which the "
      "engine frees its VRAM (0: never)", lo=0, auto="0; the tray app: 1800"),
    S("server.stats_sample_s", "STATS_SAMPLE_S", "float", 1.0, "server", "Seconds between the GPU samples of /ui (0: none)", lo=0),
    S("server.api_dump_dir", "API_DUMP_DIR", "str", None, "server", "Debugging: write every POST body to this directory"),
    S("server.wddm_margin_gib", "WDDM_MARGIN_GIB", "float", 0.6, "engine", "VRAM kept free for the display driver", lo=0),
    S("server.ram_reserve_gib", "QJET_RAM_RESERVE_GIB", "float", 2.0, "engine", "Host RAM kept available: no start if "
      "the pinned memory an engine would add leaves less", lo=0),
    S("server.load_threads", "QJET_LOAD_THREADS", "int", 8, "engine", "Threads reading the weight files ahead of the "
      "uploads", lo=1, hi=64),
    S("server.open_ui", "OPEN_UI", "bool", True, "server", "Windows package, start.cmd: open the web UI at the start"),
    # ---- profile: the model
    S("model.weights", "WEIGHTS", "str", "gdnfp4", "engine", "The weights: a weight variant of Qwen3.8-27B NVFP4 (gdnfp4, "
      "nvidia, quasar), ORG/NAME[@REVISION] of a checkpoint, a GGUF as llama.cpp names it (ORG/NAME[@REVISION]:QUANT "
      "or a .gguf file), or a model directory"),
    S("model.spec", "SPEC", "choice", {"qwen3_5": None, QWEN4: "dflash2"}, "engine", "Speculative decoding: dspine, "
      "dflash2 or none (Qwen4-35B-A3B: on, with the drafter of model.drafter, or none)",
      choices=("dspine", "dflash2", "none"), auto="dspine (dflash2 when only DFlash2 is downloaded)"),
    S("model.drafter", "QWEN4_SPEC", "str", None, "engine", "Qwen4-35B-A3B: the drafter, loaded alone: dflash:D (D 1..7) "
      "or mtp:D", family=QWEN4, auto="dflash:7"),
    S("model.vision", "VISION", "choice", "host", "engine", "Image and video input: the vision tower in pinned host "
      "memory (host), in VRAM (fp8, bf16), or none (off)", choices=("host", "fp8", "bf16", "off")),
    S("model.mmproj", "QJET_MMPROJ", "str", None, "engine", "A GGUF's vision tower: the mmproj GGUF file",
      auto="mmproj-BF16.gguf of the GGUF's repository"),
    S("model.served_model_name", "SERVED_MODEL_NAME", "str", {"qwen3_5": "qwen3.8-27b", QWEN4: "qwen4-35b-a3b"}, "engine",
      "The model's name in /v1/models (requests may use any name)"),
    # ---- profile: the engine and its memory
    S("engine.kv_dtype", "KV_DTYPE", "choice", {"qwen3_5": "nvfp4", QWEN4: "fp8"}, "engine", "KV cache type "
      "(Qwen4-35B-A3B: bf16 is f16)", choices=KV_DTYPES),
    S("engine.max_tokens", "MAX_TOKENS", "int", 262144, "engine", "Context limit of one request (Qwen3.8-27B at most "
      "262,144; Qwen4-35B-A3B 1,048,576, past the VRAM with engine.kv_ram_gib)", lo=2048, hi=1048576),
    S("engine.max_tokens_fit", "MAX_TOKENS_FIT", "bool", True, "engine", "Lower max_tokens to what the KV pool holds "
      "(false: do not start instead)"),
    S("engine.max_seqs", "MAX_SEQS", "int", {"qwen3_5": 8, QWEN4: 4}, "engine", "Requests the engine can run at once; "
      "more wait", lo=1, hi=8),
    S("engine.vram_budget_gib", "VRAM_BUDGET_GIB", "float", None, "engine", "VRAM budget of the engine (only lowers the "
      "automatic one)", lo=4, auto="free VRAM minus server.wddm_margin_gib"),
    S("engine.min_kv_tokens", "MIN_KV_TOKENS", "int", 0, "engine", "Do not start if the KV pool would hold fewer tokens", lo=0,
      family="qwen3_5"),
    S("engine.kv_pool_tokens", "KV_POOL_TOKENS", "int", 0, "engine", "KV pool size in tokens (0: what the budget leaves)", lo=0,
      family="qwen3_5"),
    S("engine.prefill_chunk", "PREFILL_CHUNK", "int", 2048, "engine", "Prefill chunk in tokens", lo=64, hi=8192),
    S("engine.state_host_cache", "STATE_HOST_CACHE", "float", 4.0, "engine", "GiB of pinned host memory for "
      "prefix-cache checkpoints (0: no prefix cache)", lo=0),
    S("engine.checkpoint_interval", "CHECKPOINT_INTERVAL", "int", 8192, "engine", "Distance between checkpoints inside a "
      "long prompt (a multiple of 64)", lo=64),
    S("engine.act_a4x2", "Q27_ACT_A4X2", "choice", "off", "engine", "Qwen3.8-27B NVFP4, the quality mode: two-term "
      "NVFP4 activations in every NVFP4 layer (all) or in decode / verify only (decode)",
      choices=("off", "decode", "all"), family="qwen3_5"),
    S("engine.image_max_pixels", "IMAGE_MAX_PIXELS", "int", 4194304, "engine", "Images are resized to at most this many "
      "pixels", lo=3136),
    S("engine.image_tokens", "IMAGE_TOKENS", "int", None, "engine", "Rows of the image table in pinned host memory",
      lo=1, auto="16,384, or what engine.prefill_chunk and engine.image_max_pixels need"),
    S("engine.video_max_tokens", "VIDEO_MAX_TOKENS", "int", None, "engine", "Tokens of a video at most", lo=1,
      auto="the checkpoint's 12,288"),
    S("engine.video_max_frames", "VIDEO_MAX_FRAMES", "int", None, "engine", "Frames sampled from a video at most", lo=1,
      auto="the checkpoint's 768"),
    S("engine.idx_dtype", "QWEN4_IDX_DTYPE", "choice", "fp8", "engine", "Qwen4-35B-A3B: the indexer's keys in the KV",
      choices=("fp8", "bf16", "fp32"), family=QWEN4),
    S("engine.ple_io", "QWEN4_PLE_IO", "choice", None, "engine", "Qwen4-35B-A3B: the n-gram table read from its file "
      "as needed (ssd) or held in pinned RAM (ram, 11.5 GB)", choices=("ssd", "ram"), family=QWEN4, auto="ssd"),
    S("engine.experts_ram_gib", "QWEN4_EXPERTS_RAM_GIB", "float", None, "engine", "Qwen4-35B-A3B: GiB of experts in "
      "pinned host RAM instead of VRAM", lo=0, family=QWEN4, auto="0"),
    S("engine.experts_adapt", "QWEN4_EXPERTS_ADAPT", "str", None, "engine", "Qwen4-35B-A3B with experts in RAM: swap "
      "them as the routing changes (1, 0, or every:swaps[:every:swaps])", family=QWEN4, auto="1 (1:32:2:16)"),
    S("engine.experts_stage", "QWEN4_EXPERTS_STAGE", "int", None, "engine", "Qwen4-35B-A3B with experts in RAM: a "
      "prefill of at least this many tokens copies a layer's RAM experts ahead (0: never)", lo=0, family=QWEN4,
      auto="8 tokens per MiB of a layer's experts in RAM"),
    S("engine.experts_lend_gib", "QWEN4_EXPERTS_LEND", "float", None, "engine", "Qwen4-35B-A3B: GiB of VRAM experts the "
      "KV pool may borrow", lo=0, family=QWEN4, auto="0"),
    S("engine.kv_ram_gib", "QWEN4_KV_RAM_GIB", "float", None, "engine", "Qwen4-35B-A3B: GiB of pinned host RAM the KV "
      "pool goes on into past the VRAM", lo=0, family=QWEN4, auto="0"),
    S("engine.kv_stage_mib", "QWEN4_KV_STAGE_MIB", "int", None, "engine", "Qwen4-35B-A3B with engine.kv_ram_gib: MiB of "
      "VRAM prefill stages host KV pages through", lo=1, family=QWEN4, auto="one sequence's worth"),
    S("engine.ckpt_kv_ram_gib", "QJET_KV_RAM_GIB", "float", None, "engine", "Qwen4-35B-A3B: GiB of pinned host RAM for "
      "prefix-cache checkpoints' KV pages instead of dropping them", lo=0, family=QWEN4, auto="0"),
    # ---- profile: scheduling
    S("scheduler.admit_kv", "ADMIT_KV", "bool", True, "now", "A waiting request starts only when the KV pool can take it"),
    S("scheduler.kv_reserve_tokens", "KV_RESERVE_TOKENS", "int", 4096, "now", "Output tokens per request admit_kv keeps "
      "room for", lo=0),
    S("scheduler.min_seq_tps", "MIN_SEQ_TPS", "float", 0.0, "now", "Start another request only if each keeps this many "
      "tok/s (0: off)", lo=0),
    S("scheduler.decode_share", "DECODE_SHARE", "float", 0.5, "engine", "Seconds of decoding per second of prefill", lo=0),
    S("scheduler.sched_quantum_ms", "SCHED_QUANTUM_MS", "float", 50.0, "engine", "Decode turn of a request", lo=1),
    S("scheduler.batch_decode", "BATCH_DECODE", "bool", True, "engine", "Requests in decode step together"),
    # ---- profile: the defaults of a request (the request's own values win)
    S("request_defaults.temperature", None, "float", 1.0, "now", "Sampling temperature", lo=0),
    S("request_defaults.top_p", None, "float", 0.95, "now", "top_p", lo=0, hi=1),
    S("request_defaults.top_k", None, "int", 20, "now", "top_k (0 or less: none)"),
    S("request_defaults.min_p", None, "float", 0.0, "now", "min_p", lo=0, hi=1),
    S("request_defaults.presence_penalty", None, "float", 0.0, "now", "presence_penalty", lo=-2, hi=2),
    S("request_defaults.frequency_penalty", None, "float", 0.0, "now", "frequency_penalty", lo=-2, hi=2),
    S("request_defaults.max_tokens", None, "int", None, "now", "Output tokens of a request that sets none (OpenAI chat "
      "and Responses; Anthropic requests always set it; completions: 16)", lo=1, auto="up to the context limit"),
    S("request_defaults.reasoning_effort", None, "str", None, "now", "reasoning_effort of a request that does not set "
      "its reasoning (none: no reasoning)", auto="the model's default (high)"),
    S("request_defaults.chat_template_kwargs", None, "table", None, "now", "chat_template_kwargs, merged key by key "
      "under the request's own"),
]
BY_KEY = {s.key: s for s in SCHEMA}
BY_ENV = {s.env: s for s in SCHEMA if s.env}
SECTIONS = ("model", "engine", "scheduler", "request_defaults")  # (the tables of a profile, besides env)
PROFILE_META = ("description", "extends")


def is_global(s):
    return s.section == "server" or s.key == "profile"


# ------------------------------------------------------------ files


def user_path(environ=None):
    environ = os.environ if environ is None else environ
    return pathlib.Path(environ.get("QJET_CONFIG") or ROOT / "config/qjet.toml")


def read_toml(path):
    """The table of a TOML file ({} when it does not exist); ConfigError with the file's name when it does not parse."""
    try:
        text = pathlib.Path(path).read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: not UTF-8 ({e})") from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def suggest(name, names):
    close = difflib.get_close_matches(name, list(names), n=1)
    return f" (did you mean {close[0]!r}?)" if close else ""


def check_profile(data, where):
    """Checks a profile's table (unknown keys, types); returns it with values in their types."""
    out = {}
    for k, v in data.items():
        if k in PROFILE_META:
            if not isinstance(v, str):
                raise ConfigError(f"{where}.{k}: a string")
            out[k] = v
        elif k == "env":
            if not isinstance(v, dict) or not all(isinstance(x, (str, int, float, bool)) for x in v.values()):
                raise ConfigError(f"{where}.env: a table of variables (strings or numbers)")
            out[k] = {str(n): ("1" if x is True else "0" if x is False else str(x)) for n, x in v.items()}
        elif k in SECTIONS:
            if not isinstance(v, dict):
                raise ConfigError(f"{where}.{k}: a table ([{k}])")
            sec = {}
            for name, value in v.items():
                s = BY_KEY.get(f"{k}.{name}")
                if s is None:
                    names = [x.name for x in SCHEMA if x.section == k]
                    raise ConfigError(f"{where}.{k}: unknown setting {name!r}{suggest(name, names)}")
                sec[name] = s.check(value, f"{where}.{k}.{name}")
            out[k] = sec
        else:
            raise ConfigError(f"{where}: unknown key {k!r}{suggest(k, SECTIONS + PROFILE_META + ('env',))}")
    return out


class Config:
    """The shipped profiles, the user's file and the environment; resolve() gives the settings of a profile."""

    def __init__(self, environ=None, path=None, profile_dir=PROFILE_DIR, package=None):
        self.environ = dict(os.environ if environ is None else environ)
        self.path = pathlib.Path(path) if path else user_path(self.environ)
        self.user = read_toml(self.path)
        package = PACKAGE_FILE if package is None else package  # (False: none)
        self.package, self.package_profile = self.read_package(pathlib.Path(package) if package else None)
        self.shipped = {}
        for f in sorted(pathlib.Path(profile_dir).glob("*.toml")):
            self.shipped[f.stem] = check_profile(read_toml(f), f.stem)
        unknown = set(self.user) - {"profile", "server", "profiles"}
        if unknown:
            k = sorted(unknown)[0]
            hint = suggest(k, ("profile", "server", "profiles"))
            if k in SECTIONS:
                hint = f" (a profile's [{k}] goes under [profiles.NAME.{k}])"
            raise ConfigError(f"{self.path}: unknown key {k!r}{hint}")
        if "profile" in self.user and not isinstance(self.user["profile"], str):
            raise ConfigError(f"{self.path}: profile: the name of a profile")
        self.server = {}
        for name, value in (self.user.get("server") or {}).items():
            s = BY_KEY.get(f"server.{name}")
            if s is None:
                raise ConfigError(f"{self.path}: [server] unknown setting {name!r}"
                                  f"{suggest(name, [x.name for x in SCHEMA if x.section == 'server'])}")
            self.server[name] = s.check(value, f"{self.path}: server.{name}")
        self.users = {}
        profiles = self.user.get("profiles") or {}
        if not isinstance(profiles, dict):
            raise ConfigError(f"{self.path}: profiles: tables [profiles.NAME]")
        for name, data in profiles.items():
            if not isinstance(data, dict):
                raise ConfigError(f"{self.path}: profiles.{name}: a table")
            for k in data:
                if f"{name}.{k}" in self.shipped or (k not in SECTIONS + PROFILE_META + ("env",) and "." in k + name):
                    raise ConfigError(f'{self.path}: [profiles.{name}.{k}]: a name with a dot is quoted: '
                                      f'[profiles."{name}.{k}"]')
            self.users[name] = check_profile(data, f"{self.path}: profiles.{name}")

    def read_package(self, path):
        """The package's defaults: ({server key: value}, profile or None), [launcher.NAME] over [server]."""
        data = read_toml(path) if path else {}
        unknown = set(data) - {"profile", "server", "launcher"}
        if unknown:
            raise ConfigError(f"{path}: unknown key {sorted(unknown)[0]!r}")
        tables = [data.get("server") or {}]
        launcher = self.env_value("QJET_LAUNCHER")
        if launcher:
            tables.append(((data.get("launcher") or {}).get(launcher) or {}))
        out = {}
        for table in tables:
            for name, value in table.items():
                s = BY_KEY.get(f"server.{name}")
                if s is None:
                    raise ConfigError(f"{path}: unknown server setting {name!r}")
                out[name] = s.check(value, f"{path}: server.{name}")
        return out, data.get("profile")

    # ------------------------------------------------------------ profiles

    def env_value(self, name):
        """A variable of the environment, None when unset or empty (as the engine's qjet_env)."""
        v = self.environ.get(name)
        return v if v else None

    def profile_name(self):
        """The profile chosen: QJET_PROFILE, else `profile` of the user's file, else the package's; None: the built-in
        defaults."""
        return self.env_value("QJET_PROFILE") or self.user.get("profile") or self.package_profile or None

    def table(self, name):
        if name in self.users:
            return self.users[name], "user"
        if name in self.shipped:
            return self.shipped[name], "shipped"
        raise ConfigError(f"no profile {name!r}{suggest(name, self.names())} (profiles: {', '.join(self.names())})")

    def names(self):
        return sorted(set(self.shipped) | set(self.users))

    def chain(self, name):
        """The profile and the ones it extends, the most basic first. A user's profile of a shipped one's name
        replaces it; one that extends its own name extends the shipped one."""
        out, seen = [], []
        while name:
            if name in seen:
                raise ConfigError(f"profile {seen[0]!r}: extends goes round ({' -> '.join(seen + [name])})")
            seen.append(name)
            data, source = self.table(name)
            if source == "user" and data.get("extends") == name:
                if name not in self.shipped:
                    raise ConfigError(f"profile {name!r} extends itself, and no shipped profile has that name")
                out.append((name, data, "user"))
                out.append((name, self.shipped[name], "shipped"))
                name = self.shipped[name].get("extends")
                continue
            out.append((name, data, source))
            name = data.get("extends")
        return out[::-1]

    def profiles(self):
        """[{name, description, source, extends, error}] of every profile."""
        out = []
        for name in self.names():
            data, source = self.table(name)
            entry = {"name": name, "description": data.get("description", ""), "source": source,
                     "extends": data.get("extends")}
            try:
                r = self.resolve(name)
                entry["weights"], entry["family"] = r.values["model.weights"], r.family
            except ConfigError as e:
                entry["error"] = str(e)
            out.append(entry)
        return out

    # ------------------------------------------------------------ resolving

    def resolve(self, profile=None):
        """The settings of a profile (default: the chosen one) with the global settings and the environment."""
        name = profile if profile is not None else self.profile_name()
        layers = []  # (source, {key: value}, {env name: text})
        layers.append(("package", {f"server.{k}": v for k, v in self.package.items()}, {}))
        layers.append(("global", {f"server.{k}": v for k, v in self.server.items()}, {}))
        if name:
            for pname, data, source in self.chain(name):
                vals = {f"{sec}.{k}": v for sec in SECTIONS for k, v in (data.get(sec) or {}).items()}
                layers.append((f"profile {pname}", vals, data.get("env") or {}))
        values, sources, raw = {}, {}, {}
        for source, vals, env in layers:
            for k, v in vals.items():
                if k == "request_defaults.chat_template_kwargs" and isinstance(values.get(k), dict):
                    v = dict(values[k], **v)  # (key by key, as a request's own over the profile's)
                values[k], sources[k] = v, source
            raw.update(env)
        envset, shadowed = {}, []
        for s in SCHEMA:
            if s.env and s.key != "profile" and (text := self.env_value(s.env)) is not None:
                envset[s.key] = text
                if sources.get(s.key, "default") not in ("default", "package") and s.from_env(text) != values[s.key]:
                    shadowed.append(f"{s.key}: {s.env}={text} of the environment over {toml_value(values[s.key])} of "
                                    f"the {sources[s.key]}")
                values[s.key], sources[s.key] = s.from_env(text), "environment"
        home = values.get("server.hf_home")
        if home and sources["server.hf_home"] != "environment" and not os.path.isabs(os.path.expanduser(home)):
            values["server.hf_home"] = home = os.path.normpath(os.path.join(self.path.parent, home))  # (the file's folder)
        weights = values.get("model.weights", BY_KEY["model.weights"].default)
        fam = family_of(weights, home)
        notes = shadowed
        for s in SCHEMA:
            if s.key not in values:
                values[s.key], sources[s.key] = s.default_for(fam), "default"
            elif s.family and s.family != fam and sources[s.key] not in ("default",) and values[s.key] is not None:
                notes.append(f"{s.key}: only for {'Qwen4-35B-A3B' if s.family == QWEN4 else 'Qwen3.8-27B'} (ignored "
                             f"with {weights})")
        values["profile"], sources["profile"] = name, ("environment" if self.env_value("QJET_PROFILE") else
                                                       "global" if self.user.get("profile") else
                                                       "package" if name else "default")
        return Resolved(name, fam, values, sources, raw, envset, notes)


class Resolved:
    """The settings of one profile: values and sources by key, the family, the profile's raw variables ([env])."""

    def __init__(self, profile, family, values, sources, raw_env, from_env, notes):
        self.profile, self.family, self.values, self.sources = profile, family, values, sources
        self.raw_env, self.from_env, self.notes = raw_env, from_env, notes

    def __getitem__(self, key):
        return self.values[key]

    def request_defaults(self):
        return {s.name: self.values[s.key] for s in SCHEMA if s.section == "request_defaults"}

    def environ(self):
        """{variable: text or None (unset)} that the server sets for this profile: the values of the global settings
        and the profile (the built-in defaults stay unset: the code has them), and the profile's [env] (the
        environment's own variables are left as they are)."""
        out = {}
        for s in SCHEMA:
            if not s.env or s.key == "profile" or self.sources[s.key] in ("environment",):
                continue
            out[s.env] = s.to_env(self.values[s.key]) if self.sources[s.key] != "default" else None
        for k, v in self.raw_env.items():
            out[k] = v
        return out

    def as_json(self):
        return {"profile": self.profile, "family": self.family, "notes": self.notes,
                "settings": [{"key": s.key, "value": self.values[s.key], "source": self.sources[s.key], "env": s.env,
                              "apply": s.apply} for s in SCHEMA],
                "env": self.raw_env}


def family_of(weights, hf_home=None):
    """qwen4_moe for Qwen4-35B-A3B weights, else qwen3_5: from the model's config when it is downloaded (in hf_home,
    default: the one paths.py has), else the name."""
    try:
        sys.path.insert(0, str(ROOT / "reference"))
        from qwen27b import paths

        hub = paths.HF_HUB
        try:
            if hf_home:
                paths.HF_HUB = pathlib.Path(hf_home) / "hub"
            return QWEN4 if paths.model_type(weights) == QWEN4 else "qwen3_5"
        finally:
            paths.HF_HUB = hub
    except (FileNotFoundError, ValueError, ImportError, KeyError, OSError):
        return QWEN4 if re.search(r"qwen4", weights or "", re.I) else "qwen3_5"


# ------------------------------------------------------------ the server's environment


class Environ:
    """The server process's environment under a profile: what the environment had at the start (its own variables
    always win) and what the current profile set; switch() changes the profile in place."""

    def __init__(self, environ=None):
        self.environ = os.environ if environ is None else environ
        for s in SCHEMA:  # (an empty variable is unset, as compose passes the unset ones)
            if s.env and self.environ.get(s.env) == "":
                del self.environ[s.env]
        self.own = {k: v for k, v in self.environ.items()}
        self.applied = {}

    def apply(self, resolved):
        """Sets the variables of a resolved profile, and unsets those the previous profile set that it does not."""
        want = {k: v for k, v in resolved.environ().items() if k not in self.own}
        for k in self.applied:
            if k not in want or want[k] is None:
                self.environ.pop(k, None)
        for k, v in want.items():
            if v is None:
                self.environ.pop(k, None)
            else:
                self.environ[k] = v
        self.applied = {k: v for k, v in want.items() if v is not None}
        paths = sys.modules.get("qwen27b.paths")  # (it reads HF_HOME at its import, which resolving may have done)
        if paths is not None and self.environ is os.environ:
            paths.HF_HUB = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"
        return self.applied


def apply_environ(environ=None):
    """For the scripts the server starts or that run beside it (download_weights.py, plan.py): this process's
    environment under the chosen profile, as the server has it. Returns the resolved settings."""
    env = Environ(environ)
    resolved = Config(environ=env.environ).resolve()
    env.apply(resolved)
    return resolved


# ------------------------------------------------------------ writing the user's file


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{toml_key(k)} = {toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"no TOML for {v!r}")


def toml_key(k):
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


HEADER = re.compile(r"^\s*\[\s*([^\[\]]+?)\s*\]\s*(#.*)?$")


def header_keys(header):
    """The keys of a table header's text (profiles."qwen3.8-27b".engine: profiles, qwen3.8-27b, engine)."""
    try:
        d = tomllib.loads(f"[{header}]\n")
    except tomllib.TOMLDecodeError:
        return None
    keys = []
    while d:
        k = next(iter(d))
        keys.append(k)
        d = d[k]
    return keys


def edit_text(text, table, key, value):
    """The text with `key` of `table` (its keys, as a tuple; (): the top level) set to value (None: removed), keeping
    the other lines and their comments."""
    table = tuple(table)
    lines = text.splitlines()
    start, end = 0, len(lines)
    if table:
        start = None
        for i, line in enumerate(lines):
            m = HEADER.match(line)
            if m and header_keys(m.group(1)) == list(table):
                start = i + 1
                break
    if start is not None:
        for j in range(start, len(lines)):
            if HEADER.match(lines[j]) or lines[j].lstrip().startswith("[["):
                end = j
                break
    key_re = re.compile(rf"^\s*{re.escape(toml_key(key))}\s*=")
    if start is not None:
        for j in range(start, end):
            if key_re.match(lines[j]):
                if value is None:
                    del lines[j]
                else:
                    lines[j] = f"{toml_key(key)} = {toml_value(value)}"
                return "\n".join(lines) + "\n"
    if value is None:
        return text
    line = f"{toml_key(key)} = {toml_value(value)}"
    if start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += ([""] if lines else []) + [f"[{'.'.join(toml_key(k) for k in table)}]", line]
    else:
        at = end
        while at > start and not lines[at - 1].strip():
            at -= 1
        lines.insert(at, line)
    return "\n".join(lines) + "\n"


def set_value(path, key, value, profile=None):
    """Writes a setting into the user's file: a global one, or one of a profile ([profiles.NAME.section], made if
    missing: a profile that extends the shipped one of that name if there is one). Checks the value and the
    result; returns the file's new text."""
    path = pathlib.Path(path)
    s = BY_KEY.get(key)
    if s is None and key not in PROFILE_META:
        raise ConfigError(f"unknown setting {key!r}{suggest(key, list(BY_KEY) + list(PROFILE_META))}")
    if s is not None:
        value = s.check(value, key)
    elif value is not None and not isinstance(value, str):
        raise ConfigError(f"{key}: a string")
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        text = ""
    if key == "profile":
        if value is not None:
            Config(environ={}, path=path).table(value)  # (exists)
        lines = text.splitlines()
        first = next((i for i, l in enumerate(lines) if HEADER.match(l)), len(lines))
        new = edit_text("\n".join(lines[:first]) + "\n", (), "profile", value).rstrip("\n").splitlines()
        rest = lines[first:]
        text = "\n".join(new + ([""] if rest and new and new[-1].strip() else []) + rest) + "\n"
    elif s is not None and is_global(s):
        text = edit_text(text, ("server",), s.name, value)
    else:
        if not profile:
            raise ConfigError(f"{key}: a setting of a profile (--profile NAME)")
        current = read_toml(path) if text else {}
        if profile not in (current.get("profiles") or {}):
            base = Config(environ={}, path=path).shipped
            if profile in base:
                text = edit_text(text, ("profiles", profile), "extends", profile)
        if key in PROFILE_META:
            text = edit_text(text, ("profiles", profile), key, value)
        else:
            section, name = key.split(".", 1)
            text = edit_text(text, ("profiles", profile, section), name, value)
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"the change would make {path} unreadable: {e}") from None
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(text, encoding="utf-8")
    try:
        Config(environ={}, path=tmp)
    except ConfigError:
        tmp.unlink()
        raise
    os.replace(tmp, path)
    return text


# ------------------------------------------------------------ migration from variables


def read_env_file(path):
    """{NAME: value} of an .env file or the [env] section of a settings.ini."""
    text = pathlib.Path(path).read_bytes()
    if text[:2] == b"\xff\xfe":
        text = text.decode("utf-16")
    else:
        text = text.decode("utf-8-sig", errors="replace")
    out, in_env, ini = {}, True, False
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in ";#":
            continue
        if line.startswith("["):
            ini = True
            in_env = line.lower() == "[env]"
            continue
        if in_env and "=" in line:
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            out[k.upper() if ini else k] = v.strip().strip('"').strip("'")
    return out


def migrate(variables):
    """The text of a qjet.toml with the variables as global settings and a profile `custom` (extending the shipped
    profile of their model) that the file chooses; variables the schema does not know go to the profile's [env]."""
    glob, prof, raw = {}, {}, {}
    for k, v in variables.items():
        s = BY_ENV.get(k)
        if v == "":
            continue
        if s is None:
            raw[k] = v
        elif s.key != "profile":
            (glob if is_global(s) else prof)[s.key] = s.check(s.from_env(v), k)
    weights = str(prof.get("model.weights", "gdnfp4"))
    if family_of(weights) == QWEN4:
        base = "qwen4-35b"
    elif ":" in weights or weights.endswith(".gguf"):
        base = "qwen3.8-27b-gguf"
    else:
        base = "qwen3.8-27b"
    lines = ["# QJet settings (docs/configuration.md). Made from variables by `config.py migrate`.", "",
             'profile = "custom"', ""]
    if glob:
        lines.append("[server]")
        lines += [f"{BY_KEY[k].name} = {toml_value(v)}" for k, v in glob.items()]
        lines.append("")
    lines += ["[profiles.custom]", f'extends = "{base}"', ""]
    for sec in SECTIONS:
        items = [(BY_KEY[k].name, v) for k, v in prof.items() if BY_KEY[k].section == sec]
        if items:
            lines.append(f"[profiles.custom.{sec}]")
            lines += [f"{n} = {toml_value(v)}" for n, v in items]
            lines.append("")
    if raw:
        lines.append("[profiles.custom.env]")
        lines += [f"{toml_key(k)} = {toml_value(v)}" for k, v in raw.items()]
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------ by variable (the tray app)


def adopt_legacy(path, legacy):
    """Writes the user's file from a settings.ini of an older package when there is no user's file yet; whether it
    did."""
    path, legacy = pathlib.Path(path), pathlib.Path(legacy)
    if path.exists() or not legacy.is_file():
        return False
    text = migrate(read_env_file(legacy))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    Config(environ={}, path=tmp)  # (it reads)
    os.replace(tmp, path)
    return True


def vars_answer(cfg, profile=None):
    """The settings of a profile by variable, as the tray app shows them: {variable: {value (text, null: unset),
    source, in_file}}, with the chosen profile and the profiles."""
    r = cfg.resolve(profile)
    out = {}
    for s in SCHEMA:
        if s.env:
            src = r.sources[s.key]
            value = r.values[s.key] if s.key != "profile" else r.profile
            out[s.env] = {"value": s.to_env(value), "source": src, "global": is_global(s),
                          "in_file": src == "global" or src.startswith("profile ")}
    return {"file": str(cfg.path), "profile": r.profile, "chosen": cfg.profile_name(), "family": r.family,
            "notes": r.notes, "profiles": cfg.profiles(), "vars": out}


def set_vars(path, request):
    """Writes {"profile": NAME, "vars": {VARIABLE: text or null}}: `profile` chosen in the file, the global settings in
    [server], the others in that profile (default: the chosen one). Returns the keys written."""
    path = pathlib.Path(path)
    variables = dict(request.get("vars") or {})
    name = request.get("profile") or variables.pop("QJET_PROFILE", None)
    variables.pop("QJET_PROFILE", None)
    values = {}
    for var, text in variables.items():  # (all checked before anything is written)
        s = BY_ENV.get(var)
        if s is None:
            raise ConfigError(f"unknown variable {var!r}")
        values[s.key] = None if text is None or text == "" else s.check(s.from_env(str(text)), var)
    written = []
    if name and name != Config(path=path).user.get("profile"):
        set_value(path, "profile", name)
        written.append("profile")
    target = name or Config(path=path).profile_name()
    for key, value in values.items():
        s = BY_KEY[key]
        if not is_global(s) and not target:
            raise ConfigError(f"{s.key}: a setting of a profile, and none is chosen")
        set_value(path, s.key, value, None if is_global(s) else target)
        written.append(s.key)
    return written


# ------------------------------------------------------------ documentation


def schema_markdown():
    """The settings as Markdown, one table per table of the files, with their meaning in detail (settings_doc.py):
    the sections "Global settings" and "Profile settings" of docs/configuration.md."""
    from settings_doc import DETAILS

    # (which model a setting is for, where the family alone does not say all)
    models = {"model.mmproj": "both (GGUF weights)", "engine.act_a4x2": "Qwen3.8-27B: NVFP4 weights"}
    titles = {"model": "`[model]`: the model", "engine": "`[engine]`: memory and the engine",
              "scheduler": "`[scheduler]`: requests at once", "request_defaults": "`[request_defaults]`: a request's options"}
    out = ["## Global settings", "",
           "The top level and `[server]` of the file: the server and the machine, the same whatever profile runs, for "
           "both models.", "",
           "**Key** is the name in the file (under `[server]`, except `profile`). **Variable** is the environment "
           "variable of the same setting, which wins over the file: for `.env` with Docker, the shell, or a test run; "
           "the code reads the variables, and the server sets them from the file.", ""]

    def table(rows, keyed, model_column):
        out.extend(["| Key | Variable | " + ("Models | " if model_column else "") + "Default | Takes effect | Meaning |",
                    "| --- | --- | " + ("--- | " if model_column else "") + "--- | --- | --- |"])
        for s in rows:
            if s.auto is not None:
                d = s.auto
            elif isinstance(s.default, dict):
                d = "; ".join(f"{'Qwen4-35B-A3B' if f == QWEN4 else 'Qwen3.8-27B'} `{toml_value(v) if v is not None else 'auto'}`"
                              for f, v in s.default.items())
            else:
                d = "unset" if s.default is None else f"`{toml_value(s.default)}`"
            apply = {"now": "at once (admin API)", "engine": "engine restart", "server": "server restart"}[s.apply]
            if s.section == "request_defaults":
                apply = "the next request"
            meaning = DETAILS.get(s.key) or (s.doc + ("" if s.kind != "choice" else f": {', '.join(f'`{c}`' for c in s.choices)}"))
            meaning = re.sub(r"(?<!\\)[|]", r"\\|", meaning)  # (a | of the text, not one already escaped)
            which = ""
            if model_column:
                which = models.get(s.key) or {None: "both", QWEN4: "Qwen4-35B-A3B"}.get(s.family, "Qwen3.8-27B")
                which += " | "
            out.append(f"| `{keyed(s)}` | {f'`{s.env}`' if s.env else ''} | {which}{d} | {apply} | {meaning} |")
        out.append("")

    table([s for s in SCHEMA if is_global(s)], lambda s: s.key.replace("server.", ""), False)
    out += ["## Profile settings", "",
            "The tables of a profile (`[profiles.NAME.model]` and so on in the file; `[model]` and so on in a shipped "
            "one). Each setting but `[request_defaults]` also has a variable, which wins over every profile. "
            "**Models** says which model a setting is for: a setting of the other model's is ignored (the server's "
            "log and `config.py show` say so), and a default that differs by model is given for each.", ""]
    for sec in ("model", "engine", "scheduler", "request_defaults"):
        out += [f"### {titles[sec]}", ""]
        table([s for s in SCHEMA if s.section == sec], lambda s: s.name, True)
    return "\n".join(out)


# ------------------------------------------------------------ command line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="the user's file (default: QJET_CONFIG, else config/qjet.toml)")
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("show")
    p.add_argument("--profile")
    sub.add_parser("list")
    p = sub.add_parser("env")
    p.add_argument("--profile")
    p = sub.add_parser("set")
    p.add_argument("key")
    p.add_argument("value", nargs="?")
    p.add_argument("--profile")
    p.add_argument("--unset", action="store_true")
    p = sub.add_parser("migrate")
    p.add_argument("file")
    p = sub.add_parser("vars")
    p.add_argument("--profile")
    p.add_argument("--legacy", help="a settings.ini to make the user's file from when it does not exist")
    sub.add_parser("set-vars")
    sub.add_parser("schema")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "schema":
            print(schema_markdown())
            return 0
        if a.cmd == "migrate":
            print(migrate(read_env_file(a.file)), end="")
            return 0
        if a.cmd == "set-vars":
            path = pathlib.Path(a.config) if a.config else user_path()
            written = set_vars(path, json.loads(os.environ.get("QJET_SET_REQUEST") or sys.stdin.read() or "{}"))
            print(json.dumps({"ok": True, "file": str(path), "written": written}))
            return 0
        if a.cmd == "vars":
            path = pathlib.Path(a.config) if a.config else user_path()
            adopted = bool(a.legacy) and adopt_legacy(path, a.legacy)
            print(json.dumps({**vars_answer(Config(path=path), a.profile), "adopted": adopted}))
            return 0
        if a.cmd == "set":
            path = pathlib.Path(a.config) if a.config else user_path()
            if a.unset:
                value = None
            elif a.value is None:
                raise ConfigError("set: a value (or --unset)")
            else:
                try:
                    value = tomllib.loads(f"v = {a.value}")["v"]
                except tomllib.TOMLDecodeError:
                    value = a.value  # (a bare string)
            set_value(path, a.key, value, a.profile)
            print(json.dumps({"ok": True, "file": str(path)}) if a.json else f"{a.key} written to {path}")
            return 0
        cfg = Config(path=a.config)
        if a.cmd == "list":
            listed = cfg.profiles()
            if a.json:
                print(json.dumps({"profile": cfg.profile_name(), "file": str(cfg.path), "profiles": listed}))
            else:
                for e in listed:
                    mark = "*" if e["name"] == cfg.profile_name() else " "
                    print(f"{mark} {e['name']:24} {e['source']:8} {e.get('error') or e['description']}")
            return 0
        r = cfg.resolve(a.profile)
        if a.cmd == "env":
            env = r.environ()
            if a.json:
                print(json.dumps(env))
            else:
                for k, v in env.items():
                    if v is not None:
                        print(f"{k}={v}")
            return 0
        if a.json:
            print(json.dumps(r.as_json()))
        else:
            print(f"profile: {r.profile or '(none: the built-in defaults)'}  model family: {r.family}  file: {cfg.path}")
            for s in SCHEMA:
                if s.key == "profile":
                    continue
                v = r.values[s.key]
                print(f"  {s.key:36} {'unset' if v is None else toml_value(v):28} {r.sources[s.key]}")
            for k, v in r.raw_env.items():
                print(f"  env.{k:32} {v:28} profile")
            for n in r.notes:
                print(f"note: {n}")
        return 0
    except ConfigError as e:
        if a.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

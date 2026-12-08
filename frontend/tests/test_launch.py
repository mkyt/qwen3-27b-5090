"""Start settings of the engine (launch.py) and the device memory their plans assume (stats.Hub.plan_device). The
plans themselves need libq27 and the weights' headers (no GPU); without them those tests are skipped."""

import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import launch  # noqa: E402
from test_stats import hub  # noqa: E402

GiB = 1 << 30
DEFAULTS = {"weights": "gdnfp4", "kv_dtype": "nvfp4", "spec": "dspine", "vision": "host", "max_seqs": 8,
            "max_tokens": 262144, "vram_budget_gib": None, "act_a4x2": "off"}
DEVICE = (int(30.20 * GiB), int(31.82 * GiB))  # (free at the start, total) of an engine on the RTX 5090 under WSL2


def settings():
    return launch.Launch({"prefill_chunk": 2048, "engine_python": str(ROOT / "engine/python")}, dict(DEFAULTS))


def test_auto_budget_is_the_engines():
    # memory.cc budget_for: min(free - 0.6, 30.3 - used); the engine logged 28.69 GiB for this device.
    assert abs(launch.auto_budget(*DEVICE) / GiB - 28.68) < 0.01


def test_validate():
    lc = settings()
    assert lc.validate({"kv_dtype": "fp8", "vram_budget_gib": 20}) == dict(DEFAULTS, kv_dtype="fp8", vram_budget_gib=20.0)
    assert lc.settings == DEFAULTS  # (validate does not change them)
    for bad in ({"kv_dtype": "int4"}, {"max_seqs": 9}, {"max_seqs": 2.0}, {"max_tokens": 1 << 20}, {"vision": True},
                {"vram_budget_gib": 2}, {"vram_budget_gib": "auto"}, {"what": 1}, {"weights": "/elsewhere"}):
        with pytest.raises(ValueError):
            lc.validate(bad)
    with pytest.raises(ValueError, match="at most the automatic budget"):
        lc.validate({"vram_budget_gib": 30}, device=DEVICE)
    assert lc.validate({"vram_budget_gib": 28.5}, device=DEVICE)["vram_budget_gib"] == 28.5


def test_qwen4_context_up_to_1m():
    # Qwen4-35B-A3B's native context (its KV past the VRAM in host RAM, QWEN4_KV_RAM_GIB); 27B's stays 262,144
    lc = settings()
    lc.model = "qwen4_moe"
    assert lc.validate({"max_tokens": 1 << 20})["max_tokens"] == 1 << 20
    with pytest.raises(ValueError):
        lc.validate({"max_tokens": (1 << 20) + 1024})
    lc.model = "qwen3_5"
    with pytest.raises(ValueError):
        lc.validate({"max_tokens": 1 << 20})


def test_env_changes_name_what_changed_since_the_start():
    lc = object.__new__(launch.Launch)
    lc.settings = lc.at_start = dict(DEFAULTS, vram_budget_gib=28.0)
    assert lc.env_changes() == {}
    lc.settings = dict(lc.at_start, kv_dtype="fp8", max_seqs=4, vram_budget_gib=None)
    assert lc.env_changes() == {"KV_DTYPE": "fp8", "MAX_SEQS": "4", "VRAM_BUDGET_GIB": ""}
    lc.settings = dict(lc.at_start, act_a4x2="decode")
    assert lc.env_changes() == {"Q27_ACT_A4X2": "decode"}


def test_act_a4x2_setting():
    """The quality mode (Q27_ACT_A4X2) as the engine reads the variable (a number or the setting's name, which the
    engine is given and keep_env lists)."""
    for v, s in (("", "off"), (None, "off"), ("0", "off"), ("2", "decode"), ("1", "all"), (" 3 ", "all"), ("decode", "decode"),
                 ("off", "off"), ("all", "all")):
        assert launch.act_a4x2_setting(v) == s
    with pytest.raises(ValueError):
        launch.act_a4x2_setting("on")
    lc = settings()
    for bad in ({"act_a4x2": "2"}, {"act_a4x2": True}, {"act_a4x2": None}):
        with pytest.raises(ValueError):
            lc.validate(bad)
    # Settings without it (a client from before): off.
    old = {k: v for k, v in DEFAULTS.items() if k != "act_a4x2"}
    assert lc.validate({}, base=old)["act_a4x2"] == "off"


def test_plan_device():
    h = hub()
    assert h.plan_device() == (None, None)
    h.samples.append({"t": 0, "used": 1 * GiB, "total": 32 * GiB})
    h.engine_state = "stopped"
    assert h.plan_device() == ((31 * GiB - h.context_bytes, 32 * GiB), "nvml")
    # A started engine: its free memory at the start, and the CUDA context measured against NVML before it.
    h.baseline_used, h.nvml_total = 1 * GiB, 32 * GiB
    h.engine_state = "ready"
    h.set_snapshot({"t": 1.0, "seqs": [], "device": {"free_at_start": 30 * GiB, "total": 31.9 * GiB}})
    assert h.plan_device() == ((30 * GiB, 31.9 * GiB), "engine")
    assert h.context_bytes == 1 * GiB
    h.engine_state = "stopped"  # (another process may take memory meanwhile: NVML now)
    h.samples.append({"t": 2, "used": 3 * GiB, "total": 32 * GiB})
    assert h.plan_device() == ((28 * GiB, 31.9 * GiB), "nvml")


def test_device_free_now_counts_other_programs():
    h = hub()
    assert h.device_free_now() is None  # (no NVML)

    class Nvml:
        @staticmethod
        def sample():
            return {"used": 6 * GiB, "total": 32 * GiB}

    h.nvml, h.context_bytes = Nvml, 1 * GiB
    assert h.device_free_now() == 25 * GiB


def planner_or_skip():
    lc = settings()
    if not pathlib.Path(os.environ.get("QJET_LIB", "/build/engine/libq27.so")).exists():
        pytest.skip("no libq27.so")
    if lc.weights_choices()["gdnfp4"] is not None:
        pytest.skip("the gdnfp4 weights are not downloaded")
    return lc


def test_plans_match_the_engine():
    lc = planner_or_skip()
    os.environ.setdefault("MAX_TOKENS_FIT", "1")
    os.environ.setdefault("STATE_HOST_CACHE", "4")
    out = lc.plans(lc.settings, DEVICE)
    p = out["plan"]
    # The serve default's startup log on this device: kv pool 9461 pages (605504 tokens), device 28.377 GiB
    # (28.378 until the own GEMMs replaced CUTLASS and its 7.8 MiB workspace, then 28.370 until the penalty
    # counts of the 8 sequences, 7.6 MiB). With the DSpine draft (the default since; window 2048): 601856 tokens,
    # 28.3924 GiB (its codebook is in host memory, its sender table of the draft vocabulary, 256 MB, on the device);
    # 28.3985 since the per-lane verify rows of batched steps (P3-38, 5.6 MiB of step buffers; the pool is the same).
    assert (p["max_tokens"], p["kv_tokens"], p["fits"]) == (262144, 601856, True)
    assert abs(p["device"] / GiB - 28.3985) < 0.001 and abs(p["budget"] / GiB - 28.68) < 0.01
    kv = {v["value"]: v["plan"] for v in out["variants"]["kv_dtype"]}
    assert kv["nvfp4"] == p and kv["fp8"]["kv_tokens"] < kv["fp8k_nvfp4v"]["kv_tokens"] < kv["nvfp4"]["kv_tokens"]
    small = {v["value"]: v["plan"] for v in out["variants"]["vram_budget_gib"]}[20.0]
    assert small["max_tokens"] < 262144 and small["max_tokens"] % 1024 == 0 and small["fits"]
    seqs = [v["plan"]["kv_tokens"] for v in out["variants"]["max_seqs"]]
    assert seqs == sorted(seqs, reverse=True)  # (each sequence's buffers take some of the pool)


def test_plan_errors():
    lc = planner_or_skip()
    p = lc.plan_many([dict(DEFAULTS, vram_budget_gib=4.0)], DEVICE)[0]
    assert "error" in p and "VRAM budget" in p["error"]


def test_tokenizer_fingerprint(tmp_path):
    # The ids decide: a tokenizer.json rewritten by another transformers (merges as strings, another pre-tokenizer
    # pattern, decoder flags; Huihui's abliterated checkpoint) is the same tokenizer, and so is one with another chat
    # template (unsloth's: prompts are then rendered with it); another vocabulary is not.
    from tokenizer import fingerprint

    def write(name, merges, pattern, vocab=None, template="{{ eos_token }}"):
        d = tmp_path / name
        d.mkdir()
        tok = {"model": {"type": "BPE", "vocab": vocab or {"a": 0, "b": 1, "ab": 2}, "merges": merges},
               "added_tokens": [{"id": 3, "content": "<|im_start|>", "special": True}],
               "pre_tokenizer": {"type": "Split", "pattern": {"Regex": pattern}}, "decoder": {"type": "ByteLevel"}}
        (d / "tokenizer.json").write_text(json.dumps(tok))
        (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": template, "eos_token": "<|im_end|>"}))
        return d

    base = fingerprint(write("base", [["a", "b"]], r"\p{L}\p{M}+"))
    assert fingerprint(write("rewritten", ["a b"], r"\p{L}+")) == base
    assert fingerprint(write("template", [["a", "b"]], r"\p{L}\p{M}+", template="{{ bos_token }}")) == base
    assert fingerprint(write("other", [["a", "b"]], r"\p{L}\p{M}+", {"a": 0, "b": 1, "ab": 5})) != base


def test_too_little_free_vram_lowers_the_pool_and_an_asked_budget():
    lc = planner_or_skip()
    full = lc.plan_many([dict(DEFAULTS)], DEVICE)[0]
    busy, asked = lc.plan_many([dict(DEFAULTS), dict(DEFAULTS, vram_budget_gib=30.0)], (int(25 * GiB), DEVICE[1]))
    assert busy["kv_tokens"] < full["kv_tokens"] and busy["fits"]
    assert asked["budget"] == busy["budget"] == launch.auto_budget(int(25 * GiB), DEVICE[1])  # (not 30 GiB)
    assert asked["device"] <= launch.auto_budget(int(25 * GiB), DEVICE[1])


def test_every_shortage_is_named_as_such():
    # (worker.run tells these from a crash by this text: no retries with ENGINE_IDLE_UNLOAD_S)
    lc = planner_or_skip()
    for free in (21, 20, 19, 18, 5):
        plan = lc.plan_many([dict(DEFAULTS)], (int(free * GiB), DEVICE[1]))[0]
        assert "not enough VRAM" in plan.get("error", "") or plan["fits"], (free, plan)


def test_min_kv_tokens_refuses(monkeypatch):
    lc = planner_or_skip()
    tokens = lc.plan_many([dict(DEFAULTS)], DEVICE)[0]["kv_tokens"]
    monkeypatch.setenv("MIN_KV_TOKENS", str(tokens))
    lc = planner_or_skip()
    assert lc.plan_many([dict(DEFAULTS)], DEVICE)[0]["kv_tokens"] == tokens
    plan = lc.plan_many([dict(DEFAULTS)], (int(25 * GiB), DEVICE[1]))[0]
    assert "not enough VRAM" in plan["error"] and "MIN_KV_TOKENS" in plan["error"]


def test_tokenizer_template_of_other_weights():
    # The server's tokenizer with the chat template of the weights the engine runs (Server.use_template_of).
    from tokenizer import Tokenizer

    try:
        own, other = launch.model_dir("gdnfp4"), launch.model_dir("unsloth/Qwen3.8-27B-NVFP4")
    except (FileNotFoundError, KeyError, ValueError) as e:
        pytest.skip(str(e))
    msgs = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}]
    mixed, theirs = Tokenizer(own, template=other), Tokenizer(other)
    assert mixed.path == own and mixed.template_path == other
    assert mixed.render(msgs) == theirs.render(msgs)  # (unsloth's template merges the system messages)
    with pytest.raises(Exception, match="System message must be at the beginning"):
        Tokenizer(own).render(msgs)
    assert mixed.encode("na\u0308ive text") == Tokenizer(own).encode("na\u0308ive text")  # (a combining mark)


def test_default_spec_falls_back_to_a_downloaded_dflash2(monkeypatch):
    # A checkout updated from before DSpine became the default has DFlash2 alone: the server still starts.
    have = set()
    monkeypatch.setattr(launch, "downloaded", lambda pin: pin in have)
    monkeypatch.delenv("SPEC", raising=False)
    assert launch.default_spec() == "dspine"  # (nothing downloaded: the error names DSpine)
    have.add(launch.DFLASH2)
    assert launch.default_spec() == "dflash2"
    have.add(launch.DSPINE)
    assert launch.default_spec() == "dspine"
    monkeypatch.setenv("SPEC", "")  # (compose.yaml passes an empty SPEC when unset)
    assert launch.default_spec() == "dspine"
    have.discard(launch.DSPINE)
    monkeypatch.setenv("SPEC", "dspine")  # (asked for: no fallback)
    assert launch.default_spec() == "dspine"
    assert launch.env_settings()["spec"] == "dspine"


def test_image_tokens_default(monkeypatch, tmp_path):
    """IMAGE_TOKENS unset or empty: 16,384, or what two prefill chunks and the largest image at each end take; set,
    it stays. (VIDEO_MAX_TOKENS no longer counts: a video's pairs go through the table a chunk at a time.)"""
    env = {}
    monkeypatch.setattr(os, "environ", env)  # (set_engine_env also sets the engine's defaults)
    for extra, want in (({}, "16384"), ({"VIDEO_MAX_TOKENS": "131072", "IMAGE_TOKENS": ""}, "16384"),
                        ({"IMAGE_TOKENS": "20000"}, "20000"), ({"IMAGE_MAX_PIXELS": "16777216"}, str(4096 + 32768)),
                        ({"PREFILL_CHUNK": "8192"}, str(16384 + 8192)), ({"IMAGE_MAX_PIXELS": "x"}, "16384")):
        env.clear()
        env.update(extra)
        launch.set_engine_env(tmp_path)
        assert env["IMAGE_TOKENS"] == want, extra
    for bad in ("0", "-1", "1e5", "x"):
        env["VIDEO_MAX_FRAMES"] = bad
        with pytest.raises(ValueError):
            launch.set_engine_env(tmp_path)

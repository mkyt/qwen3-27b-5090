"""Start settings of the engine (the stats page, POST /admin/engine): the weights, KV cache type, speculative
decoding, vision tower, number of sequences, context limit and VRAM budget an engine process starts with, and what
each setting leaves for the context before the engine starts.

The plans come from the engine's own memory planner (q27lib.Engine.plan: the pools of the engine's constructor for a
device with the given free memory, without CUDA; a plan takes 10 to 80 ms), in a helper process: it sets the
environment the engine reads (VISION, MAX_SEQS, VRAM_BUDGET_GIB, ...) for each plan, which the server's own process
must not change while it starts engines (a spawned engine copies it).
"""

import json
import multiprocessing as mp
import os
import threading

from qwen27b.paths import (DFLASH2, DRAFTS, DSPINE, WEIGHT_VARIANTS, TARGET, downloaded_repos, engine_target, gguf_path, gguf_problem,
                           model_type, qwen4_spec_drafts, snapshot, unreadable_repos)
from tokenizer import fingerprint

CHOICES = {"kv_dtype": ("nvfp4", "fp8k_nvfp4v", "fp8", "bf16"), "spec": ("dspine", "dflash2", "none"), "vision": ("host", "fp8", "bf16", "off"),
           "act_a4x2": ("off", "decode", "all")}
# Q27_ACT_A4X2, the quality mode (two-term NVFP4 activations): off = one term (the default, fastest), decode = in the
# decode / verify GEMMs only (prefill unchanged), all = every NVFP4 GEMM (prefill about -40%). The engine takes these
# names, or 0 / 2 / 1.
MAX_SEQS = 8                # (the engine's lanes of a batched step)
MAX_CONTEXT = 262144        # max_position_embeddings of the checkpoint
QWEN4_MAX_CONTEXT = 1048576  # Qwen4-35B-A3B's native context (past the VRAM with QWEN4_KV_RAM_GIB)
MIN_BUDGET_GIB = 4.0
# The values the page shows a plan for, besides the current one.
VARIANTS = {"max_seqs": tuple(range(1, MAX_SEQS + 1)), "max_tokens": (32768, 65536, 131072, 196608, 262144),
            "vram_budget_gib": (None, 20.0, 22.0, 24.0, 26.0, 28.0)}  # (gdnfp4 needs about 19 GiB without a KV pool)
LM_HEAD_ENV = os.environ.get("Q27_LM_HEAD_CKPT", "")  # (engine_target("quasar") sets it in this process)
GGUF_ENV = os.environ.get("Q27_GGUF", "")  # (set by hand: the text model from a GGUF, the rest from WEIGHTS)
GiB = 1 << 30
# Engine settings whose library default (q27lib.Engine, for the tests and scripts) is not the server's, set when
# unset: the server starts the same with or without compose.yaml, which lists them too (tests/test_parsing.py).
# MAX_TOKENS is an upper bound the engine lowers to what the VRAM budget fits (e.g. with MAX_SEQS=8); the prefix
# cache keeps 4 GiB of pinned state checkpoints. Qwen4-35B-A3B keeps its indexer's keys as FP8 (raw) / BF16
# (pooled): its quality gate as with FP32 keys (KL 0.053 / 0.034 against 0.053 / 0.033), 27% less KV per token.
ENGINE_ENV_DEFAULTS = {"MAX_TOKENS_FIT": "1", "STATE_HOST_CACHE": "4", "QWEN4_IDX_DTYPE": "fp8"}
# The settings files' keys of the start settings (config.py; the stats page keeps changes in the profile).
CONFIG_KEYS = {"weights": "model.weights", "kv_dtype": "engine.kv_dtype", "spec": "model.spec", "vision": "model.vision",
               "max_seqs": "engine.max_seqs", "max_tokens": "engine.max_tokens", "vram_budget_gib": "engine.vram_budget_gib",
               "act_a4x2": "engine.act_a4x2"}
# The variables the settings start from (server.py).
ENV_NAMES = {"weights": "WEIGHTS", "kv_dtype": "KV_DTYPE", "spec": "SPEC", "vision": "VISION", "max_seqs": "MAX_SEQS",
             "max_tokens": "MAX_TOKENS", "vram_budget_gib": "VRAM_BUDGET_GIB", "act_a4x2": "Q27_ACT_A4X2"}


IMAGE_TOKENS = 16384  # (the engine's image table without IMAGE_TOKENS, unless the images need more: set_engine_env)


def image_rows(env):
    """Rows of the image table a request needs at the least: the images near one prefill call, which runs under two
    prefill chunks, the largest image (or pair of video frames: 768 tokens) at each end of it (worker.py mm_ready)."""
    def num(k, default):
        v = env.get(k) or ""
        return int(v) if v.isdigit() and int(v) > 0 else default

    largest = max(num("IMAGE_MAX_PIXELS", 4194304) // 1024, 768)  # (1,024 pixels per token)
    return 2 * num("PREFILL_CHUNK", 2048) + 2 * largest


def set_engine_env(root):
    """The environment an engine of the server starts with, besides the settings (`root`: the checkout or package).
    IMAGE_TOKENS unset or empty: 16,384, or more when the prefill chunk and IMAGE_MAX_PIXELS need it (image_rows; a
    request may hold any number of images and videos: the table holds those near one prefill call). Raises
    ValueError for a VIDEO_MAX_TOKENS / VIDEO_MAX_FRAMES that is not a positive integer. Returns the variables it
    set (a profile switch unsets them before it sets them again for the new settings)."""
    added = [k for k in ENGINE_ENV_DEFAULTS if k not in os.environ]
    for k, v in ENGINE_ENV_DEFAULTS.items():
        os.environ.setdefault(k, v)
    for k in ("VIDEO_MAX_TOKENS", "VIDEO_MAX_FRAMES"):
        if (v := os.environ.get(k)) and not (v.isdigit() and int(v) > 0):
            raise ValueError(f"{k} must be a positive integer, got {v!r}")
    if not os.environ.get("IMAGE_TOKENS"):
        os.environ["IMAGE_TOKENS"] = str(max(IMAGE_TOKENS, image_rows(os.environ)))
        added.append("IMAGE_TOKENS")
    vocab = root / "bench/draft-vocab/vocab-128k.txt"
    if "Q27_DRAFT_VOCAB" not in os.environ and vocab.exists():
        os.environ["Q27_DRAFT_VOCAB"] = str(vocab)
        added.append("Q27_DRAFT_VOCAB")
    return added


def downloaded(pin):
    try:
        return (snapshot(*pin) / "config.json").is_file()
    except FileNotFoundError:
        return False


def default_spec():
    """SPEC, else dspine; dflash2 when only DFlash2 is downloaded (a checkout updated from before DSpine became the
    default, whose weights folder has DFlash2 alone: the server still starts, and logs how to get DSpine)."""
    spec = os.environ.get("SPEC")
    if spec:
        return spec
    return "dflash2" if not downloaded(DSPINE) and downloaded(DFLASH2) else "dspine"


def is_qwen4(weights):
    """Whether weights name a Qwen4-35B-A3B GGUF (libqwen4); False when they are not downloaded."""
    try:
        return model_type(weights) == "qwen4_moe"
    except (FileNotFoundError, ValueError):
        return False


def default_max_seqs(weights):
    """MAX_SEQS when unset: 8, Qwen4-35B-A3B 4 (each request beyond the first has a parking area of about 87 MiB
    taken from the KV)."""
    return 4 if is_qwen4(weights) else 8


def default_kv_dtype(weights):
    """KV_DTYPE when unset: nvfp4, Qwen4-35B-A3B fp8 (its quality gate: FP8 KV about f16's KL against llama.cpp,
    NVFP4 +35%)."""
    return "fp8" if is_qwen4(weights) else "nvfp4"


def env_settings():
    """The start settings from the variables, by default the server's. Qwen4-35B-A3B's spec is on (its default
    drafter, DFlash 2: QWEN4_SPEC) or none."""
    env = os.environ.get
    budget = env("VRAM_BUDGET_GIB")
    return {"weights": env("WEIGHTS", "gdnfp4"), "kv_dtype": env("KV_DTYPE") or default_kv_dtype(env("WEIGHTS", "gdnfp4")),
            "spec": os.environ.get("SPEC") or ("dflash2" if is_qwen4(env("WEIGHTS", "gdnfp4")) else default_spec()),
            "vision": env("VISION") or "host",
            "max_seqs": max(1, min(int(env("MAX_SEQS") or default_max_seqs(env("WEIGHTS", "gdnfp4"))), MAX_SEQS)),
            "max_tokens": int(env("MAX_TOKENS", MAX_CONTEXT)), "vram_budget_gib": float(budget) if budget else None,
            "act_a4x2": act_a4x2_setting(env("Q27_ACT_A4X2"))}


def act_a4x2_setting(value):
    """The act_a4x2 setting of a Q27_ACT_A4X2 value as the engine reads it (empty / 0 off, 2 decode, other numbers
    all, or the setting's name); ValueError for anything else."""
    v = (value or "").strip()
    if not v:
        return "off"
    if v in CHOICES["act_a4x2"]:
        return v
    try:
        n = int(v)
    except ValueError:
        raise ValueError(f"Q27_ACT_A4X2 must be empty, 0, 1 or 2, got {value!r}") from None
    return "off" if n == 0 else "decode" if n == 2 else "all"


def margin_gib():
    return float(os.environ.get("WDDM_MARGIN_GIB", 0.6))


def auto_budget(free, total):
    """The engine's budget without VRAM_BUDGET_GIB (memory.cc budget_for), in bytes."""
    used = (total - free) / GiB
    return int(max(0.0, min(free / GiB - margin_gib(), 30.3 - used)) * GiB)


def model_dir(weights):
    """The model directory of a weight variant (or a directory; the one made from a GGUF's header for a GGUF);
    FileNotFoundError when it is not downloaded."""
    path = engine_target(weights)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{weights}: no config.json in {path}")
    return path


def template_of(weights):
    """Where the chat template of weights comes from: the GGUF file of a GGUF (its tokenizer.chat_template), else the
    model directory."""
    return gguf_path(weights) or model_dir(weights)


def gguf_check(weights):
    """None, or why the server cannot run the GGUF that weights name (not the model, block types the engine does not
    run, another vocabulary, Qwen4-35B-A3B without its n-gram table); None for weights that are not a GGUF."""
    gg = gguf_path(weights)
    return gguf_problem(gg) if gg else None


class Launch:
    """The settings the next engine start uses (changed with a start, restart or save from the admin API; they last
    until the server restarts, which starts from the variables again) and their plans."""

    KEYS = ("weights", "kv_dtype", "spec", "vision", "max_seqs", "max_tokens", "vram_budget_gib", "act_a4x2")

    def __init__(self, base, settings, tokenizer=None):
        self.base = base            # the rest of the engine's configuration (prefill chunk, scheduling, ...)
        self.tokenizer = tokenizer  # fingerprint() of the server's tokenizer: weights with another one are refused
        # (weights of another model are refused: the server's prompts; weights not downloaded yet count as Qwen3.8-27B's)
        self.model = "qwen4_moe" if is_qwen4(settings["weights"]) else "qwen3_5"
        self.lock = threading.Lock()
        self.plans_cache = {}
        self.planner = None
        self.extra_weights = () if settings["weights"] in WEIGHT_VARIANTS else (settings["weights"],)
        self.settings = self.at_start = self.validate(settings, check_budget=False)

    # ------------------------------------------------------------ settings

    def weights_list(self):
        """The weight variants, the server's own weights, and the checkpoints of the model downloaded from other repositories
        (paths.downloaded_repos: "org/name" or "org/name@commit")."""
        listed = WEIGHT_VARIANTS + self.extra_weights
        return listed + tuple(w for w in downloaded_repos() if w not in listed)

    def weights_choices(self):
        """{weights: None if they can be loaded, else why not}."""
        out = {}
        for w in self.weights_list():
            try:
                path = model_dir(w)
                out[w] = gguf_check(w)
                if out[w]:
                    continue
                if ("qwen4_moe" if is_qwen4(w) else "qwen3_5") != self.model:
                    out[w] = f"{w}: another model than the profile's (choose a profile of that model)"
                    continue
                if self.tokenizer and fingerprint(path) != self.tokenizer:
                    out[w] = f"{w}: another tokenizer (vocabulary) than the profile's (choose a profile with these weights)"
            except (FileNotFoundError, KeyError, ValueError) as e:
                out[w] = str(e)
        return out

    def env_changes(self):
        """{variable: value} that would start the server with the settings changed since it started ("": automatic)."""
        return {ENV_NAMES[k]: "" if self.settings[k] is None else str(self.settings[k])
                for k in self.KEYS if self.settings[k] != self.at_start[k]}

    def validate(self, changes, base=None, device=None, check_budget=True):
        """The settings with `changes` applied; ValueError names a bad one."""
        s = dict(base or getattr(self, "settings", {}), **changes)
        s.setdefault("act_a4x2", "off")  # (settings from before the quality mode was one)
        unknown = set(changes) - set(self.KEYS)
        if unknown:
            raise ValueError(f"unknown setting {sorted(unknown)[0]!r} (settings: {', '.join(self.KEYS)})")
        if s["weights"] not in self.weights_list():
            raise ValueError(f"weights: one of {', '.join(self.weights_list())}")
        if self.tokenizer and s["weights"] != getattr(self, "settings", s)["weights"]:
            why = self.weights_choices()[s["weights"]]
            if why and ("tokenizer" in why or "another model" in why):
                raise ValueError(f"weights: {why}")
        for k, values in CHOICES.items():
            if s[k] not in values:
                raise ValueError(f"{k}: one of {', '.join(values)}")
        top = QWEN4_MAX_CONTEXT if getattr(self, "model", None) == "qwen4_moe" else MAX_CONTEXT
        for k, lo, hi in (("max_seqs", 1, MAX_SEQS), ("max_tokens", 2048, top)):
            v = s[k]
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                raise ValueError(f"{k}: an integer from {lo} to {hi}")
        b = s["vram_budget_gib"]
        if b is not None:
            if isinstance(b, bool) or not isinstance(b, (int, float)) or b < MIN_BUDGET_GIB:
                raise ValueError(f"vram_budget_gib: null (automatic) or at least {MIN_BUDGET_GIB:g} GiB")
            s["vram_budget_gib"] = round(float(b), 2)
            if check_budget and device is not None and s["vram_budget_gib"] * GiB > auto_budget(*device) + GiB // 100:
                raise ValueError(f"vram_budget_gib: at most the automatic budget, {auto_budget(*device) / GiB:.2f} GiB "
                                 f"(free memory minus {margin_gib():g} GiB, at most 30.3 GiB for the process)")
        return s

    def config(self, s):
        """The engine's configuration (worker.run) for settings s; FileNotFoundError when weights are missing."""
        path = model_dir(s["weights"])
        qwen4 = model_type(s["weights"]) == "qwen4_moe"
        draft = snapshot(*DRAFTS[s["spec"]]) if s["spec"] in DRAFTS and not qwen4 else None
        eos = json.loads((path / "generation_config.json").read_text(encoding="utf-8"))["eos_token_id"]
        eos = eos if isinstance(eos, list) else [eos]
        gg = gguf_path(s["weights"])
        if gg:  # (the GGUF's end of turn too, e.g. a fine-tune's)
            from qwen27b import ggufmeta

            e = ggufmeta.header(gg)[0].get("tokenizer.ggml.eos_token_id")
            eos += [e] if isinstance(e, int) and e not in eos else []
        env = {"VISION": s["vision"], "MAX_SEQS": str(s["max_seqs"]),
               "VRAM_BUDGET_GIB": None if s["vram_budget_gib"] is None else f"{s['vram_budget_gib']:g}",
               "Q27_LM_HEAD_CKPT": str(snapshot(*TARGET)) if s["weights"] == "quasar" else LM_HEAD_ENV,
               "Q27_GGUF": None if gg else GGUF_ENV or None,  # (a GGUF: the engine opens it from model_dir)
               "Q27_ACT_A4X2": s["act_a4x2"]}
        model, kv_dtype = str(path), s["kv_dtype"]
        if qwen4:
            # Qwen4-35B-A3B (libqwen4): the GGUF, the KV as KV_DTYPE (bf16: f16), MAX_SEQS - 1 parking areas, the
            # vision tower of the mmproj GGUF next to it (VISION as Qwen3.8-27B's); the drafter QWEN4_SPEC names
            # (DFlash 2 by default) when spec is not none, only that one (the other's VRAM goes to the KV).
            model = str(gg)
            draft = qwen4_spec_drafts(gg) if s["spec"] != "none" else None
        return dict(self.base, model=model, model_dir=str(path), model_type="qwen4_moe" if qwen4 else "qwen3_5",
                    weights=s["weights"], draft=str(draft) if draft else None,
                    max_tokens=s["max_tokens"], kv_dtype=kv_dtype,
                    max_seqs=s["max_seqs"],
                    eos=eos, env=env, settings=dict(s))

    # ------------------------------------------------------------ plans

    def plan_many(self, settings_list, device):
        """The plans of several settings on a device with (free after the CUDA context, total) bytes: dicts of
        max_tokens (context per request), kv_tokens (the KV pool, shared by the requests), budget, device (bytes of
        the device pools), fits and pools, or {"error"}."""
        free, total = device
        out, jobs = [None] * len(settings_list), {}
        with self.lock:
            for i, s in enumerate(settings_list):
                if is_qwen4(s["weights"]):  # (libqwen4 has no memory planner; the planner process keeps libq27)
                    out[i] = {"error": "Qwen4-35B-A3B is sized when the engine loads (no planner)", "unplanned": True}
                    continue
                try:
                    cfg = self.config(s)
                except FileNotFoundError as e:
                    out[i] = {"error": str(e)}
                    continue
                job = {"model": cfg["model"], "draft": cfg["draft"], "max_tokens": s["max_tokens"],
                       "prefill_chunk": cfg["prefill_chunk"], "kv_dtype": s["kv_dtype"], "env": cfg["env"],
                       "free": free, "total": total}
                key = json.dumps(job, sort_keys=True)
                if key in self.plans_cache:
                    out[i] = self.plans_cache[key]
                else:
                    jobs.setdefault(key, (job, []))[1].append(i)
            if jobs:
                results = self._run([job for job, _ in jobs.values()])
                if len(self.plans_cache) > 4096:
                    self.plans_cache.clear()
                for (key, (_, idx)), r in zip(jobs.items(), results):
                    self.plans_cache[key] = r
                    for i in idx:
                        out[i] = r
        return out

    def plans(self, s, device):
        """The plan of settings s and, for each setting, the plans with one value changed (the page's choices)."""
        variants = {"weights": self.weights_list(), **CHOICES, **VARIANTS}
        if self.model == "qwen4_moe":
            variants["max_tokens"] = VARIANTS["max_tokens"] + (524288, QWEN4_MAX_CONTEXT)
        listed = [s]
        for k, values in variants.items():
            listed += [dict(s, **{k: v}) for v in values]
        res = self.plan_many(listed, device)
        out, i = {"settings": s, "plan": res[0], "variants": {}}, 1
        for k, values in variants.items():
            out["variants"][k] = [{"value": v, "plan": r} for v, r in zip(values, res[i:i + len(values)])]
            i += len(values)
        return out

    def plan_answer(self, changes, device, source):
        """What a page or the tray app shows for changes to the next start's settings on this device: POST
        /admin/engine/plan, and frontend/plan.py without a server."""
        s = self.validate(changes, device=device, check_budget=False)
        return dict(self.plans(s, device), device={"free": device[0], "total": device[1], "source": source},
                    weights=self.weights_choices(), at_start=self.at_start)

    def close(self):
        """Stops the planner process (a profile switch makes a new Launch: the planner copied the old environment)."""
        if self.planner is not None:
            proc, conn = self.planner
            self.planner = None
            conn.close()
            proc.terminate()
            proc.join(timeout=5)

    def _run(self, jobs):
        if self.planner is None or not self.planner[0].is_alive():
            ctx = mp.get_context("spawn")
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=planner, args=(child, self.base["engine_python"]), daemon=True, name="q27-planner")
            proc.start()
            child.close()
            self.planner = (proc, parent)
        try:
            self.planner[1].send(jobs)
            return self.planner[1].recv()
        except (EOFError, OSError) as e:
            self.planner = None
            return [{"error": f"the planner process failed: {e}"}] * len(jobs)


def planner(conn, engine_python):
    """Process entry point (multiprocessing, spawn): answers lists of plan jobs with lists of plans."""
    import sys

    sys.path.insert(0, engine_python)
    from q27lib import Engine

    devnull = os.open(os.devnull, os.O_WRONLY)  # (the engine logs every plan; errors come back in the answers)
    os.dup2(devnull, 2)

    base = dict(os.environ)
    while True:
        try:
            jobs = conn.recv()
        except EOFError:
            return
        out = []
        for job in jobs:
            os.environ.clear()
            os.environ.update(base)
            for k, v in job["env"].items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            try:
                e = Engine.plan(job["model"], job["free"], job["total"], max_tokens=job["max_tokens"],
                                prefill_chunk=job["prefill_chunk"], kv_dtype=job["kv_dtype"], draft=job["draft"])
            except RuntimeError as err:
                out.append({"error": str(err).removeprefix("q27_plan: ")})
                continue
            try:
                pools = e.memory_report()["pools"]
                c, d = e.cache_stats(), e.device_memory()
                dev = {p["name"]: p["bytes"] for p in pools if not p["host"]}
                out.append({"max_tokens": e.max_tokens, "kv_tokens": c["pool_pages"] * 64, "budget": d["budget"],
                            "device": sum(dev.values()), "fits": sum(dev.values()) <= d["budget"], "pools": dev,
                            "host": sum(p["bytes"] for p in pools if p["host"])})
            finally:
                e.close()
        conn.send(out)

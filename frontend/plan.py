"""What POST /admin/engine/plan answers, without a server: for a Hugging Face cache the running server does not use, or
with no server running (the tray app's settings window). HF_HOME says the cache, and the variables the settings as the
server would start with them. QJET_PLAN_REQUEST has the same JSON as the POST ({"settings": {...}}), and optionally
"device": [free, total] bytes (default: NVML, as the server with no engine). Prints the answer, with "draft" (whether the
draft of the requested spec, else SPEC (DSpine by default), is in the cache; for Qwen4-35B-A3B, a drafter of its own),
"drafts" (the same for each draft: dspine, dflash2) and "links" (paths.unreadable_repos), or {"error": ...}. Needs no GPU and allocates nothing.
"""

import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "engine/python"), str(ROOT / "frontend")]

import config  # noqa: E402

if __name__ == "__main__":  # (the chosen profile's settings under the window's: HF_HOME and the variables win)
    try:
        config.apply_environ()
    except config.ConfigError as e:
        print(json.dumps({"error": f"settings: {e}"}))
        sys.exit(0)

from launch import Launch, env_settings, is_qwen4, set_engine_env  # noqa: E402
from q27lib import env  # noqa: E402
from qwen27b import paths  # noqa: E402
from stats import HUB, Nvml  # noqa: E402


def has_draft(spec, weights=None):
    """Whether the draft of spec is downloaded (for Qwen4-35B-A3B weights: a drafter of theirs, any spec)."""
    if weights and is_qwen4(weights):
        return paths.qwen4_drafts(paths.gguf_path(weights)) is not None
    try:
        return (paths.snapshot(*paths.DRAFTS.get(spec, paths.DSPINE)) / "config.json").is_file()
    except FileNotFoundError:
        return False


def main():
    request = json.loads(env("QJET_PLAN_REQUEST") or "{}")
    set_engine_env(ROOT)
    if not request.get("device"):
        try:
            HUB.nvml = Nvml()
        except OSError:
            pass
    spec = (request.get("settings") or {}).get("spec") or os.environ.get("SPEC") or "dspine"
    weights = (request.get("settings") or {}).get("weights") or os.environ.get("WEIGHTS") or "gdnfp4"
    state = {"draft": spec == "none" or has_draft(spec, weights), "drafts": {s: has_draft(s, weights) for s in paths.DRAFTS},
             "links": paths.unreadable_repos()}
    device, source = (tuple(request["device"]), "server") if request.get("device") else HUB.plan_device()
    if device is None:
        return {**state, "error": "the device's memory is unknown (no NVML)"}
    launch = Launch({"prefill_chunk": int(os.environ.get("PREFILL_CHUNK", 2048)), "engine_python": str(ROOT / "engine/python")},
                    env_settings())
    changes = dict(request.get("settings") or {})
    missing = changes.pop("weights") if changes.get("weights") not in (None, *launch.weights_list()) else None
    try:
        answer = {**state, **launch.plan_answer(changes, device, source)}
        if missing:  # (the other choices still have their estimates)
            answer["plan"] = {"error": f"{missing} is not in this folder"}
        return answer
    except ValueError as e:
        return {**state, "weights": launch.weights_choices(), "error": str(e)}


if __name__ == "__main__":
    print(json.dumps(main()))

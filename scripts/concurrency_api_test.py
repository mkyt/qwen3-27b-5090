"""Several requests against the running server (MAX_SEQS > 1), greedy with thinking off:

1. turns: two conversations each get a first turn, an unrelated short request runs (a chat client's title request),
   then each conversation's second turn reuses its first turn (cached_tokens covers the prompt but its new tail),
   from the parking areas or their checkpoints;
2. images with text at once: two image requests and two text requests sent together give the text each gives alone
   (each alone twice first, so that all of them resume from the same prefix-cache checkpoints).
   (Skipped with --no-images, e.g. a server started with VISION=off.)

    python3 scripts/concurrency_api_test.py [--base-url http://127.0.0.1:8000]   # (standard library only)
"""

import argparse
import base64
import json
import pathlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
ok = True


def check(cond, what):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", what, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--no-images", action="store_true", help="skip the image part (a server without the vision tower)")
    args = ap.parse_args()

    def chat(messages, n=64):
        body = json.dumps({"model": "x", "messages": messages, "temperature": 0, "max_tokens": n,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(args.base_url + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.loads(r.read())
        u = j["usage"]
        return (j["choices"][0]["message"]["content"], u["prompt_tokens"],
                (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))

    # 1. turns
    system = {"role": "system", "content": "You are a helpful assistant. " + "Answer carefully and in detail. " * 60}
    conv = {k: [system, {"role": "user", "content": q}] for k, q in
            (("a", "Explain how a refrigerator works."), ("b", "Write a haiku about autumn, then explain it."))}
    for k in conv:
        a, p, c = chat(conv[k])
        conv[k].append({"role": "assistant", "content": a})
    chat([{"role": "user", "content": "Give a 3-word title for: refrigerators"}], 16)
    for k in conv:
        conv[k].append({"role": "user", "content": "Summarize that in one sentence."})
        a, p, c = chat(conv[k])
        check(c >= p - 40, f"turn 2 of conversation {k} reuses turn 1 after other requests ({c} of {p} cached)")

    # 2. images and text at once
    if not args.no_images:
        def img(name):
            raw = (ROOT / "bench/vision" / name).read_bytes()
            mime = "image/png" if name.endswith(".png") else "image/jpeg"
            return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(raw).decode()}"}}

        reqs = [[img("chart.png"), {"type": "text", "text": "Describe this chart in detail."}],
                [{"type": "text", "text": "Write a short poem about the sea."}],
                [img("astronaut.jpg"), {"type": "text", "text": "Describe this picture in detail."}],
                [{"type": "text", "text": "List ten prime numbers and explain why each is prime."}]]
        ask = lambda content: chat([{"role": "user", "content": content}], 96)[0]
        # Each request alone twice: the first run leaves prefix-cache checkpoints, so the second and the run together
        # resume from the same ones. (A run that resumes cuts its prefill differently from a cold one; a chunk of 64
        # rows or fewer takes the decode GEMMs, which round differently, and can change a greedy image description.)
        for c in reqs:
            ask(c)
        alone = [ask(c) for c in reqs]
        with ThreadPoolExecutor(len(reqs)) as ex:
            together = list(ex.map(ask, reqs))
        for i, (a, b) in enumerate(zip(alone, together)):
            check(a == b, f"request {i} ({'image' if 'image_url' in str(reqs[i]) else 'text'}) together == alone"
                  + ("" if a == b else f"\n   alone:    {a[:200]!r}\n   together: {b[:200]!r}"))
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

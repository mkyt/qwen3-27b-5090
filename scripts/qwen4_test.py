"""Engine tests of Qwen4-35B-A3B (libqwen4) that need the weights: the speculative steps against plain decoding, the
request features, grammar masks, parked sequences, checkpoints and batched steps. Every check compares the engine
with itself run another way (plain decode, one sequence alone) or with a host reference, so a pass means the paths
agree token for token (greedy) or logprob for logprob.

Suites (--suites, comma-separated; default all):
  features  spec_step with DFlash 2 / MTP / no drafter == plain decode (greedy), logprobs, penalties against a host
            reference, forward_sample, logit_bias, min_tokens, EOS / until stops, prefix continuation
  mask      grammar masks: all-open masks == unmasked, forced sequences, banned sets (all drafters agree),
            forward_sample masked, sampling with masks, spec_set_masked after an until stop
  park      three sequences interleaved by seq_park / seq_swap (one parked mid-prompt) == each alone; pages back
  ckpt      the prefix cache: a later turn resumes a finished sequence after other requests ran (also seq_suspend), a
            prompt resumes from a checkpoint inside an earlier prompt (prefix_begin's `at`), the output equals a run
            without checkpoints; checkpoints are evicted when needed and their pages come back
  lanes     batched steps (spec_step_lanes) over four sequences, in subsets and with swaps == each alone, logprobs too

    docker compose --profile dev run --rm dev python scripts/qwen4_test.py [--suites lanes,park] [--n 80] [--kv-dtype nvfp4]

The weights are the tested Qwen4-35B-A3B GGUF (--model another) and both drafters: QWEN4_SPEC=mtp:3
scripts/download_weights.py --weights unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c:UD-Q4_K_XL
also downloads the MTP GGUF. The tokenizer (for the EOS checks) is the one the server makes from the GGUF.
"""

import argparse
import ctypes
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine/python"))
sys.path.insert(0, str(ROOT / "reference"))

EOS = (248046, 248044)  # <|im_end|>, <|endoftext|>
MODES = [("dflash", 7), ("mtp", 2), ("none", 1)]
SUITES = ("features", "mask", "park", "ckpt", "lanes")

fails = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what, flush=True)
    if not cond:
        fails.append(what)


def prompts():
    p = {json.loads(line)["name"]: json.loads(line)["ids"] for line in open(ROOT / "bench/golden/prompts.jsonl")}
    # (a structured, a conversational and a prose-like prompt: the drafters accept differently on each)
    return p["code-cpp-512"], p["en-prose-512"], p["ja-prose-512"]


# ---------------------------------------------------------------------------------------------------------------
def suite_features(eng, n, tokenizer):
    def plain(ids, n, stop_eos=False):
        """Greedy plain decode with the top-20 logprobs of each output token's row."""
        eng.reset()
        r = eng.forward_last_topk(ids, 20)
        out, rows = [r[0][0]], [r]
        while len(out) < n and not (stop_eos and out[-1] in EOS):
            r = eng.forward_topk([out[-1]], 20)[0]
            out.append(r[0][0])
            rows.append(r)
        return out, rows

    def plain_pen(ids, n, presence, frequency):
        """Greedy with OpenAI penalties on each row's top-64 (as the engine), float32."""
        eng.reset()
        r = eng.forward_last_topk(ids, 64)
        counts, out = {}, []
        while True:
            v = np.array([x[1] for x in r], np.float32)
            t = [x[0] for x in r]
            c = np.array([counts.get(x, 0) for x in t], np.float32)
            v = v - (np.float32(presence) * (c > 0) + np.float32(frequency) * c).astype(np.float32)
            tok = t[int(np.argmax(v))]
            out.append(tok)
            counts[tok] = counts.get(tok, 0) + 1
            if len(out) >= n:
                return out
            r = eng.forward_topk([tok], 64)[0]

    def spec(ids, n, kind, D, **kw):
        eng.spec_set_drafter(kind, D)
        eng.reset()
        if kw.get("presence") or kw.get("frequency"):
            eng.penalty_init([])
        out = [eng.spec_begin(ids, max_new=n, **kw)]
        lps = eng.logprobs()
        while len(out) < n and not (out[-1] in EOS and not kw.get("ignore_eos")):
            t = eng.spec_step()
            out += t
            lps += eng.logprobs()
            if kw.get("until") is not None and t[-1] == kw["until"]:
                break
        return out, lps

    struct, _, prose = prompts()
    for name, ids in (("structured", struct), ("prose", prose)):
        print(f"== features: {name}", flush=True)
        ref, rows = plain(ids, n)
        for kind, D in MODES:
            out, _ = spec(ids, n, kind, D)
            check(out == ref, f"{kind}{D} greedy == plain")
            out, lps = spec(ids, n, kind, D, logprobs=5)
            same = out == ref
            check(same, f"{kind}{D} greedy + logprobs == plain")
            if same:
                err = max(abs(lp - dict(rows[j])[t]) for j, (t, (lp, top)) in enumerate(zip(out, lps)))
                terr = max(abs(x[1] - y[1]) for j, (lp, top) in enumerate(lps) for x, y in zip(top, rows[j][:5]))
                ids_ok = all([x[0] for x in top] == [x[0] for x in rows[j][:5]] for j, (lp, top) in enumerate(lps))
                check(len(lps) == n and err < 2e-3 and terr < 2e-3 and ids_ok and all(len(t) == 5 for _, t in lps),
                      f"{kind}{D} logprobs match plain (max err {err:.2e}, top {terr:.2e}, ids {ids_ok})")
        for pres, freq in ((0.0, 1.0), (1.5, 0.0)):
            refp = plain_pen(ids, n, pres, freq)
            for kind, D in MODES:
                out, _ = spec(ids, n, kind, D, presence=pres, frequency=freq)
                k = next((j for j, (x, y) in enumerate(zip(out, refp)) if x != y), None)
                check(k is None, f"{kind}{D} presence {pres} frequency {freq} == host reference"
                      + ("" if k is None else f" (differs at {k})"))
        eng.reset()
        out = [eng.forward_sample(ids, 0.0, logprobs=3)]
        lp1 = eng.logprobs()
        while len(out) < min(n, 64):
            out.append(eng.forward_sample([out[-1]], 0.0, logprobs=3))
            lp1 += eng.logprobs()
        check(out == ref[:len(out)] and len(lp1) == len(out), "forward_sample greedy + logprobs == plain")
        # sampled: the token at each position is drawn by (seed, position), so forward_sample and every drafter give
        # the same tokens with one seed (and another seed other tokens)
        for kw in (dict(temperature=0.8, top_k=20, top_p=0.95), dict(temperature=1.0, min_p=0.05, presence=0.5)):
            pen = {k: kw.pop(k) for k in ("presence",) if k in kw}
            eng.reset()
            eng.penalty_init([])
            ref_s = [eng.forward_sample(ids, seed=17, **kw, **pen)]
            while len(ref_s) < n:
                ref_s.append(eng.forward_sample([ref_s[-1]], seed=17, **kw, **pen))
            for kind, D in MODES:
                out, _ = spec(ids, n, kind, D, seed=17, ignore_eos=True, **kw, **pen)
                k = next((j for j, (x, y) in enumerate(zip(out, ref_s)) if x != y), None)
                check(k is None, f"{kind}{D} sampled {kw} {pen} == forward_sample with the seed"
                      + ("" if k is None else f" (differs at {k})"))
            other, _ = spec(ids, n, "none", 1, seed=18, ignore_eos=True, **kw, **pen)
            check(other != ref_s, "another seed: other tokens")
        first = ref[0]
        for kind, D in MODES[:2]:
            eng.bias_set({first: -100.0})
            out, _ = spec(ids, 32, kind, D, biased=True)
            check(first not in out, f"{kind}{D} logit_bias -100 bans token {first}")
            eng.bias_set({1234: 100.0})
            out, _ = spec(ids, 16, kind, D, biased=True)
            check(all(t == 1234 for t in out), f"{kind}{D} logit_bias +100 forces token 1234")
        eng.bias_set({})

    if tokenizer is None:
        print("== EOS / until / prefix continuation: skipped (no tokenizer)")
        return
    print("== features: EOS / until / prefix continuation", flush=True)

    def chat(text):
        s = (f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return tokenizer.encode(s, add_special_tokens=False).ids

    ids = chat("Say hello in one short sentence.")
    ref, _ = plain(ids, 200, stop_eos=True)
    check(ref[-1] in EOS, "plain ends at an end-of-sequence id")
    for kind, D in MODES:
        out, _ = spec(ids, 200, kind, D, logprobs=0)
        check(out == ref and eng.pos == len(ids) + len(out) - 1, f"{kind}{D} stops at EOS")
        try:
            eng.spec_step()
            check(False, f"{kind}{D} no step after EOS")
        except RuntimeError:
            check(True, f"{kind}{D} no step after EOS")
        out, _ = spec(ids, 40, kind, D, ignore_eos=True)
        check(len(out) == 40 and out[:len(ref)] == ref[:40], f"{kind}{D} ignore_eos runs past EOS")
        eng.bias_set({}, len(ids) + 30)
        out, _ = spec(ids, 60, kind, D, biased=True)
        k = next((j for j, t in enumerate(out) if t in EOS), None)
        check(k is None or k >= 30, f"{kind}{D} min_tokens 30 (first EOS at {k})")
        eng.bias_set({})
        u = ref[1]
        out, _ = spec(ids, 200, kind, D, until=u)
        check(out == ref[:ref.index(u) + 1], f"{kind}{D} until {u} ends the steps there")
    eng.spec_set_drafter("dflash", 7)
    eng.reset()
    c1 = eng.prefix_begin(ids)
    o1 = [eng.spec_begin(ids, max_new=200)]
    while o1[-1] not in EOS:
        o1 += eng.spec_step()
    tail = "\n<|im_start|>user\nAnd in French?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids2 = ids + o1 + tokenizer.encode(tail, add_special_tokens=False).ids
    c2 = eng.prefix_begin(ids2)
    check(c1 == 0 and c2 == len(ids) + len(o1) - 1, f"prefix_begin continues the held sequence ({c1}, {c2})")
    eng.reset()
    c3 = eng.prefix_begin(ids2[:10] + [5] + ids2[11:])
    check(c3 == 0, "prefix_begin starts over on another prompt")


# ---------------------------------------------------------------------------------------------------------------
def suite_mask(eng, n):
    print("== mask", flush=True)
    ids = prompts()[0]
    words = eng.mask_row(0)[1] // 4

    def put(row, allowed):
        """Mask row `row`: only `allowed` (None: every token)."""
        addr, size = eng.mask_row(row)
        m = np.zeros(words, np.uint32) if allowed is not None else np.full(words, 0xFFFFFFFF, np.uint32)
        if allowed is not None:
            for t in allowed:
                m[t >> 5] |= np.uint32(1 << (t & 31))
        ctypes.memmove(addr, m.ctypes.data, size)

    eng.spec_set_drafter("none", 1)
    eng.reset()
    ref = [eng.spec_begin(ids, max_new=64)]
    while len(ref) < 64:
        ref += eng.spec_step()
    ref = ref[:64]

    def run(kind, D, mask_of, n, **kw):
        """Masked spec steps: mask_of(output so far) -> the allowed set (None: all)."""
        eng.spec_set_drafter(kind, D)
        eng.reset()
        put(0, mask_of([]))
        out = [eng.spec_begin(ids, max_new=n, masked=True, **kw)]
        while len(out) < n and out[-1] not in EOS:
            chain = eng.spec_draft()
            assert chain[0] == out[-1], (chain, out)
            for i in range(len(chain)):
                put(i, mask_of(out + chain[1:i + 1]))
            out += eng.spec_step()
        return out[:n]

    for kind, D in MODES:
        check(run(kind, D, lambda p: None, 64) == ref, f"{kind}{D} open masks == unmasked greedy")
    target = ref[10:30] + ref[:10] + ref[40:64]  # (shifted: the drafts often disagree with it)
    for kind, D in MODES:
        o = run(kind, D, lambda p: [target[len(p)]] if len(p) < len(target) else None, len(target))
        check(o == target, f"{kind}{D} forced sequence")
    ban = set(ref)
    allowed = sorted(set(range(248000)) - ban)
    outs = {}
    for kind, D in MODES:
        outs[kind] = run(kind, D, lambda p: allowed, 48)
        check(not (set(outs[kind]) & ban), f"{kind}{D} banned tokens avoided")
    check(outs["dflash"] == outs["none"] == outs["mtp"], "banned set: dflash == mtp == none")
    eng.reset()
    put(0, allowed)
    o = [eng.forward_sample(ids, 0.0, masked=True)]
    while len(o) < 48:
        put(0, allowed)
        o.append(eng.forward_sample([o[-1]], 0.0, masked=True))
    check(o == outs["none"], "forward_sample masked == masked spec steps")
    for kind, D in MODES:
        o = run(kind, D, lambda p: allowed, 48, temperature=0.8, top_k=20, seed=5, logprobs=2)
        check(not (set(o) & ban) and len(eng.logprobs()) >= 1, f"{kind}{D} sampled with masks")
    for kind, D in MODES:
        eng.spec_set_drafter(kind, D)
        eng.reset()
        u = ref[5]
        out = [eng.spec_begin(ids, max_new=64, until=u)]
        while out[-1] != u:
            out += eng.spec_step()
        check(out == ref[:6], f"{kind}{D} until before the grammar")
        eng.spec_set_masked()
        tgt = target[:12]
        while len(out) < 6 + len(tgt):
            chain = eng.spec_draft()
            for i in range(len(chain)):
                k = len(out) - 6 + i
                put(i, [tgt[k]] if k < len(tgt) else None)
            out += eng.spec_step()
        check(out[6:18] == tgt, f"{kind}{D} spec_set_masked, then a forced sequence")


# ---------------------------------------------------------------------------------------------------------------
class Run:
    """One sequence of the park / lanes suites: its prompt, spec_begin arguments, output and logprobs."""

    def __init__(self, eng, prompt, kw, n, ahead=False, limit=True):
        self.eng, self.prompt, self.kw, self.n, self.ahead = eng, prompt, kw, n, ahead
        self.limit = limit  # (max_new n; the lanes suite steps some sequences past n while others catch up)
        self.out, self.lp, self.fed = [], [], 0

    def begin(self):  # (the rest of the prompt)
        self.eng.penalty_init([])
        kw = dict(self.kw, max_new=self.n) if self.limit else self.kw
        self.out = [self.eng.spec_begin(self.prompt[self.fed:], **kw)]
        self.lp += self.eng.logprobs()

    def step(self):
        if self.done():
            return
        self.out += self.eng.spec_step(ahead=self.ahead)
        self.lp += self.eng.logprobs()

    def done(self):
        return len(self.out) >= self.n


def alone(eng, prompt, kw, n, ahead=False, limit=True):
    eng.reset()
    r = Run(eng, prompt, kw, n, ahead, limit)
    r.begin()
    while not r.done():
        r.step()
    return r


def release(eng, where, pool):
    """Unparks one parked sequence, drops the others, resets: every page is back (free, or held only by prefix cache
    checkpoints, which an earlier suite such as ckpt may leave)."""
    if where:
        eng.seq_unpark(where.pop(next(iter(where))))
    for a in list(where.values()):
        eng.seq_drop(a)
    where.clear()
    eng.reset()
    st = eng.cache_stats()
    check(st["free_pages"] + st["checkpoint_only_pages"] == pool,
          f"pages back (free {st['free_pages']} + checkpoints' {st['checkpoint_only_pages']} / {pool})")


def suite_park(eng, n):
    struct, conv, prose = prompts()
    longp = ((prose + struct + conv) * 4)[:2600]
    seqs = {"A": (struct, dict(ignore_eos=True), True),
            "B": (conv, dict(temperature=0.8, seed=5, presence=0.5, logprobs=2, ignore_eos=True), False),
            "C": (longp, dict(ignore_eos=True), True)}
    for kind, D in [("dflash", 7), ("mtp", 3), ("none", 1)]:
        print(f"== park: {kind} {D}", flush=True)
        eng.spec_set_drafter(kind, D)
        ref = {k: alone(eng, p, kw, n, ah) for k, (p, kw, ah) in seqs.items()}
        pool = eng.cache_stats()["pool_pages"]
        eng.reset()
        runs = {k: Run(eng, p, kw, n, ah) for k, (p, kw, ah) in seqs.items()}
        A, B, C = runs["A"], runs["B"], runs["C"]
        A.begin()
        A.step()
        where = {"A": eng.seq_park()}
        C.fed = eng.prefill(C.prompt, 1024, spec=True)  # (part of the prompt, then parked mid-prompt)
        where["C"] = eng.seq_park()
        B.begin()
        B.step()
        running, order, turn = "B", ["C", "A", "B"], 0
        while not all(r.done() for r in runs.values()):
            nxt = order[turn % 3]
            turn += 1
            if nxt != running:
                a = where.pop(nxt)
                eng.seq_swap(a)
                where[running] = a
                running = nxt
            r = runs[running]
            if r.fed < len(r.prompt) and not r.out:
                r.fed += eng.prefill(r.prompt[r.fed:], 1024, spec=True)
                r.begin()
                r.fed = len(r.prompt)
            for _ in range(1 + turn % 3):
                r.step()
        for k in "ABC":
            check(runs[k].out[:n] == ref[k].out[:n], f"{k} interleaved == alone ({n} tokens)")
        check(len(B.lp) >= n and [x[0] for x in B.lp[:n]] == [x[0] for x in ref["B"].lp[:n]], "B logprobs == alone")
        release(eng, where, pool)


def suite_ckpt(eng):
    struct, conv, prose = prompts()
    st = eng.cache_stats
    pool = st()["pool_pages"]

    def gen(ids, n, begin=True):
        """prefix_begin (begin) or a reset, then the rest; returns (cached, tokens)."""
        cached = eng.prefix_begin(ids) if begin else (eng.reset() or 0)
        out = [eng.spec_begin(ids[cached:], max_new=n, ignore_eos=True)]
        while len(out) < n:
            out += eng.spec_step()
        return cached, out[:n]

    def two_turns(p1, n1, tail, n2):
        """Reference: turn 1, then turn 2 continuing the held sequence (no checkpoint)."""
        eng.reset()
        _, o1 = gen(p1, n1)
        ids = p1 + o1 + tail
        c, o2 = gen(ids, n2)
        assert c == len(p1) + len(o1) - 1, c
        return o1, ids, o2

    for kind, D in [("dflash", 7), ("mtp", 3)]:
        print(f"== ckpt: {kind} {D}", flush=True)
        eng.spec_set_drafter(kind, D)
        turn2 = [271, 33, 2308] + conv
        a1r, idsA, refA2 = two_turns(struct, 40, turn2, 40)
        b1r, idsB, refB2 = two_turns(prose * 3, 40, turn2, 40)
        c1r, idsC, refC2 = two_turns(conv, 30, turn2, 30)
        eng.reset()
        _, a1 = gen(struct, 40)
        eng.checkpoint()
        _, b1 = gen(prose * 3, 40)
        eng.checkpoint()
        check(a1 == a1r and b1 == b1r, "turn 1 outputs as the reference")
        cached, a2 = gen(idsA, 40)
        check(cached == len(struct) + len(a1) - 1, f"A resumed from its checkpoint ({cached} of {len(idsA)})")
        check(a2 == refA2, "A turn 2 from the checkpoint == without checkpoints")
        cached, b2 = gen(idsB, 40)
        check(cached == len(prose) * 3 + len(b1) - 1, f"B resumed from its checkpoint ({cached})")
        check(b2 == refB2, "B turn 2 from the checkpoint == without checkpoints")
        _, c1 = gen(conv, 30)
        eng.seq_suspend(eng.seq_park())
        gen(struct, 10)
        cached, c2 = gen(idsC, 30)
        check(cached == len(conv) + len(c1) - 1, f"suspended C resumed ({cached})")
        check(c2 == refC2, "C turn 2 from the suspended state == without checkpoints")
        # mid-prompt: a checkpoint at the end of a shared document; other questions resume there (the reference is
        # the first run, which ends a chunk at the same position)
        doc = (prose + struct) * 3
        cut = len(doc) // 64 * 64
        q1, q2 = [271, 33, 2308] + conv[:40], [271, 33, 1957] + conv[40:90]
        eng.reset()
        cached = eng.prefix_begin(doc + q2, at=[len(doc)])
        # (with QJET_KV_RAM_GIB the previous drafter's checkpoint of the document survived in host RAM)
        check(cached == 0 or (kv_ram and cached == cut), f"a new document starts at 0 ({cached})")
        out = [eng.spec_begin((doc + q2)[cached:], max_new=30, ignore_eos=True)]
        while len(out) < 30:
            out += eng.spec_step()
        ref = out[:30]
        for q, what in ((q1, "another question"), (q2, "the first question again")):
            eng.reset()
            cached, o = gen(doc + q, 30)
            check(cached == cut, f"{what} resumed at the document's checkpoint ({cached}, expected {cut})")
            if q is q2:
                check(o == ref, f"{what} from the checkpoint == the run through it")
        # eviction: two long checkpoints hold most of the pool; a long prompt evicts the older one
        big = (prose + struct + conv) * 8
        eng.reset()
        ref = gen(big[:9000], 20, begin=False)[1]
        gen(big[1:6001], 8)
        eng.checkpoint()
        _, o2 = gen(big[2:6002], 8)
        eng.checkpoint()
        eng.reset()
        s0 = st()
        out = gen(big[:9000], 20, begin=False)[1]
        s1 = st()
        check(s0["checkpoints"] >= 2 and (s1["evicted"] > s0["evicted"] or (kv_ram and s1["checkpoints"] == s0["checkpoints"])),
              f"a long prompt evicted checkpoints (or moved them to host RAM) (evicted {s0['evicted']} -> {s1['evicted']}, "
              f"checkpoints {s0['checkpoints']} -> {s1['checkpoints']})")
        check(out == ref, "output with evictions == without")
        cached, _ = gen(big[2:6002] + o2 + [11, 12, 13], 4)
        check(cached > 0 if s1["checkpoints"] else cached == 0, f"the newer checkpoint resumes if kept ({cached})")
        eng.reset()
        s2 = st()
        check(s2["free_pages"] + s2["checkpoint_only_pages"] == pool,
              f"pages: free {s2['free_pages']} + checkpoints' {s2['checkpoint_only_pages']} == {pool}")


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def suite_lanes(eng, n, modes=(("dflash", 7), ("mtp", 3), ("none", 1)), b_kw=None):
    struct, conv, prose = prompts()
    # D crosses the attention selection budget during decode while the other lanes remain below it.
    longp = ((prose + struct + conv) * 4)[:2032]
    seqs = {"A": (struct, dict(ignore_eos=True)),
            "B": (conv, b_kw or dict(temperature=0.8, seed=5, presence=0.5, logprobs=2, ignore_eos=True)),
            "C": (prose, dict(logprobs=1, ignore_eos=True)),
            "D": (longp, dict(ignore_eos=True))}
    check(eng.max_lanes >= 4, f"max lanes {eng.max_lanes} (MAX_SEQS=4)")
    for kind, D in modes:
        print(f"== lanes: {kind} {D}", flush=True)
        eng.spec_set_drafter(kind, D)
        ref = {k: alone(eng, p, kw, n, limit=False) for k, (p, kw) in seqs.items()}
        pool = eng.cache_stats()["pool_pages"]
        eng.reset()
        runs = {k: Run(eng, p, kw, n, limit=False) for k, (p, kw) in seqs.items()}
        where = {}
        for k in "ABC":
            runs[k].begin()
            where[k] = eng.seq_park()
        runs["D"].begin()
        running = "D"

        def lanes_step(names):
            new = eng.spec_step_lanes([None if k == running else where[k] for k in names])
            for z, k in enumerate(names):
                runs[k].out += new[z]
                runs[k].lp += eng.logprobs(z)

        sched = [("ABCD", 4), ("AB", 2), ("solo", 1), ("CDA", 2), ("BD", 1)]
        turn = 0
        while not all(len(r.out) >= n for r in runs.values()):
            names, reps = sched[turn % len(sched)]
            turn += 1
            for _ in range(reps):
                if names == "solo":
                    runs[running].out += eng.spec_step(ahead=False)
                    runs[running].lp += eng.logprobs()
                else:
                    lanes_step(list(names))
            if turn % 3 == 0:  # another sequence becomes the running one
                nxt = "ABCD"[(turn // 3) % 4]
                if nxt != running:
                    a = where.pop(nxt)
                    eng.seq_swap(a)
                    where[running] = a
                    running = nxt
        for k in seqs:
            a, b = runs[k].out[:n], ref[k].out[:n]
            check(a == b, f"{k} batched == alone ({n} tokens)" + ("" if a == b else f" (differs at {first_diff(a, b)})"))
        for k in "BC":
            check(runs[k].lp[:n] == ref[k].lp[:n] and len(runs[k].lp) >= n, f"{k} logprobs == alone")
        release(eng, where, pool)


# ---------------------------------------------------------------------------------------------------------------
# checkpoints move to host RAM instead of being evicted (QJET_KV_RAM_GIB), or the pool has room in host RAM for them
# (QWEN4_KV_RAM_GIB)
kv_ram = any(float(os.environ.get(v) or 0) > 0 for v in ("QJET_KV_RAM_GIB", "QWEN4_KV_RAM_GIB"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", default=",".join(SUITES), help=f"comma-separated: {', '.join(SUITES)}")
    ap.add_argument("--n", type=int, default=80, help="tokens generated per sequence (features: also the plain run)")
    ap.add_argument("--model", help="the Qwen4-35B-A3B GGUF (default: the pinned download)")
    ap.add_argument("--drafts", help="the drafters, comma-separated: MTP GGUF, DFlash 2 directory (default: downloads)")
    ap.add_argument("--kv-dtype", default="bf16", choices=["bf16", "fp8", "nvfp4", "fp8k_nvfp4v"],
                    help="the KV cache (bf16: f16 for Qwen4; default bf16)")
    args = ap.parse_args()
    suites = [s for s in args.suites.split(",") if s]
    if bad := set(suites) - set(SUITES):
        sys.exit(f"unknown suites: {', '.join(sorted(bad))}")
    os.environ.setdefault("MAX_SEQS", "4")  # (park, ckpt and lanes need parking areas; lanes four sequences)
    os.environ.setdefault("STATE_HOST_CACHE", "4")  # (ckpt: the prefix cache, as the server's default)

    from qwen27b import paths
    from q27lib import Engine

    model = args.model or str(paths.qwen4_model())
    drafts = args.drafts or paths.qwen4_drafts(model)
    if not drafts or "," not in drafts:
        sys.exit("both drafters are needed (the MTP GGUF and the DFlash 2 directory): scripts/download_weights.py")
    tokenizer = None
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(paths.qwen4_tokenizer(model)))
    except (ImportError, OSError, AttributeError) as e:
        print(f"no tokenizer ({e}): the EOS checks are skipped")
    eng = Engine(model, max_tokens=16384, prefill_chunk=1024, draft=drafts, kv_dtype=args.kv_dtype)
    print(f"parking areas {eng.park_slots}, lanes {eng.max_lanes}, KV {args.kv_dtype}", flush=True)
    for s in suites:
        if s == "features":
            suite_features(eng, max(args.n, 64), tokenizer)
        elif s == "mask":
            suite_mask(eng, args.n)
        elif s == "park":
            suite_park(eng, args.n)
        elif s == "ckpt":
            suite_ckpt(eng)
        elif s == "lanes":
            suite_lanes(eng, args.n)
    eng.close()
    print("ALL OK" if not fails else f"FAILED ({len(fails)}): {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

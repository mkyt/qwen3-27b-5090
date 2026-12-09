"""Sampling with a seed (docs/decisions.md "Sampling"): the token at sequence index i is drawn by (seed, i) alone, so
plain decoding (forward_sample) and speculative decoding (spec_begin / spec_step, any drafter, depth or tree) give the
same tokens with the same seed, and the draws follow the target distribution.

For N seeds, both modes run the same prompt for --gen tokens with the seed; every pair must be identical. The first
tokens of the N plain runs are compared with N draws on the host from the engine's own distribution of that row (its
raw top-20 logprobs with the temperature, top-k, min-p and top-p applied) by a chi-square test of homogeneity
(categories with small counts merged): a biased sampler shows up as a tiny p-value.

--min-p, --presence and --frequency test those settings too (the penalties count the earlier output, also on the draft
path within a step). Q27_SPEC_PATHS > 1: draft trees.

    docker compose --profile dev run --rm dev python scripts/spec_sampling_test.py --n 500
    docker compose --profile dev run --rm dev python scripts/spec_sampling_test.py --n 500 --min-p 0.05 --presence 1.5 --frequency 0.5
"""

import argparse
import collections
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine/python"))
sys.path.insert(0, str(ROOT / "reference"))

PROMPTS = {
    "story": "Write the opening sentence of a short story about a cat who learns to fly.",
    "ja": "猫についての短い詩を書いてください。",
}


def chi2_homogeneity(a: collections.Counter, b: collections.Counter, min_expected=5.0):
    """Two-sample chi-square on the categories of a and b; rare categories merged into one."""
    na, nb = sum(a.values()), sum(b.values())
    cats = sorted(set(a) | set(b), key=lambda c: -(a[c] + b[c]))
    rows, rest = [], [0, 0]
    for c in cats:
        tot = a[c] + b[c]
        if tot * min(na, nb) / (na + nb) >= min_expected:
            rows.append((a[c], b[c]))
        else:
            rest[0] += a[c]
            rest[1] += b[c]
    if sum(rest) > 0:
        rows.append(tuple(rest))
    if len(rows) < 2:
        return 0.0, 0, 1.0
    stat = 0.0
    for x, y in rows:
        t = x + y
        ex, ey = t * na / (na + nb), t * nb / (na + nb)
        stat += (x - ex) ** 2 / ex + (y - ey) ** 2 / ey
    dof = len(rows) - 1
    import torch  # (no scipy in the image) chi2 survival function = regularized upper incomplete gamma
    return stat, dof, float(torch.special.gammaincc(torch.tensor(dof / 2, dtype=torch.float64),
                                                    torch.tensor(stat / 2, dtype=torch.float64)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence", type=float, default=0.0)
    ap.add_argument("--frequency", type=float, default=0.0)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--out", default="")
    ap.add_argument("--draft", default="dflash2", choices=["dflash2", "dspine"])
    ap.add_argument("--gen", type=int, default=24, help="tokens per run")
    args = ap.parse_args()
    assert args.top_k <= 20, "the host reference needs the row's top-20 logprobs"
    # Tree verification (Q27_SPEC_PATHS > 1) runs its attention on CUDA cores, decode and chains on tensor cores: another
    # summation order, so a few logits differ in the last bits and now and then a draw too (greedy alike). Both on CUDA
    # cores here, where the rows are the decode rows bit for bit.
    if int(os.environ.get("Q27_SPEC_PATHS", "1")) > 1:
        os.environ.setdefault("QJET_ATTN_TC", "0")

    import numpy as np
    from transformers import AutoTokenizer

    from q27lib import Engine
    from qwen27b.weights import DFLASH2, DSPINE, TARGET, snapshot

    tok = AutoTokenizer.from_pretrained(snapshot(*TARGET))
    eng = Engine(snapshot(*TARGET), max_tokens=1024, draft=snapshot(*(DSPINE if args.draft == "dspine" else DFLASH2)))
    smp = (args.temperature, args.top_k, args.top_p)
    more = dict(min_p=args.min_p, presence=args.presence, frequency=args.frequency)
    report = {"args": vars(args), "tests": [], "differ": []}
    for name in args.prompts.split(","):
        ids = tok.apply_chat_template([{"role": "user", "content": PROMPTS[name]}], add_generation_prompt=True,
                                      enable_thinking=False)
        ids = list(ids["input_ids"]) if not isinstance(ids, list) else ids
        plain, spec, steps = [], [], 0
        t0 = time.perf_counter()
        for s in range(args.n):
            seed = 1000003 * s + 7
            eng.reset()
            eng.penalty_init([])
            a = [eng.forward_sample(ids, *smp, seed, **more, logprobs=20 if s == 0 else -1)]
            if s == 0:
                row = eng.logprobs()[0][1]  # (the raw top 20 of the first token's row)
            while len(a) < args.gen:
                a.append(eng.forward_sample([a[-1]], *smp, seed, **more))
            plain.append(a)
            eng.reset()
            eng.penalty_init([])
            b = [eng.spec_begin(ids, *smp, seed=seed, **more, ignore_eos=True)]
            while len(b) < args.gen:
                b += eng.spec_step()
                steps += 1
            spec.append(b[:args.gen])
            if (s + 1) % 100 == 0:
                print(f"{name}: {s + 1}/{args.n} ({time.perf_counter() - t0:.0f} s)", flush=True)
        differ = [(s, next(i for i, (x, y) in enumerate(zip(p, q)) if x != y))
                  for s, (p, q) in enumerate(zip(plain, spec)) if p != q]
        report["differ"].append({"prompt": name, "runs": args.n, "differ": differ})
        print(f"--- {name}: {args.n - len(differ)}/{args.n} runs identical (plain == spec, {args.gen} tokens); "
              f"{args.n * (args.gen - 1) / max(steps, 1):.2f} tokens per spec step"
              + (f"; differ (seed index, position): {differ[:10]}" if differ else ""))
        # the first tokens against host draws from the row's distribution (the sampler's cuts on the raw top 20)
        v = np.array([lp for _, lp in row], np.float64) / args.temperature
        v = v[:args.top_k]
        p = np.exp(v - v[0])
        if args.min_p > 0:
            p = np.where(p >= args.min_p, p, 0.0)
        c = np.cumsum(p / p.sum())
        p[int(np.searchsorted(c, args.top_p)) + 1:] = 0.0
        host = np.random.default_rng(1).choice([t for t, _ in row][:args.top_k], size=args.n, p=p / p.sum())
        tests = [("token 1 vs the host's draws", collections.Counter(x[0] for x in plain),
                  collections.Counter(int(x) for x in host))]
        for label, a, b in tests:
            stat, dof, pv = chi2_homogeneity(a, b)
            print(f"{label:45s} chi2 {stat:8.2f}  dof {dof:3d}  p {pv:.3f}")
            report["tests"].append({"prompt": name, "test": label, "chi2": stat, "dof": dof, "p": pv})
    eng.close()
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    ps = [t["p"] for t in report["tests"]]
    same = all(not d["differ"] for d in report["differ"])
    print(f"min p {min(ps):.3f} over {len(ps)} tests (Bonferroni 0.01 / {len(ps)} = {0.01 / len(ps):.4f}); "
          f"plain == spec in every run: {same}")
    sys.exit(0 if min(ps) > 0.01 / len(ps) and same else 1)


if __name__ == "__main__":
    main()

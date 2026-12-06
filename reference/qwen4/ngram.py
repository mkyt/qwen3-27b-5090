"""Row ids of the per-layer n-gram embedding (PLE) table of Qwen4-Exp.

For token t at position p, n-gram n (2..ngram_size) mixes the token and its n-1 predecessors:
    v = ctx[0]*m[0] xor ctx[1]*m[1] xor ... xor ctx[n-1]*m[n-1]      (ctx[0] = t, ctx[1] = the token before, ...)
and head h of that n-gram reads row  v mod vocab[h] + offset[h].  A predecessor before the sequence start, and
every predecessor at or before an EOS among the predecessors, reads as EOS (the token's own EOS does not cut its
context). The products stay below 2^63 (multipliers < 2^63 / vocab), so int64 arithmetic is exact.
"""

import torch


def ngram_rows(ids, prev, multipliers, offsets, vocab_sizes, heads_per_ngram, eos):
    """ids [T] (int64) after the predecessor tokens `prev` (list, oldest first; may be shorter than ngram_size-1).

    Returns rows [T, n_heads] (int64): the 2-gram heads first, then the 3-gram heads, ..."""
    n_gram = len(multipliers)
    n_prev = n_gram - 1
    ids = torch.as_tensor(ids, dtype=torch.int64)
    T = ids.shape[0]
    hist = [int(eos)] * max(0, n_prev - len(prev)) + [int(t) for t in prev][-n_prev:] if n_prev else []
    seq = torch.cat((torch.tensor(hist, dtype=torch.int64), ids))  # seq[n_prev + i] = ids[i]
    m = torch.tensor([int(x) for x in multipliers], dtype=torch.int64)
    off = torch.tensor([int(x) for x in offsets], dtype=torch.int64)
    voc = torch.tensor([int(x) for x in vocab_sizes], dtype=torch.int64)

    ctx = [ids]
    cut = torch.zeros(T, dtype=torch.bool)
    for s in range(1, n_gram):
        t = seq[n_prev - s:n_prev - s + T]
        cut = cut | (t == eos)
        ctx.append(torch.where(cut, torch.full_like(t, eos), t))

    rows = []
    for n in range(2, n_gram + 1):
        v = ctx[0] * m[0]
        for j in range(1, n):
            v = v ^ (ctx[j] * m[j])
        base = (n - 2) * heads_per_ngram
        for g in range(heads_per_ngram):
            h = base + g
            rows.append(v % voc[h] + off[h])
    return torch.stack(rows, dim=1)

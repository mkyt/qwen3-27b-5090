"""Qwen4-35B-A3B reference (reference/qwen4): n-gram row ids, and state carried between calls.

    pytest tests/test_qwen4.py              # the n-gram ids (no weights)
    pytest -m gpu tests/test_qwen4.py       # decode steps vs one prefill (the UD-Q4_K_XL GGUF, GPU)
"""

import pytest
import torch

from qwen4.ngram import ngram_rows

# The checkpoint's constants (Qwen/Qwen4-35B-A3B buffers, also in the GGUF metadata).
MULT = [23703573157769, 20109073645365, 8052911324071]
VOCAB = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
         10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
OFFS = [sum(VOCAB[:i]) for i in range(16)]
EOS = 248044


def rows(ids, prev=()):
    return ngram_rows(torch.tensor(ids), list(prev), MULT, OFFS, VOCAB, 8, EOS)


def direct(ctx):
    """Row ids of one position from its context (ctx[0] = the token, ctx[1] = the one before, ...)."""
    out = []
    for n in (2, 3):
        v = 0
        for j in range(n):
            v ^= ctx[j] * MULT[j]
        out += [v % VOCAB[(n - 2) * 8 + g] + OFFS[(n - 2) * 8 + g] for g in range(8)]
    return out


def test_formula_and_sequence_start():
    r = rows([11, 22, 33])
    assert r.shape == (3, 16)
    assert r[0].tolist() == direct([11, EOS, EOS])
    assert r[1].tolist() == direct([22, 11, EOS])
    assert r[2].tolist() == direct([33, 22, 11])
    assert all(OFFS[h] <= int(r[2, h]) < OFFS[h] + VOCAB[h] for h in range(16))


def test_eos_cuts_the_context():
    r = rows([5, EOS, 7, 8])
    assert r[1].tolist() == direct([EOS, 5, EOS])  # its own EOS does not cut its context
    assert r[2].tolist() == direct([7, EOS, EOS])  # everything at or before the EOS reads as EOS
    assert r[3].tolist() == direct([8, 7, EOS])


def test_incremental_equals_one_call():
    ids = [101, 202, EOS, 303, 404, 505]
    full = rows(ids)
    for cut in range(1, len(ids)):
        tail = rows(ids[cut:], prev=ids[:cut])
        assert torch.equal(tail, full[cut:])


@pytest.mark.gpu
@pytest.mark.slow
def test_decode_steps_equal_one_prefill():
    """Without activation rounding and with an fp32 cache, prefill + decode steps (recurrent GDN, the QSA pooled
    keys and selection from the carried indexer keys, the PLE conv history and predecessors) give the logits of
    one prefill of the whole sequence. 2,060 tokens: past the dense limit (2,051), so the selection is sparse."""
    from qwen4.model import Qwen4Reference, SeqState, default_checkpoint

    ck = default_checkpoint()
    ref = Qwen4Reference(ck, device="cuda", act_quant=False, kv_dtype="fp32")
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 200000, (2060,), generator=g)
    ids[1000] = EOS
    with torch.no_grad():
        full = ref.forward(ids, SeqState(), all_logits=True)[-4:]
        st = SeqState()
        ref.forward(ids[:-4], st)
        ref.gdn = "recurrent"
        steps = torch.cat([ref.forward(ids[i:i + 1], st) for i in range(len(ids) - 4, len(ids))])
    lp_full, lp_step = full.log_softmax(-1), steps.log_softmax(-1)
    kl = (lp_full.exp() * (lp_full - lp_step)).sum(-1)
    assert torch.equal(full.argmax(-1), steps.argmax(-1))
    assert kl.max() < 1e-3, kl

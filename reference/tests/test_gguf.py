"""GGUF decoders against scalar ports of ggml-quants.c (dequantize_row_*), q8_1 activations, the Qwen3.5 layout."""

import struct

import numpy as np
import pytest
import torch

from qwen27b.gguf import GGML_TYPES, KVALUES_IQ4NL, TYPE_IDS, dequantize, tiled_to_grouped, untile_rows
from qwen27b.quant import QLinear, quant_act_q8_1


def f16(b, o):
    return float(np.frombuffer(bytes(b[o:o + 2]), "<f2")[0])


def scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def ref_q4_k(b):
    d, dmin, sc, q = f16(b, 0), f16(b, 2), b[4:16], b[16:144]
    y, is_, qo = [], 0, 0
    for _ in range(0, 256, 64):
        s, m = scale_min_k4(is_, sc); d1, m1 = np.float32(d) * s, np.float32(dmin) * m
        s, m = scale_min_k4(is_ + 1, sc); d2, m2 = np.float32(d) * s, np.float32(dmin) * m
        y += [d1 * (q[qo + l] & 0xF) - m1 for l in range(32)]
        y += [d2 * (q[qo + l] >> 4) - m2 for l in range(32)]
        qo += 32; is_ += 2
    return y


def ref_q5_k(b):
    d, dmin, sc, qh, ql = f16(b, 0), f16(b, 2), b[4:16], b[16:48], b[48:176]
    y, is_, qo, u1, u2 = [], 0, 0, 1, 2
    for _ in range(0, 256, 64):
        s, m = scale_min_k4(is_, sc); d1, m1 = np.float32(d) * s, np.float32(dmin) * m
        s, m = scale_min_k4(is_ + 1, sc); d2, m2 = np.float32(d) * s, np.float32(dmin) * m
        y += [d1 * ((ql[qo + l] & 0xF) + (16 if qh[l] & u1 else 0)) - m1 for l in range(32)]
        y += [d2 * ((ql[qo + l] >> 4) + (16 if qh[l] & u2 else 0)) - m2 for l in range(32)]
        qo += 32; is_ += 2; u1 <<= 2; u2 <<= 2
    return y


def ref_q6_k(b):
    ql, qh, sc, d = b[0:128], b[128:192], np.frombuffer(bytes(b[192:208]), np.int8), f16(b, 208)
    y = [0.0] * 256
    for n in range(2):
        L, H, S, Y = ql[64 * n:], qh[32 * n:], sc[8 * n:], 128 * n
        for l in range(32):
            is_ = l // 16
            q1 = ((L[l] & 0xF) | (((H[l] >> 0) & 3) << 4)) - 32
            q2 = ((L[l + 32] & 0xF) | (((H[l] >> 2) & 3) << 4)) - 32
            q3 = ((L[l] >> 4) | (((H[l] >> 4) & 3) << 4)) - 32
            q4 = ((L[l + 32] >> 4) | (((H[l] >> 6) & 3) << 4)) - 32
            for k, qq in enumerate((q1, q2, q3, q4)):
                y[Y + l + 32 * k] = np.float32(d) * np.float32(S[is_ + 2 * k]) * qq
    return y


def ref_q3_k(b):
    hm, q, d = b[0:32], b[32:96], f16(b, 108)
    aux = list(struct.unpack("<3I", bytes(b[96:108]))) + [0]
    k1, k2, tmp = 0x03030303, 0x0F0F0F0F, aux[2]
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4)
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4)
    scales = np.frombuffer(struct.pack("<4I", *aux), np.int8)
    y, is_, m, qo = [], 0, 1, 0
    for _ in range(2):
        shift = 0
        for _ in range(4):
            dl = np.float32(d) * (int(scales[is_]) - 32); is_ += 1
            y += [dl * (((q[qo + l] >> shift) & 3) - (0 if hm[l] & m else 4)) for l in range(16)]
            dl = np.float32(d) * (int(scales[is_]) - 32); is_ += 1
            y += [dl * (((q[qo + l + 16] >> shift) & 3) - (0 if hm[l + 16] & m else 4)) for l in range(16)]
            shift += 2; m <<= 1
        qo += 32
    return y


def ref_iq4_xs(b):
    d, sh, sl, qs = f16(b, 0), struct.unpack("<H", bytes(b[2:4]))[0], b[4:8], b[8:136]
    y = []
    for ib in range(8):
        ls = ((sl[ib // 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4)
        dl = np.float32(d) * (ls - 32)
        q = qs[16 * ib:16 * ib + 16]
        y += [dl * KVALUES_IQ4NL[q[j] & 0xF] for j in range(16)] + [dl * KVALUES_IQ4NL[q[j] >> 4] for j in range(16)]
    return y


def ref_iq4_nl(b):
    d, qs = f16(b, 0), b[2:18]
    return [np.float32(d) * KVALUES_IQ4NL[qs[j] & 0xF] for j in range(16)] + \
           [np.float32(d) * KVALUES_IQ4NL[qs[j] >> 4] for j in range(16)]


def ref_q8_0(b):
    d, q = f16(b, 0), np.frombuffer(bytes(b[2:34]), np.int8)
    return [np.float32(d) * int(v) for v in q]


REFS = {"Q4_K": ref_q4_k, "Q5_K": ref_q5_k, "Q6_K": ref_q6_k, "Q3_K": ref_q3_k, "IQ4_XS": ref_iq4_xs,
        "IQ4_NL": ref_iq4_nl, "Q8_0": ref_q8_0}
# byte offsets of the f16 scales (kept finite and small; random bytes elsewhere)
F16_AT = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "Q3_K": (108,), "IQ4_XS": (0,), "IQ4_NL": (0,), "Q8_0": (0,)}


@pytest.mark.parametrize("name", sorted(REFS))
def test_decoder_matches_ggml_scalar(name):
    rng = np.random.default_rng(TYPE_IDS[name])
    _, n, nb = GGML_TYPES[TYPE_IDS[name]]
    blocks = rng.integers(0, 256, (6, nb), dtype=np.uint8)
    for o in F16_AT[name]:
        blocks[:, o:o + 2] = np.frombuffer(rng.uniform(-0.01, 0.01, 6).astype("<f2").tobytes(), np.uint8).reshape(6, 2)
    got = dequantize(torch.from_numpy(blocks.reshape(2, -1)), name)  # 2 rows of 3 blocks
    want = np.array([REFS[name]([int(v) for v in b]) for b in blocks], dtype=np.float32).reshape(2, -1)
    assert got.shape == (2, 3 * n)
    np.testing.assert_array_equal(got.numpy(), want)


def test_q8_1_activations():
    torch.manual_seed(0)
    x = torch.randn(3, 128) * 5
    q = quant_act_q8_1(x)
    blocks, xb = q.reshape(-1, 32), x.reshape(-1, 32)
    d = (xb.abs().amax(-1) / 127).half().float()
    codes = blocks / d[:, None]
    assert torch.allclose(codes, codes.round(), atol=1e-4) and codes.abs().max() <= 127.01
    assert ((xb - blocks).abs() <= d[:, None] * 0.57).all()  # half a step + the f16 rounding of d (127 * 2^-11)
    assert torch.equal(quant_act_q8_1(torch.zeros(1, 32)), torch.zeros(1, 32))
    # halves round away from zero (roundf): 63.5 -> 64 with d = 1
    v = torch.zeros(1, 32); v[0, 0], v[0, 1] = 127.0, -63.5
    assert quant_act_q8_1(v)[0, 1].item() == -64.0
    lin = QLinear("q8_1", torch.eye(128))
    assert torch.equal(lin(x), q)


def test_untile_value_heads():
    perm = tiled_to_grouped(48, 16)
    assert sorted(perm.tolist()) == list(range(48))
    # grouped head g = key * 3 + j sits at tiled j * 16 + key
    assert perm[0] == 0 and perm[1] == 16 and perm[2] == 32 and perm[3] == 1
    t = torch.arange(48 * 2).reshape(96, 1)  # head_dim 2
    u = untile_rows(t, 2)
    assert u[2:4, 0].tolist() == [32, 33]

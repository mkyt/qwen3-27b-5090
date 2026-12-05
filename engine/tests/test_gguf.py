"""GGUF block weights (Phase G): the tiled layout and the skinny GEMM against the reference decoders
(reference/qwen27b/gguf.py, checked against gguf-py) and q8_1 activations."""

import numpy as np
import pytest
import torch

from q27lib import call, lib
from qwen27b.gguf import GGML_TYPES, TYPE_IDS, dequantize
from qwen27b.quant import quant_act_q8_1

dev = "cuda"
TYPES = ["Q4_K", "Q5_K", "Q6_K", "Q3_K", "IQ4_XS", "IQ4_NL", "Q8_0", "Q4_0", "Q4_1", "Q2_K", "IQ2_XXS", "IQ2_XS",
         "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M"]
F16_AT = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "Q3_K": (108,), "IQ4_XS": (0,), "IQ4_NL": (0,), "Q8_0": (0,),
          "Q4_0": (0,), "Q4_1": (0, 2), "Q2_K": (80, 82), "IQ2_XXS": (0,), "IQ2_XS": (0,), "IQ2_S": (0,),
          "IQ3_XXS": (0,), "IQ3_S": (0,), "IQ1_S": (0,), "IQ1_M": ()}
WS = 64 << 20


def random_rows(name, N, K, seed=0):
    """Random GGUF rows uint8 [N][row bytes] with small finite f16 scales."""
    rng = np.random.default_rng(seed)
    _, n, nb = GGML_TYPES[TYPE_IDS[name]]
    blocks = rng.integers(0, 256, (N * K // n, nb), dtype=np.uint8)
    for o in F16_AT[name]:
        h = rng.uniform(-0.02, 0.02, len(blocks)).astype("<f2")
        blocks[:, o:o + 2] = np.frombuffer(h.tobytes(), np.uint8).reshape(-1, 2)
    if name == "IQ1_M":  # (its f16 scale is the top nibbles of the 4 scale words)
        h = np.frombuffer(rng.uniform(-0.02, 0.02, len(blocks)).astype("<f2").tobytes(), "<u2")
        sc = blocks[:, 48:56].copy().view("<u2")
        for k in range(4):
            sc[:, k] = (sc[:, k] & 0x0FFF) | (((h >> (4 * k)) & 0xF) << 12)
        blocks[:, 48:56] = sc.view(np.uint8)
    return torch.from_numpy(blocks.reshape(N, -1))


def tiled(name, raw, N, K):
    w = torch.zeros(lib().q27t_gg_tiled_bytes(TYPE_IDS[name], N, K), dtype=torch.uint8, device=dev)
    src = raw.to(dev)
    call("q27t_gg_tile", src, TYPE_IDS[name], N, K, raw.shape[1], w)
    return w


def q8_1(x):
    T, K = x.shape
    q = torch.empty(T, K, dtype=torch.int8, device=dev)
    ds = torch.empty(T, K // 32, 2, device=dev)
    call("q27t_quant_q8_1", x, K, T, K, q, ds)
    return q, ds


def run(name, w, q, ds, N, K, c=None, beta=0.0):
    M = q.shape[0]
    d = torch.empty(M, N, device=dev)
    ws = torch.empty(WS, dtype=torch.uint8, device=dev)
    call("q27t_skinny_gg", TYPE_IDS[name], M, N, K, q, ds, w, c, beta, d, ws, WS)
    return d


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("N,K", [(64, 512), (256, 5120)])
def test_skinny_gg_matches_reference(name, N, K):
    raw = random_rows(name, N, K, seed=TYPE_IDS[name])
    W = dequantize(raw, name).double()  # [N][K]
    w = tiled(name, raw, N, K)
    x = torch.randn(64, K, device=dev)
    q, ds = q8_1(x)
    xq = quant_act_q8_1(x.cpu()).double()
    ref = xq @ W.T
    scale = (xq.abs() @ W.abs().T).max().item()
    full = run(name, w, q, ds, N, K)
    err = (full.double().cpu() - ref).abs().max().item()
    assert err <= 2e-6 * scale, (err, scale)
    for M in (1, 3, 8, 9, 33):  # a token's outputs do not depend on M (bit for bit)
        assert torch.equal(run(name, w, q[:M], ds[:M], N, K), full[:M]), M


def test_skinny_gg_residual():
    N, K, M = 128, 1024, 5
    raw = random_rows("Q5_K", N, K)
    w = tiled("Q5_K", raw, N, K)
    q, ds = q8_1(torch.randn(M, K, device=dev))
    c = torch.randn(M, N, device=dev)
    plain = run("Q5_K", w, q, ds, N, K)
    out = run("Q5_K", w, q, ds, N, K, c, 1.0)
    torch.testing.assert_close(out, plain + c, rtol=0, atol=1e-5)


def test_gg_tile_rows_offset():
    """Rows 16.. tiled on their own land where the whole matrix's tiling puts them."""
    N, K = 48, 512
    raw = random_rows("Q6_K", N, K)
    whole = tiled("Q6_K", raw, N, K)
    part = tiled("Q6_K", raw[16:], N - 16, K)
    off = lib().q27t_gg_tiled_bytes(TYPE_IDS["Q6_K"], 16, K)
    assert torch.equal(whole[off:], part)


def run_many(name, w, q, ds, N, K, c=None, beta=0.0):
    M = q.shape[0]
    d = torch.empty(M, N, device=dev)
    call("q27t_gemm_gg", TYPE_IDS[name], M, N, K, q, ds, w, c, beta, d)
    return d


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("N,K", [(144, 512), (256, 2560)])
def test_gemm_gg_matches_reference(name, N, K):
    raw = random_rows(name, N, K, seed=TYPE_IDS[name] + 1)
    W = dequantize(raw, name).double()
    w = tiled(name, raw, N, K)
    x = torch.randn(300, K, device=dev)
    q, ds = q8_1(x)
    xq = quant_act_q8_1(x.cpu()).double()
    ref = xq @ W.T
    scale = (xq.abs() @ W.abs().T).max().item()
    full = run_many(name, w, q, ds, N, K)
    err = (full.double().cpu() - ref).abs().max().item()
    assert err <= 2e-6 * scale, (err, scale)
    for M in (1, 65, 129, 200):  # a token's outputs do not depend on M (bit for bit)
        assert torch.equal(run_many(name, w, q[:M], ds[:M], N, K), full[:M]), M
    # and not on the tile: tokens 128.. alone equal the same tokens at rows 128.. of the whole
    assert torch.equal(run_many(name, w, q[128:], ds[128:], N, K), full[128:])


def test_gemm_gg_residual_in_place():
    N, K, M = 128, 1024, 130
    raw = random_rows("IQ4_XS", N, K)
    w = tiled("IQ4_XS", raw, N, K)
    q, ds = q8_1(torch.randn(M, K, device=dev))
    plain = run_many("IQ4_XS", w, q, ds, N, K)
    c = torch.randn(M, N, device=dev)
    want = plain + c
    call("q27t_gemm_gg", TYPE_IDS["IQ4_XS"], M, N, K, q, ds, w, c, 1.0, c)
    torch.testing.assert_close(c, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", TYPES)
def test_gg_dequant_matches_reference(name):
    """GGUF rows as in the file -> BF16 on the device: the reference decoders' values, rounded."""
    N, K = 40, 768  # (rows need not be a multiple of 16)
    raw = random_rows(name, N, K, seed=TYPE_IDS[name] + 7)
    want = dequantize(raw, name).bfloat16()
    out = torch.empty(N, K, dtype=torch.bfloat16, device=dev)
    call("q27t_gg_dequant", TYPE_IDS[name], raw.to(dev), N, K, raw.shape[1], out)
    got = out.cpu()
    # (the decoders may differ in the last fp32 bit, s * q - m against d * sc * q - dmin * m: within a BF16 step)
    torch.testing.assert_close(got.float(), want.float(), rtol=2 ** -7, atol=1e-6)
    assert (got == want).float().mean() > 0.99


def test_quant_q8_1_vtiled():
    """The GDN output's value heads in llama.cpp's tiled order: head j * 16 + g = grouped head g * 3 + j."""
    T = 5
    x = torch.randn(T, 48 * 128, device=dev)
    perm = [(P % 16) * 3 + P // 16 for P in range(48)]
    xt = x.reshape(T, 48, 128)[:, perm].reshape(T, -1).contiguous()
    q0, ds0 = q8_1(xt)
    q = torch.empty_like(q0)
    ds = torch.empty_like(ds0)
    call("q27t_quant_q8_1_vtiled", x, 48 * 128, T, q, ds)
    assert torch.equal(q, q0) and torch.equal(ds, ds0)

"""GGUF files (llama.cpp's format) for the reference model: a reader, the ggml block decoders, and a
checkpoint view with the Hugging Face tensor names and layouts (Phase G).

The decoders follow ggml-quants.c (dequantize_row_*) in fp32 on any torch device; the values are those of
llama.cpp's own dequantization. Activations of the block-quantized linears are quantized as llama.cpp
does on CUDA (q8_1: 32 values per block, d = amax / 127 stored as f16, codes round(x / d)), see quant.py.

llama.cpp's Qwen3.5 exporter (convert_hf_to_gguf.py, arch `qwen35`) changes the layout of some tensors;
GGUFCheckpoint undoes it:
  - the GDN value heads are in the "tiled" order (head h of key group g at h * 16 + g instead of
    g * 3 + h): the v rows of attn_qkv, attn_gate (z), ssm_alpha / ssm_beta, ssm_a, ssm_dt.bias and the v
    channels of ssm_conv1d. ssm_out has them on its input columns, which a row gather cannot move: its
    columns are permuted after decoding (the engine instead permutes the activation, PG-3 notes);
  - zero-centred RMSNorm weights are stored as 1 + w (attn_norm, post_attention_norm, output_norm,
    attn_q_norm, attn_k_norm); ssm_norm is not zero-centred and is stored as is;
  - ssm_a is -exp(A_log);
  - the MTP layer (blk.64.nextn.*) is not read.
"""

import json
import pathlib

import numpy as np
import torch

from .quant import QLinear

GGUF_MAGIC = b"GGUF"
_SCALAR = {0: "<u1", 1: "<i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "<u1", 10: "<u8", 11: "<i8",
           12: "<f8"}

# ggml type id -> (name, values per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 20: ("IQ4_NL", 32, 18), 23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 10: ("Q2_K", 256, 84), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 22: ("IQ2_S", 256, 82), 18: ("IQ3_XXS", 256, 98), 21: ("IQ3_S", 256, 110),
    19: ("IQ1_S", 256, 50), 29: ("IQ1_M", 256, 56),
}
TYPE_IDS = {v[0]: k for k, v in GGML_TYPES.items()}


class _Cursor:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def scalar(self, t):
        dt = np.dtype(_SCALAR[t])
        v = np.frombuffer(self.buf, dt, 1, self.pos)[0]
        self.pos += dt.itemsize
        return bool(v) if t == 7 else v.item()

    def string(self):
        n = self.scalar(10)
        s = bytes(self.buf[self.pos:self.pos + n]).decode("utf-8", "replace")
        self.pos += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.scalar(4), self.scalar(10)
            if et in _SCALAR and et != 7:  # numeric arrays in one read
                dt = np.dtype(_SCALAR[et])
                v = np.frombuffer(self.buf, dt, n, self.pos)
                self.pos += dt.itemsize * n
                return v
            return [self.value(et) for _ in range(n)]
        return self.scalar(t)


class TensorInfo:
    def __init__(self, name, shape, type_id, offset):
        self.name, self.shape, self.type_id, self.offset = name, shape, type_id, offset  # shape: row-major
        if type_id not in GGML_TYPES:
            raise ValueError(f"{name}: ggml type {type_id} is not supported")
        self.type_name, self.block_values, self.block_bytes = GGML_TYPES[type_id]
        if shape[-1] % self.block_values:
            raise ValueError(f"{name}: row of {shape[-1]} is not whole {self.type_name} blocks")
        self.row_bytes = shape[-1] // self.block_values * self.block_bytes
        self.nbytes = self.row_bytes * int(np.prod(shape[:-1], dtype=np.int64))


class GGUFFile:
    """Header, metadata and tensor directory of a GGUF (v2 / v3) file; tensor data is memory-mapped."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.data = np.memmap(self.path, np.uint8, "r")
        c = _Cursor(self.data)
        if bytes(self.data[:4]) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        c.pos = 4
        self.version = c.scalar(4)
        if self.version not in (2, 3):
            raise ValueError(f"{path}: GGUF version {self.version}")
        n_tensors, n_kv = c.scalar(10), c.scalar(10)
        self.kv = {}
        for _ in range(n_kv):
            key = c.string()
            self.kv[key] = c.value(c.scalar(4))
        infos = []
        for _ in range(n_tensors):
            name = c.string()
            dims = [c.scalar(10) for _ in range(c.scalar(4))]
            type_id, offset = c.scalar(4), c.scalar(10)
            infos.append((name, tuple(reversed(dims)), type_id, offset))
        align = int(self.kv.get("general.alignment", 32))
        self.data_start = -(-c.pos // align) * align
        self.tensors = {n: TensorInfo(n, s, t, o) for n, s, t, o in infos}

    def raw(self, name) -> np.ndarray:
        """The tensor's bytes as uint8 [rows..., row bytes] (a view of the memory map)."""
        info = self.tensors[name]
        start = self.data_start + info.offset
        return self.data[start:start + info.nbytes].reshape(*info.shape[:-1], info.row_bytes)


# ---------------------------------------------------------------- decoders (ggml-quants.c)

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _f16(b: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 2] little-endian binary16 -> fp32 [...]."""
    return b.contiguous().view(torch.float16).squeeze(-1).float()


def _scale_min_k4(scales: torch.Tensor):
    """get_scale_min_k4 for j = 0..7 of the 12 packed bytes [..., 12] -> (sc [..., 8], m [..., 8]) as fp32."""
    q = scales.to(torch.int32)
    sc_lo, m_lo = q[..., 0:4] & 63, q[..., 4:8] & 63
    sc_hi = (q[..., 8:12] & 0xF) | ((q[..., 0:4] >> 6) << 4)
    m_hi = (q[..., 8:12] >> 4) | ((q[..., 4:8] >> 6) << 4)
    return torch.cat((sc_lo, sc_hi), -1).float(), torch.cat((m_lo, m_hi), -1).float()


def _q8_0(b):
    d = _f16(b[..., 0:2])
    q = b[..., 2:34].contiguous().view(torch.int8).float()
    return q * d[..., None]


def _iq4_nl(b):
    lut = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=b.device)
    d = _f16(b[..., 0:2])
    qs = b[..., 2:18].long()
    return torch.cat((lut[qs & 0xF], lut[qs >> 4]), -1) * d[..., None]


def _iq4_xs(b):
    lut = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=b.device)
    d = _f16(b[..., 0:2])
    sh = b[..., 2:4].contiguous().view(torch.int16).squeeze(-1).to(torch.int32) & 0xFFFF
    sl = b[..., 4:8].to(torch.int32)
    ib = torch.arange(8, device=b.device)
    ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh[..., None] >> (2 * ib)) & 3) << 4)
    dl = d[..., None] * (ls - 32).float()  # [..., 8]
    qs = b[..., 8:136].long().reshape(*b.shape[:-1], 8, 16)
    v = torch.cat((lut[qs & 0xF], lut[qs >> 4]), -1)  # [..., 8, 32]
    return (dl[..., None] * v).flatten(-2)


def _q4_k(b):
    d, dmin = _f16(b[..., 0:2]), _f16(b[..., 2:4])
    sc, m = _scale_min_k4(b[..., 4:16])
    qs = b[..., 16:144].to(torch.int32).reshape(*b.shape[:-1], 4, 32)
    q = torch.stack((qs & 0xF, qs >> 4), -2).reshape(*b.shape[:-1], 8, 32).float()  # sub-block j = 2 * chunk + nibble
    d1, m1 = d[..., None] * sc, dmin[..., None] * m
    return (d1[..., None] * q - m1[..., None]).flatten(-2)


def _q5_k(b):
    d, dmin = _f16(b[..., 0:2]), _f16(b[..., 2:4])
    sc, m = _scale_min_k4(b[..., 4:16])
    qh = b[..., 16:48].to(torch.int32)  # [..., 32]
    qs = b[..., 48:176].to(torch.int32).reshape(*b.shape[:-1], 4, 32)
    j = torch.arange(8, device=b.device)
    lo = torch.stack((qs & 0xF, qs >> 4), -2).reshape(*b.shape[:-1], 8, 32)
    hi = ((qh[..., None, :] >> j[:, None]) & 1) << 4  # sub-block j takes bit j of qh
    q = (lo | hi).float()
    d1, m1 = d[..., None] * sc, dmin[..., None] * m
    return (d1[..., None] * q - m1[..., None]).flatten(-2)


def _q6_k(b):
    ql = b[..., 0:128].to(torch.int32).reshape(*b.shape[:-1], 2, 64)
    qh = b[..., 128:192].to(torch.int32).reshape(*b.shape[:-1], 2, 32)
    sc = b[..., 192:208].contiguous().view(torch.int8).float().reshape(*b.shape[:-1], 2, 8)
    d = _f16(b[..., 208:210])
    q1 = (ql[..., 0:32] & 0xF) | (((qh >> 0) & 3) << 4)
    q2 = (ql[..., 32:64] & 0xF) | (((qh >> 2) & 3) << 4)
    q3 = (ql[..., 0:32] >> 4) | (((qh >> 4) & 3) << 4)
    q4 = (ql[..., 32:64] >> 4) | (((qh >> 6) & 3) << 4)
    q = (torch.stack((q1, q2, q3, q4), -2) - 32).float()  # [..., 2, 4, 32]
    # scale index within the half: is + 2 * k with is = l // 16
    s = sc.reshape(*sc.shape[:-1], 4, 2)  # [..., 2, 4 (k), 2 (l // 16)]
    s = s.repeat_interleave(16, -1)  # [..., 2, 4, 32]
    return (d[..., None, None, None] * s * q).flatten(-3)


def _q3_k(b):
    hm = b[..., 0:32].to(torch.int32)
    qs = b[..., 32:96].to(torch.int32).reshape(*b.shape[:-1], 2, 32)
    a = b[..., 96:108].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF  # aux[0..2]
    d = _f16(b[..., 108:110])
    k1, k2 = 0x03030303, 0x0F0F0F0F
    a0, a1, tmp = a[..., 0], a[..., 1], a[..., 2]
    aux = torch.stack(((a0 & k2) | (((tmp >> 0) & k1) << 4), (a1 & k2) | (((tmp >> 2) & k1) << 4),
                       ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4), ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4)), -1)
    sc = ((aux[..., None] >> (8 * torch.arange(4, device=b.device))) & 0xFF).flatten(-2)  # 16 bytes (int8 in C)
    sc = torch.where(sc > 127, sc - 256, sc).float() - 32  # [..., 16]
    out = []
    m = 0
    for n in range(2):
        for j in range(4):
            shift = 2 * j
            for half in range(2):
                l = slice(16 * half, 16 * half + 16)
                low = (qs[..., n, l] >> shift) & 3
                high = torch.where((hm[..., l] >> m) & 1 != 0, 0, 4)
                out.append(sc[..., len(out), None] * (low - high).float())
            m += 1
    return d[..., None] * torch.cat(out, -1)


def _q4_0(b):
    d = _f16(b[..., 0:2])
    qs = b[..., 2:18].to(torch.int32)
    return (torch.cat((qs & 0xF, qs >> 4), -1) - 8).float() * d[..., None]


def _q4_1(b):
    d, m = _f16(b[..., 0:2]), _f16(b[..., 2:4])
    qs = b[..., 4:20].to(torch.int32)
    return torch.cat((qs & 0xF, qs >> 4), -1).float() * d[..., None] + m[..., None]


def _q2_k(b):
    sc = b[..., 0:16].to(torch.int32)
    qs = b[..., 16:80].to(torch.int32)
    d, dmin = _f16(b[..., 80:82]), _f16(b[..., 82:84])
    out = []
    for n in range(2):
        for j in range(4):
            for half in range(2):
                s = sc[..., len(out)]
                q = (qs[..., 32 * n + 16 * half:32 * n + 16 * half + 16] >> (2 * j)) & 3
                out.append((d * (s & 0xF))[..., None] * q.float() - (dmin * (s >> 4))[..., None])
    return torch.cat(out, -1)


_GRID_CACHE = {}


def _grid(name, device):
    """A codebook of ggml_grids as values [entries][8] (64-bit entries; iq1s: grid - 1 in -1..1) or [entries][4]."""
    key = (name, str(device))
    if key not in _GRID_CACHE:
        from . import ggml_grids
        v = getattr(ggml_grids, name.upper())
        if name == "iq1s_grid_gpu":
            a = np.array(v, dtype="<u4")
            g = np.stack([(a >> (4 * k)) & 0xF for k in (0, 2, 4, 6, 1, 3, 5, 7)], -1).astype(np.int64) - 1
        else:
            a = np.array(v, dtype="<u8" if name.startswith("iq2") else "<u4")
            g = a.view(np.uint8).reshape(len(v), -1).astype(np.int64)
        _GRID_CACHE[key] = torch.from_numpy(g).float().to(device)
    return _GRID_CACHE[key]


def _signs(s, n=8):
    """Sign bytes [...] -> +-1 [..., n] (bit j: value j negative)."""
    j = torch.arange(n, device=s.device)
    return 1.0 - 2.0 * ((s[..., None] >> j) & 1).float()


def _ksigns(s7):
    """ggml's ksigns_iq2xs: 7 sign bits and their parity as the eighth."""
    par = torch.zeros_like(s7)
    for k in range(7):
        par ^= (s7 >> k) & 1
    return s7 | (par << 7)


def _u16(b):
    return b.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _u32(b):
    return b.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def _iq2_xxs(b):
    grid = _grid("iq2xxs_grid", b.device)
    d = _f16(b[..., 0:2])
    q = _u32(b[..., 2:66])  # [..., 16]
    out = []
    for ib in range(8):
        a0, a1 = q[..., 2 * ib], q[..., 2 * ib + 1]
        db = d * (0.5 + (a1 >> 28).float()) * 0.25
        for l in range(4):
            g = grid[(a0 >> (8 * l)) & 0xFF]  # [..., 8]
            out.append(db[..., None] * g * _signs(_ksigns((a1 >> (7 * l)) & 127)))
    return torch.cat(out, -1)


def _iq2_xs(b):
    grid = _grid("iq2xs_grid", b.device)
    d = _f16(b[..., 0:2])
    q = _u16(b[..., 2:66])  # [..., 32]
    sc = b[..., 66:74].to(torch.int32)
    out = []
    for ib in range(8):
        for l in range(4):
            v = q[..., 4 * ib + l]
            db = d * (0.5 + ((sc[..., ib] >> (4 * (l // 2))) & 0xF).float()) * 0.25
            out.append(db[..., None] * grid[(v & 511).long()] * _signs(_ksigns(v >> 9)))
    return torch.cat(out, -1)


def _iq2_s(b):
    grid = _grid("iq2s_grid", b.device)
    d = _f16(b[..., 0:2])
    qs, sg = b[..., 2:34].to(torch.int32), b[..., 34:66].to(torch.int32)
    qh, sc = b[..., 66:74].to(torch.int32), b[..., 74:82].to(torch.int32)
    out = []
    for ib in range(8):
        for l in range(4):
            idx = qs[..., 4 * ib + l] | ((qh[..., ib] << (8 - 2 * l)) & 0x300)
            db = d * (0.5 + ((sc[..., ib] >> (4 * (l // 2))) & 0xF).float()) * 0.25
            out.append(db[..., None] * grid[idx.long()] * _signs(sg[..., 4 * ib + l]))
    return torch.cat(out, -1)


def _iq3_xxs(b):
    grid = _grid("iq3xxs_grid", b.device)
    d = _f16(b[..., 0:2])
    qs = b[..., 2:66].long()
    aux = _u32(b[..., 66:98])  # [..., 8]
    out = []
    for ib in range(8):
        a = aux[..., ib]
        db = d * (0.5 + (a >> 28).float()) * 0.5
        for l in range(4):
            g = torch.cat((grid[qs[..., 8 * ib + 2 * l]], grid[qs[..., 8 * ib + 2 * l + 1]]), -1)
            out.append(db[..., None] * g * _signs(_ksigns((a >> (7 * l)) & 127)))
    return torch.cat(out, -1)


def _iq3_s(b):
    grid = _grid("iq3s_grid", b.device)
    d = _f16(b[..., 0:2])
    qs, qh = b[..., 2:66].to(torch.int32), b[..., 66:74].to(torch.int32)
    sg, sc = b[..., 74:106].to(torch.int32), b[..., 106:110].to(torch.int32)
    out = []
    for ib in range(8):
        db = d * (1 + 2 * ((sc[..., ib // 2] >> (4 * (ib % 2))) & 0xF)).float()
        for l in range(4):
            i1 = qs[..., 8 * ib + 2 * l] | ((qh[..., ib] << (8 - 2 * l)) & 256)
            i2 = qs[..., 8 * ib + 2 * l + 1] | ((qh[..., ib] << (7 - 2 * l)) & 256)
            g = torch.cat((grid[i1.long()], grid[i2.long()]), -1)
            out.append(db[..., None] * g * _signs(sg[..., 4 * ib + l]))
    return torch.cat(out, -1)


def _iq1_s(b):
    grid = _grid("iq1s_grid_gpu", b.device)
    d = _f16(b[..., 0:2])
    qs, qh = b[..., 2:34].to(torch.int32), _u16(b[..., 34:50])
    out = []
    for ib in range(8):
        h = qh[..., ib]
        dl = d * (2 * ((h >> 12) & 7) + 1).float()
        delta = torch.where(h & 0x8000 != 0, -0.125, 0.125)
        for l in range(4):
            idx = qs[..., 4 * ib + l] | (((h >> (3 * l)) & 7) << 8)
            out.append(dl[..., None] * (grid[idx.long()] + delta[..., None]))
    return torch.cat(out, -1)


def _iq1_m(b):
    grid = _grid("iq1s_grid_gpu", b.device)
    qs, qh, sc = b[..., 0:32].to(torch.int32), b[..., 32:48].to(torch.int32), _u16(b[..., 48:56])
    bits = (sc[..., 0] >> 12) | ((sc[..., 1] >> 8) & 0xF0) | ((sc[..., 2] >> 4) & 0xF00) | (sc[..., 3] & 0xF000)
    d = bits.to(torch.int16).view(torch.float16).float()
    out = []
    for ib in range(8):
        s = sc[..., ib // 2]
        dl = [d * (2 * ((s >> (6 * (ib % 2) + 3 * h)) & 7) + 1).float() for h in range(2)]
        for l in range(4):
            hb = qh[..., 2 * ib + l // 2]
            idx = qs[..., 4 * ib + l] | ((hb << (8 if l % 2 == 0 else 4)) & 0x700)
            delta = torch.where(hb & (0x08 if l % 2 == 0 else 0x80) != 0, -0.125, 0.125)
            out.append(dl[l // 2][..., None] * (grid[idx.long()] + delta[..., None]))
    return torch.cat(out, -1)


_DECODERS = {"Q8_0": _q8_0, "IQ4_NL": _iq4_nl, "IQ4_XS": _iq4_xs, "Q4_K": _q4_k, "Q5_K": _q5_k, "Q6_K": _q6_k,
             "Q3_K": _q3_k, "Q4_0": _q4_0, "Q4_1": _q4_1, "Q2_K": _q2_k, "IQ2_XXS": _iq2_xxs, "IQ2_XS": _iq2_xs,
             "IQ2_S": _iq2_s, "IQ3_XXS": _iq3_xxs, "IQ3_S": _iq3_s, "IQ1_S": _iq1_s, "IQ1_M": _iq1_m}


def dequantize(raw: torch.Tensor, type_name: str) -> torch.Tensor:
    """uint8 [rows, row bytes] of one ggml type -> fp32 [rows, columns]."""
    rows = raw.shape[0]
    if type_name == "F32":
        return raw.contiguous().view(torch.float32).reshape(rows, -1)
    if type_name == "F16":
        return raw.contiguous().view(torch.float16).reshape(rows, -1).float()
    if type_name == "BF16":
        return raw.contiguous().view(torch.bfloat16).reshape(rows, -1).float()
    _, n, nb = GGML_TYPES[TYPE_IDS[type_name]]
    blocks = raw.reshape(rows, -1, nb)
    return _DECODERS[type_name](blocks).reshape(rows, -1)


# ---------------------------------------------------------------- the Qwen3.5 layout

def tiled_to_grouped(v_heads=48, k_heads=16) -> torch.Tensor:
    """perm[g] = the tiled position of grouped value head g (grouped g = key * per_key + j, tiled j * k_heads + key)."""
    heads = torch.arange(v_heads)
    per_key = v_heads // k_heads
    return (heads % per_key) * k_heads + heads // per_key


def untile_rows(t: torch.Tensor, head_dim: int, v_heads=48, k_heads=16) -> torch.Tensor:
    """Rows (axis 0) of value-head blocks of `head_dim` from the tiled order to the grouped one."""
    perm = tiled_to_grouped(v_heads, k_heads).to(t.device)
    return t.reshape(v_heads, head_dim, *t.shape[1:])[perm].reshape(t.shape)


class GGUFCheckpoint:
    """A GGUF presented as the HF checkpoint (Checkpoint's interface: get, linear, bf16_weight, config).

    `config_dir` gives config.json (the GGUF's text tower must match it; the HF config also describes vision,
    which this reader does not load)."""

    LM = "model.language_model"
    gdn_ab_quantized = True  # in_proj_a / b go through linear() when they are blocks (model.gdn_layer)

    def __init__(self, path, config_dir):
        self.path = pathlib.Path(path)
        self.gguf = GGUFFile(self.path)
        self.config = json.loads((pathlib.Path(config_dir) / "config.json").read_text())
        t = self.config.get("text_config", self.config)
        self.k_heads, self.v_heads = t["linear_num_key_heads"], t["linear_num_value_heads"]
        self.k_dim, self.v_dim = t["linear_key_head_dim"], t["linear_value_head_dim"]
        arch = self.gguf.kv.get("general.architecture")
        if arch != "qwen35" or self.gguf.kv.get("qwen35.embedding_length") != t["hidden_size"]:
            raise ValueError(f"{path}: architecture {arch!r} is not the Qwen3.8-27B text tower")
        self.names = self._name_map(t)

    def _name_map(self, t):
        """HF name -> (GGUF tensor, transform). Transforms take the decoded fp32 tensor in HF shape."""
        lm, m = self.LM, {}
        kd = self.k_heads * self.k_dim

        def norm1(x):  # stored 1 + w
            return x - 1.0

        m[f"{lm}.embed_tokens.weight"] = ("token_embd.weight", None)
        m["lm_head.weight"] = ("output.weight", None)
        m[f"{lm}.norm.weight"] = ("output_norm.weight", norm1)
        for i, kind in enumerate(t["layer_types"]):
            g, p = f"blk.{i}.", f"{lm}.layers.{i}."
            m[p + "input_layernorm.weight"] = (g + "attn_norm.weight", norm1)
            m[p + "post_attention_layernorm.weight"] = (g + "post_attention_norm.weight", norm1)
            for hf, gg in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
                m[p + f"mlp.{hf}.weight"] = (g + gg + ".weight", None)
            if kind == "full_attention":
                a = p + "self_attn."
                for hf, gg in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                    m[a + hf + ".weight"] = (g + gg + ".weight", None)
                m[a + "q_norm.weight"] = (g + "attn_q_norm.weight", norm1)
                m[a + "k_norm.weight"] = (g + "attn_k_norm.weight", norm1)
                continue
            a = p + "linear_attn."
            vh, vd = self.v_heads, self.v_dim

            def qkv(x, kd=kd):
                return torch.cat((x[:2 * kd], untile_rows(x[2 * kd:], vd, vh, self.k_heads)))

            m[a + "in_proj_qkv.weight"] = (g + "attn_qkv.weight", qkv)
            m[a + "in_proj_z.weight"] = (g + "attn_gate.weight", lambda x: untile_rows(x, vd, vh, self.k_heads))
            m[a + "in_proj_a.weight"] = (g + "ssm_alpha.weight", lambda x: untile_rows(x, 1, vh, self.k_heads))
            m[a + "in_proj_b.weight"] = (g + "ssm_beta.weight", lambda x: untile_rows(x, 1, vh, self.k_heads))
            m[a + "A_log"] = (g + "ssm_a", lambda x: torch.log(-untile_rows(x, 1, vh, self.k_heads)))
            m[a + "dt_bias"] = (g + "ssm_dt.bias", lambda x: untile_rows(x, 1, vh, self.k_heads))
            m[a + "conv1d.weight"] = (g + "ssm_conv1d.weight", lambda x: qkv(x)[:, None, :])
            m[a + "norm.weight"] = (g + "ssm_norm.weight", None)

            def out(x):  # input columns: tiled -> grouped
                return untile_rows(x.T.contiguous(), vd, vh, self.k_heads).T.contiguous()

            m[a + "out_proj.weight"] = (g + "ssm_out.weight", out)
        return m

    def __contains__(self, name):
        return name in self.names

    def tensor_type(self, name) -> str:
        return self.gguf.tensors[self.names[name][0]].type_name

    def get(self, name, device="cpu") -> torch.Tensor:
        """The tensor in HF layout, fp32 (decoded on `device`)."""
        src, fn = self.names[name]
        info = self.gguf.tensors[src]
        raw = torch.from_numpy(np.ascontiguousarray(self.gguf.raw(src).reshape(-1, info.row_bytes))).to(device)
        x = dequantize(raw, info.type_name).reshape(info.shape)
        return fn(x) if fn is not None else x

    def embed_rows(self, ids: torch.Tensor, device="cpu") -> torch.Tensor:
        """Rows of the token table, decoded (llama.cpp get_rows), without decoding the whole table."""
        info = self.gguf.tensors["token_embd.weight"]
        rows = self.gguf.raw("token_embd.weight")[ids.cpu().numpy()]
        return dequantize(torch.from_numpy(np.ascontiguousarray(rows)).to(device), info.type_name)

    def linear(self, prefix, device="cpu", dtype=torch.float32, act_quant=True) -> QLinear:
        name = f"{prefix}.weight"
        kind = self.tensor_type(name)
        w = self.get(name, device).to(dtype)
        if kind in ("F32", "F16", "BF16"):
            return QLinear("bf16", w)
        return QLinear("q8_1", w, None, act_quant)

    def bf16_weight(self, prefix, device="cpu") -> torch.Tensor:
        """`<prefix>.weight` decoded and rounded to BF16."""
        return self.get(f"{prefix}.weight", device).bfloat16()

"""Reference forward pass of Qwen4-35B-A3B (text) from a GGUF, for correctness tests and golden data.

Plain PyTorch, fp32, written for clarity rather than speed; tensors are decoded from the GGUF as each layer
runs (only the routed experts a call uses are decoded). The computation follows the GGUF layout and
llama.cpp's graph (src/models/qwen4exp.cpp), which is also what transformers' qwen4_moe computes:

- the residual is 4 hyper-connection streams of 2048 ([T, 4, 2048]); each sub-layer reads their gated mean
  and adds its output back to every stream with its own weight 2*sigmoid(inject);
- norm weights are used as stored (the converter folded Qwen's 1 + w);
- GDN value heads are in the GGUF's tiled order: value head h reads key head h % k_heads;
- block-quantized weights take q8_1 activations (llama.cpp's MMQ / MMVQ), F32 / F16 / BF16 weights fp32 ones.
"""

from dataclasses import dataclass, field
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

from qwen27b.gguf import GGUFFile, dequantize
from qwen27b.model import gated_delta_chunked, gated_delta_recurrent, l2norm
from qwen27b.quant import quant_act_q8_1

from .ngram import ngram_rows

ARCH = "qwen4exp"
# The GGUF measured in PM-5 (repo, revision, model file, n-gram table file).
GGUF_Q4KXL = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c",
              "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
              "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")


def default_checkpoint() -> "Checkpoint":
    from qwen27b.paths import gguf_file
    repo, rev, model, table = GGUF_Q4KXL
    return Checkpoint(gguf_file(repo, rev, model), gguf_file(repo, rev, table))


@dataclass
class Config:
    hidden: int
    n_layers: int
    recurrent: list
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    eps: float
    k_heads: int
    v_heads: int
    k_dim: int
    conv_k: int
    n_experts: int
    n_experts_used: int
    hc: int
    hc_rank: int
    idx_heads: int
    idx_dim: int
    idx_top_k: int
    group: int  # QSA compress ratio: indexer keys are pooled over groups of this many tokens
    ple_layers: list
    ple_heads_per_ngram: int
    ple_conv_k: int
    ple_dil: int  # the PLE conv's dilation (= ngram_size)
    ple_eos: int
    ple_multipliers: list
    ple_offsets: list
    ple_vocab: list
    ple_head_dim: int

    @classmethod
    def from_gguf(cls, kv: dict) -> "Config":
        a = lambda k: kv[f"{ARCH}.{k}"]  # noqa: E731
        n = int(a("block_count")) - int(kv.get(f"{ARCH}.nextn_predict_layers", 0))
        ratios = [int(r) for r in a("attention.compress_ratios")[:n]]
        return cls(
            hidden=int(a("embedding_length")), n_layers=n, recurrent=[bool(x) for x in a("attention.recurrent_layers")[:n]],
            n_heads=int(a("attention.head_count")), n_kv_heads=int(a("attention.head_count_kv")),
            head_dim=int(a("attention.key_length")), rotary_dim=int(a("rope.dimension_count")),
            rope_theta=float(a("rope.freq_base")), eps=float(a("attention.layer_norm_rms_epsilon")),
            k_heads=int(a("ssm.group_count")), v_heads=int(a("ssm.time_step_rank")), k_dim=int(a("ssm.state_size")),
            conv_k=int(a("ssm.conv_kernel")), n_experts=int(a("expert_count")), n_experts_used=int(a("expert_used_count")),
            hc=int(a("hyper_connection.count")), hc_rank=int(a("hyper_connection.low_rank")),
            idx_heads=int(a("attention.indexer.head_count")), idx_dim=int(a("attention.indexer.key_length")),
            idx_top_k=int(a("attention.indexer.top_k")), group=max(ratios),
            ple_layers=[int(x) for x in a("ple.layers")], ple_heads_per_ngram=int(a("ple.heads_per_ngram")),
            ple_conv_k=int(a("ple.conv_kernel")), ple_dil=int(a("ple.ngram_size")), ple_eos=int(a("ple.eos_token_id")),
            ple_multipliers=[int(x) for x in a("ple.layer_multipliers")], ple_offsets=[int(x) for x in a("ple.head_offsets")],
            ple_vocab=[int(x) for x in a("ple.head_vocab_sizes")], ple_head_dim=int(a("embedding_length_per_layer_input")),
        )


class Checkpoint:
    """The model GGUF plus the n-gram table's GGUF (unsloth ships `per_layer_token_embd` as a second file)."""

    def __init__(self, path, table_path=None):
        self.files = [GGUFFile(path)] + ([GGUFFile(table_path)] if table_path else [])
        kv = self.files[0].kv
        if kv.get("general.architecture") != ARCH:
            raise ValueError(f"{path}: architecture {kv.get('general.architecture')!r} is not {ARCH}")
        self.config = Config.from_gguf(kv)
        self.where = {n: f for f in self.files for n in f.tensors}

    def __contains__(self, name):
        return name in self.where

    def type_name(self, name):
        return self.where[name].tensors[name].type_name

    def _decode(self, raw, info, device):
        raw = torch.from_numpy(np.array(raw.reshape(-1, info.row_bytes))).to(device)  # a copy: the map is read-only
        return dequantize(raw, info.type_name)

    def get(self, name, device="cpu") -> torch.Tensor:
        """The tensor in GGUF shape (rows = output features), fp32."""
        f = self.where[name]
        info = f.tensors[name]
        return self._decode(f.raw(name), info, device).reshape(info.shape)

    def rows(self, name, ids, device="cpu") -> torch.Tensor:
        """Rows `ids` of a 2-D table (get_rows), decoded without decoding the table."""
        f = self.where[name]
        info = f.tensors[name]
        return self._decode(f.raw(name)[np.asarray(ids)], info, device)

    def expert(self, name, e, device="cpu") -> torch.Tensor:
        """Expert e of a 3-D [experts, out, in] tensor, fp32 [out, in]."""
        f = self.where[name]
        info = f.tensors[name]
        return self._decode(f.raw(name)[e], info, device).reshape(info.shape[1:])


# ---------------------------------------------------------------- building blocks


def rms(x, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def rope_cos_sin(positions, rotary_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    f = positions.to(device=device, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat((f, f), -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x [T, H, D]: half-split rotation of the first rotary_dim dims (text positions: IMRoPE = NeoX)."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    x1, x2 = xr[..., :r // 2], xr[..., r // 2:]
    out = xr * cos[:, None] + torch.cat((-x2, x1), -1) * sin[:, None]
    return torch.cat((out, xp), -1)


def select_cells(score, counts, L, group, budget):
    """QSA selection. score [T, n_groups] (indexer scores of the pooled groups, n_groups = L // group), counts [T]
    (cells visible to each token, its own included). Only complete groups (index < counts // group) compete; the
    top budget // group of them by score are kept, plus the token's incomplete group (at most group - 1 cells,
    outside the budget). Returns the kept cells, bool [T, L]."""
    T, n_groups = score.shape
    complete = counts // group
    keep = torch.zeros(T, L, dtype=torch.bool, device=score.device)
    if n_groups:
        score = score.masked_fill(torch.arange(n_groups, device=score.device)[None] >= complete[:, None], float("-inf"))
        top_v, top_i = score.topk(min(budget // group, n_groups), -1)
        sel = torch.zeros(T, n_groups, dtype=torch.bool, device=score.device)
        sel.scatter_(1, top_i, top_v > float("-inf"))
        keep[:, :n_groups * group] = sel.repeat_interleave(group, 1)
    cells = torch.arange(L, device=score.device)[None]
    return keep | ((cells >= complete[:, None] * group) & (cells < counts[:, None]))


@dataclass
class SeqState:
    """What a sequence carries between forward calls."""

    pos: int = 0
    tokens: list = field(default_factory=list)  # the last ngram_size - 1 tokens (PLE predecessors)
    kv: dict = field(default_factory=dict)  # QSA layer -> (K [L, Hkv, D], V [L, Hkv, D])
    idx_k: dict = field(default_factory=dict)  # QSA layer -> raw indexer keys [L, idx_dim]
    conv: dict = field(default_factory=dict)  # GDN layer -> [conv_dim, conv_k - 1]
    ssm: dict = field(default_factory=dict)  # GDN layer -> [Hv, dk, dv]
    ple_conv: dict = field(default_factory=dict)  # PLE layer -> [hc*hidden, (conv_k - 1) * dil]


class Qwen4Reference:
    def __init__(self, ckpt: Checkpoint, device="cpu", act_quant=True, kv_dtype="f16", gdn="chunked"):
        self.ckpt, self.cfg = ckpt, ckpt.config
        self.device = torch.device(device)
        self.act_quant = act_quant
        self.kv_dtype = kv_dtype  # "f16" (llama.cpp -ctk f16 -ctv f16) | "bf16" | "fp32"
        self.gdn = gdn  # "chunked" | "recurrent"
        self.attn_block = 512
        self.dense = False  # attend every cell (ignore the QSA selection): a check of how much it matters

    # --- weights ---------------------------------------------------------
    def w(self, name):
        return self.ckpt.get(name, self.device)

    def _act(self, name, x):
        if self.act_quant and self.ckpt.type_name(name) not in ("F32", "F16", "BF16"):
            return quant_act_q8_1(x)
        return x.float()

    def mm(self, name, x):
        """x [..., in] @ W^T with the activation rounding the weight's kind takes in llama.cpp."""
        return self._act(name, x) @ self.w(name).T

    def _store(self, t):
        return t.to({"f16": torch.float16, "bf16": torch.bfloat16}.get(self.kv_dtype, torch.float32)).float()

    # --- hyper-connections ----------------------------------------------
    def hc_mix(self, h, pre):
        """h [T, hc, n]: (the sub-layer input [T, n], the scatter logits [T, hc] or None)."""
        T, hc, n = h.shape
        xn = (rms(h, self.cfg.eps) * self.w(f"{pre}_norm.weight").view(hc, n)).reshape(T, hc * n)
        inject = None
        if f"{pre}_down_inject.weight" in self.ckpt:
            lo = self.mm(f"{pre}_down_inject.weight", xn) / hc
            lo, inject = lo[:, :self.cfg.hc_rank], lo[:, self.cfg.hc_rank:]
        else:
            lo = self.mm(f"{pre}_down.weight", xn) / hc
        gate = self.mm(f"{pre}_up.weight", F.silu(lo))
        mixed = (xn * torch.sigmoid(gate)).view(T, hc, n).mean(1)
        return mixed, inject

    @staticmethod
    def hc_combine(h, y, inject):
        return h + (2.0 * torch.sigmoid(inject))[:, :, None] * y[:, None, :]

    # --- PLE -------------------------------------------------------------
    def ple(self, i, h, ids, st):
        cfg, p = self.cfg, f"blk.{i}."
        T, hc, n = h.shape
        rows = ngram_rows(ids, st.tokens, cfg.ple_multipliers, cfg.ple_offsets, cfg.ple_vocab,
                          cfg.ple_heads_per_ngram, cfg.ple_eos)  # [T, heads]
        emb = self.ckpt.rows("per_layer_token_embd.weight", rows.reshape(-1).numpy(), self.device)
        emb = emb.view(T, -1)  # heads slowest: [T, heads * head_dim]
        key = self.mm(p + "ple_key.weight", emb).view(T, hc, n)
        value = self.mm(p + "ple_value.weight", emb)  # [T, n]
        key = rms(key, cfg.eps) * self.w(p + "ple_norm_key.weight").view(hc, n)
        query = rms(h, cfg.eps) * self.w(p + "ple_norm_query.weight").view(hc, n)
        s = (key * query).sum(-1) / n ** 0.5  # [T, hc]
        gate = torch.sigmoid(torch.sign(s) * s.abs().clamp_min(1e-6).sqrt())
        gated = value[:, None, :] * gate[:, :, None]  # [T, hc, n]
        normed = (rms(gated, cfg.eps) * self.w(p + "ple_norm_conv.weight").view(hc, n)).reshape(T, hc * n)

        # depthwise causal conv dilated by the n-gram size: out[t] = sum_k w[k] * x[t - (K-1-k)*dil]
        K, dil = cfg.ple_conv_k, cfg.ple_dil
        hist = (K - 1) * dil
        prev = st.ple_conv.get(i, torch.zeros(hc * n, hist, device=self.device))
        seq = torch.cat((prev, normed.T), -1)  # [C, hist + T]
        wc = self.w(p + "ple_conv1d.weight").view(hc * n, K)
        out = F.conv1d(seq[None], wc[:, None, :], dilation=dil, groups=hc * n)[0].T  # [T, C]
        st.ple_conv[i] = seq[:, -hist:].clone()
        return h + gated + F.silu(out).view(T, hc, n)

    # --- token mixers ----------------------------------------------------
    def gdn_layer(self, i, x, st):
        cfg, p = self.cfg, f"blk.{i}."
        T = x.shape[0]
        Hk, Hv, dk = cfg.k_heads, cfg.v_heads, cfg.k_dim
        kd, vd = Hk * dk, Hv * dk
        qkvz = self.mm(p + "attn_qkv_gate.weight", x)
        qkv, z = qkvz[:, :2 * kd + vd], qkvz[:, 2 * kd + vd:].view(T, Hv, dk)
        ba = self.mm(p + "ssm_beta_alpha.weight", x)
        beta, alpha = torch.sigmoid(ba[:, :Hv]), ba[:, Hv:]
        g = F.softplus(alpha + self.w(p + "ssm_dt.bias")) * self.w(p + "ssm_a")  # ssm_a = -exp(A_log)

        prev = st.conv.get(i, torch.zeros(2 * kd + vd, cfg.conv_k - 1, device=self.device))
        seq = torch.cat((prev, qkv.T), -1)
        wc = self.w(p + "ssm_conv1d.weight")  # [conv_dim, conv_k]
        conv = F.silu(F.conv1d(seq[None], wc[:, None, :], groups=2 * kd + vd)[0]).T
        st.conv[i] = seq[:, -(cfg.conv_k - 1):].clone()

        q, k, v = conv.split([kd, kd, vd], -1)
        rep = Hv // Hk  # tiled order: value head h reads key head h % Hk
        q = l2norm(q.reshape(T, Hk, dk), cfg.eps).repeat(1, rep, 1) * dk ** -0.5
        k = l2norm(k.reshape(T, Hk, dk), cfg.eps).repeat(1, rep, 1)
        v = v.reshape(T, Hv, dk)
        S0 = st.ssm.get(i, torch.zeros(Hv, dk, dk, device=self.device))
        rule = gated_delta_chunked if self.gdn == "chunked" else gated_delta_recurrent
        o, st.ssm[i] = rule(q, k, v, g, beta, S0)
        o = rms(o, cfg.eps) * self.w(p + "ssm_norm.weight") * torch.sigmoid(z)  # sigmoid, not silu (Qwen3.5)
        return self.mm(p + "ssm_out.weight", o.reshape(T, vd))

    def qsa_select(self, i, x, st, cos, sin, L, T):
        """Boolean [T, L] of the cells each new token attends: the top idx_top_k / group complete groups by
        the indexer score, plus the token's incomplete group (at most group - 1 cells, outside the budget)."""
        cfg, p = self.cfg, f"blk.{i}."
        G, D = cfg.group, cfg.idx_dim
        k_raw = self.mm(p + "indexer.k_proj.weight", x)  # [T, D]: no norm, no rope per token
        k_all = torch.cat((st.idx_k[i], k_raw)) if i in st.idx_k else k_raw
        st.idx_k[i] = k_all
        n_groups = L // G
        if n_groups == 0:
            pooled = torch.zeros(0, D, device=self.device)
        else:
            pooled = k_all[:n_groups * G].view(n_groups, G, D).mean(1)
            pooled = rms(pooled, cfg.eps) * self.w(p + "indexer.k_norm.weight")
            gc, gs = rope_cos_sin(torch.arange(n_groups) * G, cfg.rotary_dim, cfg.rope_theta, self.device)
            pooled = apply_rope(pooled[:, None], gc, gs)[:, 0]  # rotated to each group's first member
        q = self.mm(p + "indexer.q_proj.weight", x).view(T, cfg.idx_heads, D)
        q = apply_rope(rms(q, cfg.eps) * self.w(p + "indexer.q_norm.weight"), cos, sin)

        counts = torch.arange(L - T, L, device=self.device) + 1  # tokens visible to each new token
        keep = torch.zeros(T, L, dtype=torch.bool, device=self.device)
        for s in range(0, T, self.attn_block):
            e = min(s + self.attn_block, T)
            score = torch.relu(torch.einsum("thd,gd->thg", q[s:e], pooled)).sum(1) / D ** 0.5  # [t, groups]
            keep[s:e] = select_cells(score, counts[s:e], L, G, cfg.idx_top_k)
        return keep

    def qsa_layer(self, i, x, st, cos, sin):
        cfg, p = self.cfg, f"blk.{i}."
        T, H, Hkv, D = x.shape[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        L = (st.kv[i][0].shape[0] if i in st.kv else 0) + T
        keep = self.qsa_select(i, x, st, cos, sin, L, T)
        if self.dense:
            keep = torch.arange(L, device=self.device)[None] <= torch.arange(L - T, L, device=self.device)[:, None]

        qg = self.mm(p + "attn_q.weight", x).view(T, H, 2 * D)  # [q | gate] per head
        q, gate = qg[..., :D], qg[..., D:].reshape(T, H * D)
        q = apply_rope(rms(q, cfg.eps) * self.w(p + "attn_q_norm.weight"), cos, sin)
        k = self.mm(p + "attn_k.weight", x).view(T, Hkv, D)
        k = apply_rope(rms(k, cfg.eps) * self.w(p + "attn_k_norm.weight"), cos, sin)
        v = self.mm(p + "attn_v.weight", x).view(T, Hkv, D)
        k, v = self._store(k), self._store(v)
        if i in st.kv:
            k, v = torch.cat((st.kv[i][0], k)), torch.cat((st.kv[i][1], v))
        st.kv[i] = (k, v)

        rep = H // Hkv
        kf, vf = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        o = torch.empty(T, H, D, device=self.device)
        for s in range(0, T, self.attn_block):
            e = min(s + self.attn_block, T)
            sc = torch.einsum("thd,lhd->htl", q[s:e], kf) * D ** -0.5
            sc = sc.masked_fill(~keep[s:e][None], float("-inf"))
            o[s:e] = torch.einsum("htl,lhd->thd", sc.softmax(-1), vf)
        o = o.reshape(T, H * D) * torch.sigmoid(gate)
        return self.mm(p + "attn_output.weight", o)

    # --- MoE -------------------------------------------------------------
    def moe(self, i, x):
        cfg, p = self.cfg, f"blk.{i}."
        T = x.shape[0]
        probs = (x.float() @ self.w(p + "ffn_gate_inp.weight").T).softmax(-1)  # router: F32 weights
        w_top, e_top = probs.topk(cfg.n_experts_used, -1)
        w_top = w_top / w_top.sum(-1, keepdim=True)
        out = torch.zeros(T, cfg.hidden, device=self.device)
        xa_gu = self._act(p + "ffn_gate_exps.weight", x)
        for e in e_top.unique().tolist():
            tok, slot = (e_top == e).nonzero(as_tuple=True)
            xe = xa_gu[tok]
            gate = xe @ self.ckpt.expert(p + "ffn_gate_exps.weight", e, self.device).T
            up = xe @ self.ckpt.expert(p + "ffn_up_exps.weight", e, self.device).T
            hmid = F.silu(gate) * up
            y = self._act(p + "ffn_down_exps.weight", hmid) @ self.ckpt.expert(p + "ffn_down_exps.weight", e, self.device).T
            out.index_add_(0, tok, y * w_top[tok, slot][:, None])
        sh = self.mm(p + "ffn_down_shexp.weight",
                     F.silu(self.mm(p + "ffn_gate_shexp.weight", x)) * self.mm(p + "ffn_up_shexp.weight", x))
        sg = torch.sigmoid(x.float() @ self.w(p + "ffn_gate_inp_shexp.weight")[:, None])  # [T, 1]
        return out + sh * sg

    # --- whole model -----------------------------------------------------
    def forward(self, ids, st: SeqState, all_logits=False, return_hidden=False):
        """Run `ids` [T] after the tokens in `st`; logits [T or 1, vocab] (or the mixed hidden [T or 1, n])."""
        cfg = self.cfg
        ids = torch.as_tensor(ids, dtype=torch.int64)
        T = ids.shape[0]
        cos, sin = rope_cos_sin(torch.arange(st.pos, st.pos + T), cfg.rotary_dim, cfg.rope_theta, self.device)
        x = self.ckpt.rows("token_embd.weight", ids.numpy(), self.device)
        h = x[:, None, :].repeat(1, cfg.hc, 1)  # [T, hc, n]
        for i in range(cfg.n_layers):
            p = f"blk.{i}."
            if i in cfg.ple_layers:
                h = self.ple(i, h, ids, st)
            a, inj = self.hc_mix(h, p + "hc_attn")
            y = self.gdn_layer(i, a, st) if cfg.recurrent[i] else self.qsa_layer(i, a, st, cos, sin)
            h = self.hc_combine(h, y, inj)
            m, inj = self.hc_mix(h, p + "hc_ffn")
            h = self.hc_combine(h, self.moe(i, m), inj)
        st.pos += T
        st.tokens = (st.tokens + ids.tolist())[-(cfg.ple_dil - 1):]
        out, _ = self.hc_mix(h if all_logits else h[-1:], "output_hc")
        return out if return_hidden else self.lm_head(out)

    def lm_head(self, hidden):
        return self.mm("output.weight", hidden)

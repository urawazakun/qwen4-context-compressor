"""Trainable PyTorch forward of Qwen4-35B-A3B (GGUF arch qwen4exp), with the Loop-V3 style prelude-restart loop and LoRA.

v8.4 Turbo optimizations:
- Pre-fused raw_gu ([256, 2*n_ff, row_bytes]) + CuPy SM70 IQ2_XXS kernel (0.13ms, 0 MB intermediate VRAM)
- Zero-sync Experts.forward + custom _IQ2ExpertsFn autograd (64-row sentinel sink, 1 counts sync, ~1.5 MB/layer saved)
- SM70 HMMA 8-aligned FusedFrozenLinear: HCMix down+inject (260->264), GDN wqkv+wz+wbeta+walpha (12352), sh_gate+sh_up (1024)
- Layer-0 T%8 padding + Packed Varlen cu_seqlens support for B=4 multi-sample packing with zero cross-sample leakage
- non_blocking=True cross-GPU transfers + vectorized PLE cache
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from q4gguf import GGUFModel, dequant_rows
from gdn import chunk_gated_delta_rule


@dataclass
class Q4Config:
    n_embd: int = 2048
    n_layers: int = 40
    hc: int = 4
    hc_lr: int = 256
    n_head: int = 16
    n_head_kv: int = 2
    head_dim: int = 256
    n_rot: int = 64
    rope_base: float = 1e7
    eps: float = 1e-6
    n_expert: int = 256
    n_expert_used: int = 8
    n_ff: int = 512
    ssm_d_conv: int = 4
    ssm_state: int = 128
    ssm_k_heads: int = 16
    ssm_v_heads: int = 32
    attn_interval: int = 4
    ple_layers: list = field(default_factory=lambda: [1])
    ple_ngram: int = 3
    ple_per_gram: int = 8
    ple_head_dim: int = 128
    ple_conv_kernel: int = 4
    ple_eos: int = 248044
    ple_mult: list = field(default_factory=list)
    ple_offsets: list = field(default_factory=list)
    ple_vocab: list = field(default_factory=list)
    expert_weights_scale: float = 1.0
    loop_start: int = 12
    loop_end: int = 28
    loop_passes: int = 1
    loop_gates: list = field(default_factory=lambda: [0.39023, 0.2784])
    gdn_repeat: str = 'tile'

    @classmethod
    def from_gguf(cls, g: GGUFModel, **kw) -> 'Q4Config':
        c = cls(
            n_embd=g.hp('embedding_length'), n_layers=g.hp('block_count') - g.hp('nextn_predict_layers', 0),
            hc=g.hp('hyper_connection.count'), hc_lr=g.hp('hyper_connection.low_rank'),
            n_head=g.hp('attention.head_count'), n_head_kv=g.hp('attention.head_count_kv'),
            head_dim=g.hp('attention.key_length'), n_rot=g.hp('rope.dimension_count'),
            rope_base=g.hp('rope.freq_base'), eps=g.hp('attention.layer_norm_rms_epsilon'),
            n_expert=g.hp('expert_count'), n_expert_used=g.hp('expert_used_count'),
            n_ff=g.hp('expert_feed_forward_length'), ssm_d_conv=g.hp('ssm.conv_kernel'),
            ssm_state=g.hp('ssm.state_size'), ssm_k_heads=g.hp('ssm.group_count'),
            ssm_v_heads=g.hp('ssm.time_step_rank'), attn_interval=g.hp('full_attention_interval'),
            ple_layers=list(g.hp('ple.layers', [])), ple_ngram=g.hp('ple.ngram_size', 3),
            ple_per_gram=g.hp('ple.heads_per_ngram', 8), ple_head_dim=g.hp('embedding_length_per_layer_input', 128),
            ple_conv_kernel=g.hp('ple.conv_kernel', 4), ple_eos=g.hp('ple.eos_token_id', 248044),
            ple_mult=list(g.hp('ple.layer_multipliers', [])), ple_offsets=list(g.hp('ple.head_offsets', [])),
            ple_vocab=list(g.hp('ple.head_vocab_sizes', [])),
            expert_weights_scale=float(g.hp('expert_weights_scale', 1.0) or 1.0),
        )
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    def is_attn(self, l: int) -> bool:
        return l % self.attn_interval == self.attn_interval - 1


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


class LoRA(nn.Module):
    def __init__(self, n_in: int, n_out: int, r: int, scale: float = 1.0, device=None):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, n_in, device=device) * (1.0 / math.sqrt(n_in)))
        self.B = nn.Parameter(torch.zeros(n_out, r, device=device))
        self.scale = scale

    def forward(self, x):
        return (x.to(self.A.dtype) @ self.A.t()) @ self.B.t() * self.scale


class FrozenLinear(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.register_buffer('w', w, persistent=False)
        self.lora: LoRA | None = None

    def forward(self, x):
        y = F.linear(x.to(self.w.dtype), self.w).float()
        if self.lora is not None:
            y = y + self.lora(x.float())
        return y


class FusedFrozenLinear(nn.Module):
    def __init__(self, weights: list[torch.Tensor], pad_out_8: bool = True):
        super().__init__()
        self.splits = [w.shape[0] for w in weights]
        self.valid_out = sum(self.splits)
        w = torch.cat(weights, dim=0)
        if pad_out_8 and (w.shape[0] % 8 != 0):
            pad = (8 - (w.shape[0] % 8)) % 8
            w = F.pad(w, (0, 0, 0, pad))
        self.register_buffer('w', w.contiguous(), persistent=False)

    def forward(self, x: torch.Tensor):
        y = F.linear(x.to(self.w.dtype), self.w).float()
        if y.shape[-1] != self.valid_out:
            y = y[..., :self.valid_out]
        return y.split(self.splits, dim=-1) if len(self.splits) > 1 else y


def _build_expert_chunks(topw_flat, order, used_s, counts_s, starts_s, counts_cpu, T, k, dev):
    max_ord = order.shape[0] - 1
    E_used = len(counts_cpu)
    zero_w = torch.zeros((), dtype=topw_flat.dtype, device=dev)
    sent_w_idx = T * k
    chunks = []
    c0 = 0
    while c0 < E_used:
        m_max = counts_cpu[c0]
        G = 8 if m_max > 48 else (16 if m_max > 16 else 64)
        c1 = min(c0 + G, E_used)
        g_cur = c1 - c0
        u_c = used_s[c0:c1]
        cnt_c = counts_s[c0:c1]
        st_c = starts_s[c0:c1]
        m_pad = ((m_max + 7) // 8) * 8

        pos = torch.arange(m_pad, device=dev).unsqueeze(0)
        valid = pos < cnt_c.unsqueeze(1)
        src_idx = (st_c.unsqueeze(1) + pos).clamp_max(max_ord)
        flat_ord = order[src_idx]
        tok_c = flat_ord // k
        sentinel = T + (torch.arange(g_cur * m_pad, device=dev).reshape(g_cur, m_pad) & 63)
        dst_tok = torch.where(valid, tok_c, sentinel)
        w_c = torch.where(valid, topw_flat[flat_ord], zero_w)
        dst_w = torch.where(valid, flat_ord, torch.full_like(flat_ord, sent_w_idx))
        chunks.append((u_c, tok_c, dst_tok, w_c, dst_w))
        c0 = c1
    return chunks


def _experts_fwd_impl(x_h: torch.Tensor, topw: torch.Tensor, order: torch.Tensor,
                      used_s: torch.Tensor, counts_s: torch.Tensor, starts_s: torch.Tensor,
                      counts_cpu: list[int], experts_mod: 'Experts', T: int, k: int,
                      return_chunks: bool = False):
    dev = x_h.device
    D = x_h.shape[1]
    topw_flat = topw.reshape(-1)
    out_pad = torch.zeros(T + 64, D, dtype=torch.float32, device=dev)
    chunks = _build_expert_chunks(topw_flat, order, used_s, counts_s, starts_s, counts_cpu, T, k, dev)

    for u_c, tok_c, dst_tok, w_c, _ in chunks:
        x_pad = x_h[tok_c]
        wgu = experts_mod.weight_gu(u_c)
        hgu = torch.bmm(x_pad, wgu.transpose(1, 2))
        del x_pad, wgu
        hg, hu = hgu.chunk(2, dim=-1)
        h = F.silu(hg) * hu
        del hgu, hg, hu
        wd = experts_mod.weight_down(u_c)
        y_pad = torch.bmm(h, wd.transpose(1, 2)).float() * w_c.unsqueeze(-1)
        del h, wd
        out_pad.index_add_(0, dst_tok.reshape(-1), y_pad.reshape(-1, D))
    return (out_pad[:T], chunks) if return_chunks else out_pad[:T]


class _IQ2ExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, topi: torch.Tensor, topw: torch.Tensor, experts_mod: 'Experts'):
        T, k = topi.shape
        flat = topi.reshape(-1)
        order = torch.argsort(flat)
        used, counts = torch.unique_consecutive(flat[order], return_counts=True)
        c_starts = torch.cumsum(counts, 0) - counts
        load_ord = torch.argsort(counts, descending=True)
        used_s = used[load_ord]
        counts_s = counts[load_ord]
        starts_s = c_starts[load_ord]
        counts_cpu = counts_s.to(torch.int32).cpu().tolist()
        x_h = x.half()

        out, chunks = _experts_fwd_impl(x_h, topw, order, used_s, counts_s, starts_s, counts_cpu, experts_mod, T, k, return_chunks=True)

        ctx.save_for_backward(x_h)
        ctx.chunks = chunks
        ctx.T = T
        ctx.k = k
        ctx.x_dtype = x.dtype
        ctx.topw_dtype = topw.dtype
        ctx.experts_mod = experts_mod
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_h,) = ctx.saved_tensors
        chunks = ctx.chunks
        T, k = ctx.T, ctx.k
        experts_mod = ctx.experts_mod
        dev = grad_out.device
        D = grad_out.shape[1]

        grad_out_pad = F.pad(grad_out.float(), (0, 0, 0, 64))
        dx_pad_out = torch.zeros(T + 64, D, dtype=torch.float32, device=dev)
        d_topw_flat = torch.zeros(T * k + 1, dtype=torch.float32, device=dev)

        for u_c, tok_c, dst_tok, w_c, dst_w in chunks:
            x_pad = x_h[tok_c]
            wgu = experts_mod.weight_gu(u_c)
            hgu = torch.bmm(x_pad, wgu.transpose(1, 2))
            hg, hu = hgu.chunk(2, dim=-1)
            hg_f = hg.float()
            hu_f = hu.float()
            sig = torch.sigmoid(hg_f)
            silu_g = hg_f * sig
            h = (silu_g * hu_f).half()
            del x_pad, hgu, hg, hu

            wd = experts_mod.weight_down(u_c)
            dy_pad = grad_out_pad[dst_tok]
            y_raw = torch.bmm(h, wd.transpose(1, 2)).float()
            d_w_c = (dy_pad * y_raw).sum(-1)
            d_topw_flat.index_add_(0, dst_w.reshape(-1), d_w_c.reshape(-1))
            del h, y_raw, d_w_c

            dy_w = (dy_pad * w_c.unsqueeze(-1)).half()
            dh = torch.bmm(dy_w, wd).float()
            del dy_w, wd
            dhu = (dh * silu_g).half()
            dhg = (dh * hu_f * (sig * (1.0 + hg_f * (1.0 - sig)))).half()
            del dh, hg_f, hu_f, sig, silu_g
            dhgu = torch.cat([dhg, dhu], dim=-1)
            del dhg, dhu
            dx_c = torch.bmm(dhgu, wgu).float()
            del dhgu, wgu
            dx_pad_out.index_add_(0, dst_tok.reshape(-1), dx_c.reshape(-1, D))

        return dx_pad_out[:T].to(ctx.x_dtype), None, d_topw_flat[:T * k].reshape(T, k).to(ctx.topw_dtype), None


class Experts(nn.Module):
    """256 routed experts kept as raw GGUF bytes on the GPU; pre-fused raw_gu + zero-sync CuPy dispatch."""

    def __init__(self, g: GGUFModel, l: int, cfg: Q4Config, device):
        super().__init__()
        self.cfg = cfg
        self.types, self.shapes = {}, {}
        raws = {}
        for role in ('gate', 'up', 'down'):
            name = f'blk.{l}.ffn_{role}_exps.weight'
            dims, ty, *_ = g.tensors[name]
            ne0, ne1, ne2 = dims
            raw = torch.from_numpy(np.array(g.raw(name), copy=True)).reshape(ne2, ne1, -1)
            raws[role] = raw
            self.types[role] = ty
            self.shapes[role] = (ne2, ne1, ne0)
        if self.types['gate'] == self.types['up']:
            raw_gu = torch.cat([raws['gate'], raws['up']], dim=1).contiguous()
            self.register_buffer('raw_gu', raw_gu.to(device), persistent=False)
            self._fused_gu = True
        else:
            self.register_buffer('raw_gate', raws['gate'].to(device), persistent=False)
            self.register_buffer('raw_up', raws['up'].to(device), persistent=False)
            self._fused_gu = False
        self.register_buffer('raw_down', raws['down'].contiguous().to(device), persistent=False)

    def weight_gu(self, experts: torch.Tensor) -> torch.Tensor:
        ne, rows, cols = self.shapes['gate']
        if self._fused_gu:
            raw = self.raw_gu[experts]
            w = dequant_rows(raw.reshape(-1, raw.shape[-1]), self.types['gate'], cols, out_dtype=torch.float16)
            return w.reshape(len(experts), 2 * rows, cols)
        wg = dequant_rows(self.raw_gate[experts].reshape(-1, self.raw_gate.shape[-1]), self.types['gate'], cols, out_dtype=torch.float16).reshape(len(experts), rows, cols)
        wu = dequant_rows(self.raw_up[experts].reshape(-1, self.raw_up.shape[-1]), self.types['up'], cols, out_dtype=torch.float16).reshape(len(experts), rows, cols)
        return torch.cat([wg, wu], dim=1)

    def weight_down(self, experts: torch.Tensor) -> torch.Tensor:
        ne, rows, cols = self.shapes['down']
        raw = self.raw_down[experts]
        w = dequant_rows(raw.reshape(-1, raw.shape[-1]), self.types['down'], cols, out_dtype=torch.float16)
        return w.reshape(len(experts), rows, cols)

    def forward(self, x: torch.Tensor, topi: torch.Tensor, topw: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and (x.requires_grad or topw.requires_grad):
            return _IQ2ExpertsFn.apply(x, topi, topw, self)
        T, k = topi.shape
        flat = topi.reshape(-1)
        order = torch.argsort(flat)
        used, counts = torch.unique_consecutive(flat[order], return_counts=True)
        c_starts = torch.cumsum(counts, 0) - counts
        load_ord = torch.argsort(counts, descending=True)
        used_s = used[load_ord]
        counts_s = counts[load_ord]
        starts_s = c_starts[load_ord]
        counts_cpu = counts_s.to(torch.int32).cpu().tolist()
        return _experts_fwd_impl(x.half(), topw, order, used_s, counts_s, starts_s, counts_cpu, self, T, k)


class HCMix(nn.Module):
    def __init__(self, norm, down, up, inject, cfg: Q4Config):
        super().__init__()
        self.cfg = cfg
        self.register_buffer('norm', norm.reshape(cfg.hc, cfg.n_embd).float(), persistent=False)
        self.up = FrozenLinear(up)
        if inject is not None:
            self.w_di = FusedFrozenLinear([down, inject], pad_out_8=True)
            self.down = None
        else:
            self.w_di = None
            self.down = FrozenLinear(down)

    def forward(self, res: torch.Tensor):
        c = self.cfg
        xn = rms(res, c.eps) * self.norm
        flat = xn.reshape(xn.shape[0], -1)
        if self.w_di is not None:
            d_raw, inj_raw = self.w_di(flat)
            lo = F.silu(d_raw / c.hc)
            inj = inj_raw / c.hc
        else:
            lo = F.silu(self.down(flat) / c.hc)
            inj = None
        gate = self.up(lo).reshape_as(xn)
        mixed = (xn * torch.sigmoid(gate)).mean(1)
        return mixed, inj


def hc_combine(res, block_out, inject):
    return res + block_out.unsqueeze(1) * (2.0 * torch.sigmoid(inject)).unsqueeze(-1)


def rope_cos_sin(pos: torch.Tensor, n_rot: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    half = n_rot // 2
    inv = base ** (-torch.arange(0, half, device=pos.device, dtype=torch.float32) * 2.0 / n_rot)
    ang = pos.float().unsqueeze(-1) * inv
    return ang.cos().unsqueeze(1), ang.sin().unsqueeze(1)


def rope_neox(x: torch.Tensor, pos: torch.Tensor, n_rot: int, base: float,
              cos: torch.Tensor | None = None, sin: torch.Tensor | None = None) -> torch.Tensor:
    half = n_rot // 2
    if cos is None or sin is None:
        cos, sin = rope_cos_sin(pos, n_rot, base)
    xr, xp = x[..., :n_rot].float(), x[..., n_rot:]
    a, b = xr[..., :half], xr[..., half:]
    rot = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return torch.cat([rot.to(x.dtype), xp], dim=-1)


class Layer(nn.Module):
    def __init__(self, g: GGUFModel, l: int, cfg: Q4Config, device):
        super().__init__()
        self.l, self.cfg = l, cfg
        d = lambda n: g.dense(n).to(device)
        h = lambda n: g.dense(n).half().to(device)
        p = f'blk.{l}.'
        self.attn_mix = HCMix(d(p + 'hc_attn_norm.weight'), h(p + 'hc_attn_down.weight'), h(p + 'hc_attn_up.weight'),
                              h(p + 'hc_attn_inject.weight'), cfg)
        self.ffn_mix = HCMix(d(p + 'hc_ffn_norm.weight'), h(p + 'hc_ffn_down.weight'), h(p + 'hc_ffn_up.weight'),
                             h(p + 'hc_ffn_inject.weight'), cfg)
        self.attn = cfg.is_attn(l)
        if self.attn:
            self.w_qkv = FusedFrozenLinear([
                h(p + 'attn_q.weight'),
                h(p + 'attn_k.weight'),
                h(p + 'attn_v.weight'),
            ], pad_out_8=True)
            self.wo = FrozenLinear(h(p + 'attn_output.weight'))
            self.register_buffer('q_norm', d(p + 'attn_q_norm.weight'), persistent=False)
            self.register_buffer('k_norm', d(p + 'attn_k_norm.weight'), persistent=False)
        else:
            self.w_gdn_in = FusedFrozenLinear([
                h(p + 'attn_qkv.weight'),
                h(p + 'attn_gate.weight'),
                h(p + 'ssm_beta.weight'),
                h(p + 'ssm_alpha.weight'),
            ], pad_out_8=True)
            self.wout = FrozenLinear(h(p + 'ssm_out.weight'))
            self.register_buffer('conv', d(p + 'ssm_conv1d.weight'), persistent=False)
            self.register_buffer('dt_bias', d(p + 'ssm_dt.bias'), persistent=False)
            self.register_buffer('ssm_a', d(p + 'ssm_a'), persistent=False)
            self.register_buffer('ssm_norm', d(p + 'ssm_norm.weight'), persistent=False)
        self.router = FrozenLinear(d(p + 'ffn_gate_inp.weight'))
        self.experts = Experts(g, l, cfg, device)
        self.sh_gu = FusedFrozenLinear([h(p + 'ffn_gate_shexp.weight'), h(p + 'ffn_up_shexp.weight')], pad_out_8=True)
        self.sh_down = FrozenLinear(h(p + 'ffn_down_shexp.weight'))
        self.register_buffer('sh_gate_inp', d(p + 'ffn_gate_inp_shexp.weight').reshape(1, -1), persistent=False)
        self.ple = None
        if l in cfg.ple_layers:
            self.ple = dict(key=FrozenLinear(h(p + 'ple_key.weight')), value=FrozenLinear(h(p + 'ple_value.weight')))
            self.ple_key, self.ple_value = self.ple['key'], self.ple['value']
            self.register_buffer('ple_norm_key', d(p + 'ple_norm_key.weight').reshape(cfg.hc, cfg.n_embd), persistent=False)
            self.register_buffer('ple_norm_query', d(p + 'ple_norm_query.weight').reshape(cfg.hc, cfg.n_embd), persistent=False)
            self.register_buffer('ple_norm_conv', d(p + 'ple_norm_conv.weight').reshape(cfg.hc, cfg.n_embd), persistent=False)
            self.register_buffer('ple_conv', d(p + 'ple_conv1d.weight').reshape(cfg.hc * cfg.n_embd, cfg.ple_conv_kernel),
                                 persistent=False)

    def _gdn_batch_core(self, qkv_b, g_b, beta_b):
        c = self.cfg
        B, Tmax, _ = qkv_b.shape
        k = self.conv.shape[1]
        xt = F.pad(qkv_b.transpose(1, 2), (k - 1, 0))
        conv = F.conv1d(xt, self.conv.unsqueeze(1), groups=self.conv.shape[0]).transpose(1, 2)
        conv = F.silu(conv)
        kd = c.ssm_state * c.ssm_k_heads
        q = conv[:, :, :kd].reshape(B, Tmax, c.ssm_k_heads, c.ssm_state)
        kk = conv[:, :, kd:2 * kd].reshape(B, Tmax, c.ssm_k_heads, c.ssm_state)
        v = conv[:, :, 2 * kd:].reshape(B, Tmax, c.ssm_v_heads, c.ssm_state)
        # Pre-repeat L2 norm (halves L2 norm work, bit-exact)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + c.eps)
        kk = kk * torch.rsqrt(kk.pow(2).sum(-1, keepdim=True) + c.eps)
        rep = c.ssm_v_heads // c.ssm_k_heads
        if rep > 1:
            if c.gdn_repeat == 'interleave':
                q, kk = q.repeat_interleave(rep, dim=2), kk.repeat_interleave(rep, dim=2)
            else:
                q, kk = q.repeat(1, 1, rep, 1), kk.repeat(1, 1, rep, 1)
        return chunk_gated_delta_rule(q, kk, v, g_b, beta_b, chunk_size=64)

    def gdn(self, x: torch.Tensor, cu_seqlens=None, valid_T: int | None = None) -> torch.Tensor:
        c = self.cfg
        T_pad = x.shape[0]
        vT = T_pad if valid_T is None else valid_T
        qkv, z, beta_raw, alpha = self.w_gdn_in(x)
        beta = torch.sigmoid(beta_raw)
        g = F.softplus(alpha + self.dt_bias) * self.ssm_a
        if cu_seqlens is None or len(cu_seqlens) <= 2:
            out_v = self._gdn_batch_core(qkv[:vT].unsqueeze(0), g[:vT].unsqueeze(0), beta[:vT].unsqueeze(0))[0]
        else:
            lens = [e - s for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])]
            Tmax = max(lens)
            qkv_b = torch.stack([F.pad(qkv[s:e], (0, 0, 0, Tmax - (e - s))) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], dim=0)
            g_b = torch.stack([F.pad(g[s:e], (0, 0, 0, Tmax - (e - s))) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], dim=0)
            beta_b = torch.stack([F.pad(beta[s:e], (0, 0, 0, Tmax - (e - s))) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], dim=0)
            out_b = self._gdn_batch_core(qkv_b, g_b, beta_b)
            out_v = torch.cat([out_b[i, :L] for i, L in enumerate(lens)], dim=0)
        out = F.pad(out_v, (0, 0, 0, 0, 0, T_pad - vT)) if T_pad != vT else out_v
        out = rms(out, c.eps) * self.ssm_norm * torch.sigmoid(z.reshape(T_pad, c.ssm_v_heads, c.ssm_state))
        return self.wout(out.reshape(T_pad, -1))

    def qsa(self, x: torch.Tensor, pos: torch.Tensor, cu_seqlens=None, valid_T: int | None = None,
            rope_cos: torch.Tensor | None = None, rope_sin: torch.Tensor | None = None) -> torch.Tensor:
        c = self.cfg
        T_pad = x.shape[0]
        vT = T_pad if valid_T is None else valid_T
        q_raw, k_raw, v_raw = self.w_qkv(x)
        qf = q_raw.reshape(T_pad, c.n_head, 2, c.head_dim)
        q, gate = qf[:, :, 0], qf[:, :, 1]
        q = rms(q, c.eps) * self.q_norm
        kk = rms(k_raw.reshape(T_pad, c.n_head_kv, c.head_dim), c.eps) * self.k_norm
        v = v_raw.reshape(T_pad, c.n_head_kv, c.head_dim)
        q = rope_neox(q, pos, c.n_rot, c.rope_base, cos=rope_cos, sin=rope_sin)
        kk = rope_neox(kk, pos, c.n_rot, c.rope_base, cos=rope_cos, sin=rope_sin)
        rep = c.n_head // c.n_head_kv
        kk = kk.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scale = 1.0 / math.sqrt(c.head_dim)
        if cu_seqlens is None or len(cu_seqlens) <= 2:
            o_v = F.scaled_dot_product_attention(
                q[:vT].transpose(0, 1).half(), kk[:vT].transpose(0, 1).half(), v[:vT].transpose(0, 1).half(),
                is_causal=True, scale=scale
            ).transpose(0, 1).float()
        else:
            lens = [e - s for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])]
            Tmax = max(lens)
            q_b = torch.stack([F.pad(q[s:e], (0, 0, 0, 0, 0, Tmax - (e - s))) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], dim=0).transpose(1, 2).half()
            k_b = torch.stack([F.pad(kk[s:e], (0, 0, 0, 0, 0, Tmax - (e - s))) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], dim=0).transpose(1, 2).half()
            v_b = torch.stack([F.pad(v[s:e], (0, 0, 0, 0, 0, Tmax - (e - s))) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], dim=0).transpose(1, 2).half()
            o_b = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True, scale=scale).transpose(1, 2).float()
            o_v = torch.cat([o_b[i, :L] for i, L in enumerate(lens)], dim=0)
        o = F.pad(o_v, (0, 0, 0, 0, 0, T_pad - vT)) if T_pad != vT else o_v
        o = o * torch.sigmoid(gate)
        return self.wo(o.reshape(T_pad, -1))

    def ffn(self, x: torch.Tensor, valid_T: int | None = None) -> torch.Tensor:
        c = self.cfg
        T_pad = x.shape[0]
        vT = T_pad if valid_T is None else valid_T
        logits = self.router(x)
        probs = torch.softmax(logits.float(), dim=-1)
        topw, topi = probs.topk(c.n_expert_used, dim=-1)
        topw = topw / topw.sum(-1, keepdim=True) * c.expert_weights_scale
        moe_v = self.experts(x[:vT], topi[:vT], topw[:vT])
        moe = F.pad(moe_v, (0, 0, 0, T_pad - vT)) if T_pad != vT else moe_v
        sh_g, sh_u = self.sh_gu(x)
        sh = self.sh_down(F.silu(sh_g) * sh_u)
        sg = torch.sigmoid((x.float() * self.sh_gate_inp).sum(-1, keepdim=True))
        return moe + sh * sg

    def ple_apply(self, res: torch.Tensor, emb: torch.Tensor, cu_seqlens=None, valid_T: int | None = None) -> torch.Tensor:
        c = self.cfg
        T_pad = res.shape[0]
        vT = T_pad if valid_T is None else valid_T
        res_v = res[:vT]
        emb_v = emb[:vT]
        key = rms(self.ple_key(emb_v).reshape(vT, c.hc, c.n_embd), c.eps) * self.ple_norm_key
        query = rms(res_v, c.eps) * self.ple_norm_query
        s = (key * query).sum(-1) / math.sqrt(c.n_embd)
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp_min(1e-6)))
        value = self.ple_value(emb_v)
        gated = value.unsqueeze(1) * gate.unsqueeze(-1)
        normed = (rms(gated, c.eps) * self.ple_norm_conv).reshape(vT, -1)
        kern, dil = c.ple_conv_kernel, c.ple_ngram
        if cu_seqlens is None:
            xt = F.pad(normed.t().unsqueeze(0), ((kern - 1) * dil, 0))
            conv = F.conv1d(xt, self.ple_conv.unsqueeze(1), groups=self.ple_conv.shape[0], dilation=dil)[0].t()
        else:
            convs = []
            for s0, e0 in zip(cu_seqlens[:-1], cu_seqlens[1:]):
                xt = F.pad(normed[s0:e0].t().unsqueeze(0), ((kern - 1) * dil, 0))
                convs.append(F.conv1d(xt, self.ple_conv.unsqueeze(1), groups=self.ple_conv.shape[0], dilation=dil)[0].t())
            conv = torch.cat(convs, dim=0)
        conv = F.silu(conv).reshape(vT, c.hc, c.n_embd)
        out_v = res_v + gated + conv
        return F.pad(out_v, (0, 0, 0, 0, 0, T_pad - vT)) if T_pad != vT else out_v

    def forward_pre_moe(self, res, pos, ple_emb=None, cu_seqlens=None, valid_T: int | None = None,
                        rope_cos=None, rope_sin=None):
        if self.ple is not None:
            res = self.ple_apply(res, ple_emb, cu_seqlens=cu_seqlens, valid_T=valid_T)
        x, inj = self.attn_mix(res)
        if self.attn:
            y = self.qsa(x, pos, cu_seqlens=cu_seqlens, valid_T=valid_T, rope_cos=rope_cos, rope_sin=rope_sin)
        else:
            y = self.gdn(x, cu_seqlens=cu_seqlens, valid_T=valid_T)
        res = hc_combine(res, y, inj)
        x_ffn, inj_ffn = self.ffn_mix(res)
        return res, x_ffn, inj_ffn

    def forward_moe_post(self, res, x_ffn, inj_ffn, valid_T: int | None = None):
        return hc_combine(res, self.ffn(x_ffn, valid_T=valid_T), inj_ffn)

    def forward(self, res, pos, ple_emb=None, cu_seqlens=None, valid_T: int | None = None,
                rope_cos=None, rope_sin=None):
        res, x_ffn, inj_ffn = self.forward_pre_moe(
            res, pos, ple_emb=ple_emb, cu_seqlens=cu_seqlens, valid_T=valid_T,
            rope_cos=rope_cos, rope_sin=rope_sin
        )
        return self.forward_moe_post(res, x_ffn, inj_ffn, valid_T=valid_T)


def ple_rows(tokens: np.ndarray, cfg: Q4Config) -> np.ndarray:
    """[T, n_heads] row indices into per_layer_token_embd (vectorized uint64, bit-exact with reference)."""
    n_gram, per = cfg.ple_ngram, cfg.ple_per_gram
    n_heads = (n_gram - 1) * per
    mult = np.array(cfg.ple_mult, dtype=np.uint64)
    vocab = np.array(cfg.ple_vocab, dtype=np.uint64)
    offs = np.array(cfg.ple_offsets, dtype=np.int64)
    toks = np.asarray(tokens, dtype=np.int64)
    T = len(toks)
    eos = int(cfg.ple_eos)
    ctx = np.empty((n_gram, T), dtype=np.uint64)
    ctx[0] = toks.astype(np.uint64)
    cut = np.zeros(T, dtype=bool)
    for s in range(1, n_gram):
        prev = np.full(T, -1, dtype=np.int64)
        if s < T:
            prev[s:] = toks[:-s]
        cut = cut | (prev < 0) | (prev == eos)
        ctx[s] = np.where(cut, eos, prev).astype(np.uint64)
    idx = np.empty((T, n_heads), dtype=np.int64)
    with np.errstate(over='ignore'):
        mixed = ctx[0] * mult[0]
        for n in range(2, n_gram + 1):
            mixed = mixed ^ (ctx[n - 1] * mult[n - 1])
            base = (n - 2) * per
            for gi in range(per):
                h = base + gi
                idx[:, h] = (mixed % vocab[h]).astype(np.int64) + offs[h]
    return idx


class Q4Model(nn.Module):
    def __init__(self, g: GGUFModel, cfg: Q4Config, devices: list[str], split_at: int | None = None):
        super().__init__()
        self.g, self.cfg = g, cfg
        self.devices = devices
        n = cfg.n_layers
        if split_at is not None and len(devices) == 2:
            self.layer_dev = [devices[0] if l < split_at else devices[1] for l in range(n)]
        else:
            self.layer_dev = [devices[min(len(devices) - 1, l * len(devices) // n)] for l in range(n)]
        self._ple_cache_cap = 65536
        self._ple_cache_map: dict[int, int] = {}
        self._ple_cache_keys: list[int] = []
        self._ple_cache_ptr = 0
        self._ple_cache_slab: torch.Tensor | None = None
        self._ple_cache_pinned: set[int] = set()
        self.layers = nn.ModuleList([Layer(g, l, cfg, self.layer_dev[l]) for l in range(n)])
        d0, dl = devices[0], devices[-1]
        name = 'token_embd.weight'
        dims, ty, *_ = g.tensors[name]
        self.register_buffer('tok_raw', torch.from_numpy(np.array(g.raw(name), copy=True)).reshape(dims[1], -1).to(d0),
                             persistent=False)
        self.tok_type, self.n_vocab = ty, dims[1]
        self.head_mix = HCMix(g.dense('output_hc_norm.weight').to(dl), g.dense('output_hc_down.weight').half().to(dl),
                              g.dense('output_hc_up.weight').half().to(dl), None, cfg)
        self.output = FrozenLinear(g.dense('output.weight').half().to(dl))
        self.loop_gates = nn.Parameter(torch.tensor(cfg.loop_gates[:max(1, cfg.loop_passes - 1)], dtype=torch.float32),
                                       requires_grad=False)
        self.grad_ckpt = False

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        raw = self.tok_raw[tokens.to(self.tok_raw.device)]
        return dequant_rows(raw, self.tok_type, self.cfg.n_embd)

    def _ple_ensure_cache(self, dims0: int, device):
        if self._ple_cache_slab is None or str(self._ple_cache_slab.device) != str(torch.device(device)):
            self._ple_cache_slab = torch.empty((self._ple_cache_cap, dims0), dtype=torch.float32, device=device)
            self._ple_cache_map.clear()
            self._ple_cache_keys = [-1] * self._ple_cache_cap
            self._ple_cache_ptr = 0
            self._ple_cache_pinned.clear()

    def _ple_lookup_idx(self, idx: np.ndarray, device) -> torch.Tensor:
        name = 'per_layer_token_embd.weight'
        dims, ty, *_ = self.g.tensors[name]
        self._ple_ensure_cache(dims[0], device)
        T = idx.shape[0]
        flat = idx.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        cap = self._ple_cache_cap
        if len(uniq) >= cap - len(self._ple_cache_pinned) - 256:
            raw = self.g.raw_rows(name, uniq)
            deq = dequant_rows(torch.from_numpy(np.ascontiguousarray(raw)).pin_memory().to(device, non_blocking=True), ty, dims[0])
            rows = deq[torch.from_numpy(inv).to(device)]
            return rows.reshape(T, -1)
        cmap = self._ple_cache_map
        cur_set = set(int(r) for r in uniq)
        miss_ids = [int(r) for r in uniq if int(r) not in cmap]
        if miss_ids:
            miss_arr = np.array(miss_ids, dtype=np.int64)
            raw = self.g.raw_rows(name, miss_arr)
            deq = dequant_rows(torch.from_numpy(np.ascontiguousarray(raw)).to(device), ty, dims[0])
            ckeys = self._ple_cache_keys
            pinned = self._ple_cache_pinned
            ptr = self._ple_cache_ptr
            slots_alloc = np.empty(len(miss_ids), dtype=np.int64)
            for j, rid in enumerate(miss_ids):
                while ckeys[ptr] in pinned or ckeys[ptr] in cur_set:
                    ptr = (ptr + 1) % cap
                old_k = ckeys[ptr]
                if old_k != -1:
                    cmap.pop(old_k, None)
                ckeys[ptr] = rid
                cmap[rid] = ptr
                slots_alloc[j] = ptr
                ptr = (ptr + 1) % cap
            self._ple_cache_ptr = ptr
            self._ple_cache_slab[torch.from_numpy(slots_alloc).pin_memory().to(device, non_blocking=True)] = deq
        uniq_slots = np.fromiter((cmap[int(r)] for r in uniq), dtype=np.int64, count=len(uniq))
        gather_slots = torch.from_numpy(uniq_slots[inv]).pin_memory().to(device, non_blocking=True)
        rows = self._ple_cache_slab[gather_slots]
        return rows.reshape(T, -1)

    def ple_embed(self, tokens: np.ndarray, device) -> torch.Tensor:
        return self._ple_lookup_idx(ple_rows(tokens, self.cfg), device)

    def ple_embed_packed(self, token_seqs: list[np.ndarray], device) -> torch.Tensor:
        idxs = [ple_rows(seq, self.cfg) for seq in token_seqs]
        return self._ple_lookup_idx(np.concatenate(idxs, axis=0), device)

    def schedule(self):
        c = self.cfg
        out = [(l, 0) for l in range(c.loop_end if c.loop_passes > 1 else c.n_layers)]
        if c.loop_passes > 1:
            for p in range(1, c.loop_passes):
                out += [(l, p) for l in range(c.loop_start, c.loop_end)]
            out += [(l, 0) for l in range(c.loop_end, c.n_layers)]
        return out

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        T = tokens.shape[0]
        T_pad = (T + 7) & ~7
        d0 = self.devices[0]
        pos = torch.arange(T_pad, device=d0)
        x = self.embed(tokens)
        res = x.unsqueeze(1).repeat(1, c.hc, 1)
        if T_pad != T:
            res = F.pad(res, (0, 0, 0, 0, 0, T_pad - T))
        ple = self.ple_embed(tokens.cpu().numpy(), d0) if c.ple_layers else None
        anchor = None
        for l, p in self.schedule():
            dev = self.layer_dev[l]
            if str(res.device) != str(torch.device(dev)):
                res = res.to(dev, non_blocking=True)
            pos_d = pos if str(pos.device) == str(torch.device(dev)) else pos.to(dev, non_blocking=True)
            if c.loop_passes > 1 and l == c.loop_start:
                if p == 0:
                    anchor = res
                else:
                    gate = self.loop_gates[p - 1].to(dev)
                    if getattr(self, 'gate_logit', False):
                        gate = torch.sigmoid(gate)
                    a = anchor.to(dev, non_blocking=True)
                    res = a + gate * (res - a)
            layer = self.layers[l]
            pe = ple.to(dev, non_blocking=True) if (ple is not None and layer.ple is not None) else None
            if self.grad_ckpt and self.training:
                res = torch.utils.checkpoint.checkpoint(layer, res, pos_d, pe, None, T, use_reentrant=False)
            else:
                res = layer(res, pos_d, pe, cu_seqlens=None, valid_T=T)
        return res[:T]

    def hidden_packed_embeds(
        self,
        embeds_list: list[torch.Tensor],
        ple_toks_list: list[np.ndarray],
        unckpt_layers: set[int] | None = None,
        use_ckpt: bool = True,
        ple_deltas_list: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        c = self.cfg
        d0 = self.devices[0]
        lens = [e.shape[0] for e in embeds_list]
        cu_seqlens = [0]
        for L in lens:
            cu_seqlens.append(cu_seqlens[-1] + L)
        T_orig = cu_seqlens[-1]
        T_pad = (T_orig + 7) & ~7

        x = torch.cat([e.float().to(d0, non_blocking=True) for e in embeds_list], dim=0)
        res = x.unsqueeze(1).repeat(1, c.hc, 1)
        if T_pad != T_orig:
            res = F.pad(res, (0, 0, 0, 0, 0, T_pad - T_orig))

        pos_parts = [torch.arange(L, device=d0) for L in lens]
        if T_pad != T_orig:
            pos_parts.append(torch.zeros(T_pad - T_orig, dtype=torch.long, device=d0))
        pos_d0 = torch.cat(pos_parts, dim=0)
        pos_by_dev = {str(torch.device(d)): (pos_d0 if d == d0 else pos_d0.to(d, non_blocking=True)) for d in set(self.devices)}
        cos_d0, sin_d0 = rope_cos_sin(pos_d0, c.n_rot, c.rope_base)
        rope_by_dev = {
            str(torch.device(d)): ((cos_d0, sin_d0) if d == d0 else (cos_d0.to(d, non_blocking=True), sin_d0.to(d, non_blocking=True)))
            for d in set(self.devices)
        }

        with torch.no_grad():
            ple = self.ple_embed_packed(ple_toks_list, d0) if c.ple_layers else None
        if ple is not None and ple_deltas_list is not None and any(pd is not None for pd in ple_deltas_list):
            delta_parts = [
                (pd.float().to(d0, non_blocking=True) if pd is not None
                 else torch.zeros((L, ple.shape[-1]), dtype=torch.float32, device=d0))
                for pd, L in zip(ple_deltas_list, lens)
            ]
            ple = ple + torch.cat(delta_parts, dim=0)

        unckpt = unckpt_layers or set()
        for l, _ in self.schedule():
            dev = self.layer_dev[l]
            dev_k = str(torch.device(dev))
            if str(res.device) != dev_k:
                res = res.to(dev, non_blocking=True)
            pos_d = pos_by_dev[dev_k]
            rcos, rsin = rope_by_dev[dev_k]
            layer = self.layers[l]
            pe = ple.to(dev, non_blocking=True) if (ple is not None and layer.ple is not None) else None
            if use_ckpt and (l not in unckpt):
                # Checkpoint only pre-MoE (PLE + attn/GDN + HCMix); Experts (_IQ2ExpertsFn) self-checkpoints!
                res, x_ffn, inj_ffn = torch.utils.checkpoint.checkpoint(
                    layer.forward_pre_moe, res, pos_d, pe, cu_seqlens, T_orig, rcos, rsin, use_reentrant=False
                )
                res = layer.forward_moe_post(res, x_ffn, inj_ffn, valid_T=T_orig)
            else:
                res = layer(res, pos_d, pe, cu_seqlens=cu_seqlens, valid_T=T_orig, rope_cos=rcos, rope_sin=rsin)
        return res[:T_orig]

    def hidden_packed_tokens(self, token_seqs: list[np.ndarray]) -> torch.Tensor:
        d0 = self.devices[0]
        embeds_list = [self.embed(torch.tensor(seq, dtype=torch.long, device=d0)).float() for seq in token_seqs]
        return self.hidden_packed_embeds(embeds_list, token_seqs, use_ckpt=False)

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        res = self.hidden(tokens).to(self.devices[-1])
        mixed, _ = self.head_mix(res)
        return self.output(mixed)

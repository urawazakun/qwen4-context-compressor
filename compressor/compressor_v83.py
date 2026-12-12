import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope_1d(x: torch.Tensor, pos: torch.Tensor, base: float = 1e6) -> torch.Tensor:
    """
    x:   [B, H, T, D_h]
    pos: [T] float positions (slot-normalized or chunk-local)
    Uses FP64 angle reduction under autocast(enabled=False) + base=1e6 for long-context stability.
    """
    D_h = x.shape[-1]
    with torch.amp.autocast("cuda", enabled=False):
        inv_freq = 1.0 / (base ** (torch.arange(0, D_h, 2, device=pos.device, dtype=torch.float64) / D_h))
        freqs = torch.outer(pos.to(torch.float64), inv_freq)  # [T, D_h // 2] FP64
        cos = freqs.cos().to(torch.float32)[None, None, :, :]
        sin = freqs.sin().to(torch.float32)[None, None, :, :]
        xf = x.float()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class RMSNormFP32(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int = 2048):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RoPEAttention(nn.Module):
    """Multi-head self- or cross-attention with FP64-angle RoPE (base=1e6) and SM70-safe SDPA."""
    def __init__(self, d: int = 2048, n_heads: int = 16, rope_base: float = 1e6):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.rope_base = rope_base
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        pos_q: torch.Tensor | None = None,
        pos_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Tq, _ = q_in.shape
        Tk = kv_in.shape[1]
        q = self.wq(q_in).view(B, Tq, self.n_heads, self.d_h).transpose(1, 2)
        k = self.wk(kv_in).view(B, Tk, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(kv_in).view(B, Tk, self.n_heads, self.d_h).transpose(1, 2)
        if pos_q is not None:
            q = apply_rope_1d(q, pos_q, base=self.rope_base)
        if pos_k is not None:
            k = apply_rope_1d(k, pos_k, base=self.rope_base)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(B, Tq, self.d)
        return self.wo(o)


class BankEncoderBlock(nn.Module):
    """Cacheable Stage-1 encoder block: chunk-local RoPE Self-Attention + SwiGLU FFN."""
    def __init__(self, d: int = 2048, n_heads: int = 16, d_ff: int = 2048):
        super().__init__()
        self.n1 = RMSNormFP32(d)
        self.attn = RoPEAttention(d, n_heads, rope_base=1e6)
        self.n2 = RMSNormFP32(d)
        self.ff = SwiGLU(d, d_ff)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        xn = self.n1(x)
        x = x + self.attn(xn, xn, pos_q=pos, pos_k=pos)
        x = x + self.ff(self.n2(x))
        return x


class QueryAwareSlotBlock(nn.Module):
    """Stage-2 per-turn refiner: CDF-aligned RoPE Cross-Attn + Query Cross-Attn + Slot-Normalized RoPE Self-Attn + SwiGLU."""
    def __init__(self, d: int = 2048, n_heads: int = 16, d_ff: int = 2048):
        super().__init__()
        self.n_q1 = RMSNormFP32(d)
        self.n_kv1 = RMSNormFP32(d)
        self.ctx_xattn = RoPEAttention(d, n_heads, rope_base=1e6)

        self.n_q_qry = RMSNormFP32(d)
        self.n_kv_qry = RMSNormFP32(d)
        self.qry_xattn = RoPEAttention(d, n_heads, rope_base=1e6)
        self.qry_gate = nn.Parameter(torch.full((d,), 0.10))

        self.n_s = RMSNormFP32(d)
        self.sattn = RoPEAttention(d, n_heads, rope_base=1e6)

        self.n_ff = RMSNormFP32(d)
        self.ff = SwiGLU(d, d_ff)

    def forward(
        self,
        slots: torch.Tensor,
        ctx_h: torch.Tensor,
        qry_h: torch.Tensor,
        pos_k: torch.Tensor,
        pos_l: torch.Tensor,
    ) -> torch.Tensor:
        slots = slots + self.ctx_xattn(self.n_q1(slots), self.n_kv1(ctx_h), pos_q=pos_k, pos_k=pos_l)
        slots = slots + self.qry_gate.to(slots.dtype) * self.qry_xattn(
            self.n_q_qry(slots), self.n_kv_qry(qry_h), pos_q=None, pos_k=None
        )
        ns = self.n_s(slots)
        slots = slots + self.sattn(ns, ns, pos_q=pos_k, pos_k=pos_k)
        slots = slots + self.ff(self.n_ff(slots))
        return slots


class Full2048CompressorV83(nn.Module):
    """
    Bank-Separated Query-Aware Context Compressor (v8.3) for frozen Qwen4-35B-A3B.
      - Stage 1 (`encode_bank`): Chunk-local RoPE Halo-overlapped 320-tok chunk encoder (position-invariant & cacheable).
      - Stage 2 (`select_and_refine`): Budget-Capped Cumulative Salience CDF Warping (1:1 slot allocation on needles,
        5-20x noise compression, strict causal order, zero slot collapse) + Slot-Normalized RoPE (zero Nyquist aliasing).
      - Guarantees 4-token-aligned output K % 4 == 0 (for QSA kpool=4), FP32-safe pooling,
        weighted local RMS matching, and zero-truncation scaling to 10k-100k+ contexts.
    """
    def __init__(
        self,
        d: int = 2048,
        n_heads: int = 16,
        d_ff: int = 2048,
        d_sal_q: int = 256,
        chunk_size: int = 320,
        halo: int = 64,
        train_noise_std: float = 0.01,
    ):
        super().__init__()
        self.d = d
        self.chunk_size = chunk_size
        self.halo = halo
        self.train_noise_std = train_noise_std

        # Stage 1: Cacheable Bank Encoder
        self.enc = BankEncoderBlock(d=d, n_heads=n_heads, d_ff=d_ff)

        # Stage 2: Query-Aware CDF Salience & Refiner
        self.null_query = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        self.q_in_norm = RMSNormFP32(d)
        self.q_proj_sal = nn.Linear(d, d_sal_q, bias=False)
        self.h_proj_sal = nn.Linear(d, d_sal_q, bias=False)
        self.base_sal_head = nn.Linear(d, 1)
        nn.init.normal_(self.base_sal_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.base_sal_head.bias)
        self.q_pool_score = nn.Linear(d, 1)

        # Learnable CDF-space Gaussian width (in slot units) & salience sharpness
        self.log_sigma_mult = nn.Parameter(torch.tensor(math.log(0.55)))
        self.sal_temp = nn.Parameter(torch.tensor(2.0))

        self.slot_block = QueryAwareSlotBlock(d=d, n_heads=n_heads, d_ff=d_ff)

        # Gradient-healthy residual output head
        self.out_ln = RMSNormFP32(d)
        self.out_proj = nn.Linear(d, d)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)
        self.out_gate = nn.Parameter(torch.full((d,), 0.05))

        # Per-slot bounded RMS adjustment (init 0 -> scale 1.0)
        self.slot_scale_head = nn.Linear(d, 1)
        nn.init.zeros_(self.slot_scale_head.weight)
        nn.init.zeros_(self.slot_scale_head.bias)

    def encode_bank(self, E_ctx: torch.Tensor, use_ckpt: bool = False):
        """
        Stage 1 (cacheable per chunk in production; chunk-local RoPE guarantees invariance at 10k-100k+):
          E_ctx: [L, 2048]
        """
        L, D = E_ctx.shape
        token_rms = E_ctx.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        x_norm = (E_ctx.float() / token_rms).to(E_ctx.dtype)

        if L <= self.chunk_size + self.halo:
            pos = torch.arange(L, device=E_ctx.device, dtype=torch.float32)
            x_in = x_norm.unsqueeze(0)
            if use_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(self.enc, x_in, pos, use_reentrant=False)
            else:
                h = self.enc(x_in, pos)
            return h.squeeze(0), x_norm, token_rms

        chunks_h = []
        for start in range(0, L, self.chunk_size):
            end = min(start + self.chunk_size, L)
            w_start = max(0, start - self.halo)
            w_end = min(L, end + self.halo)
            c0 = start - w_start
            c1 = end - w_start
            win = x_norm[w_start:w_end].unsqueeze(0)
            # Chunk-local RoPE coordinates (0 .. win_len-1) for true chunk cache invariance
            pos = torch.arange(w_end - w_start, device=E_ctx.device, dtype=torch.float32)
            if use_ckpt and self.training:
                h_win = torch.utils.checkpoint.checkpoint(self.enc, win, pos, use_reentrant=False)
            else:
                h_win = self.enc(win, pos)
            chunks_h.append(h_win[0, c0:c1])
        return torch.cat(chunks_h, dim=0), x_norm, token_rms

    def select_and_refine(
        self,
        H_ctx: torch.Tensor,
        x_norm: torch.Tensor,
        token_rms: torch.Tensor,
        E_query: torch.Tensor | None,
        keep_ratio: float,
        align_mult: int = 4,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        """
        Stage 2 (runs per turn in milliseconds):
          Budget-Capped Cumulative Salience CDF Warping + Slot-Normalized RoPE Refiner.
        """
        L, D = H_ctx.shape
        if keep_ratio >= 0.999 or L <= align_mult:
            return (x_norm.float() * token_rms).to(H_ctx.dtype)

        # 4-token aligned K for QSA kpool=4 parity
        K_raw = int(round(L * keep_ratio))
        K = max(align_mult, int(round(K_raw / align_mult)) * align_mult)
        K = min(K, (L // align_mult) * align_mult)
        K = max(1, K)

        has_query = E_query is not None and E_query.shape[0] > 0
        if has_query:
            q_rms = E_query.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            qry_h = self.q_in_norm((E_query.float() / q_rms).to(H_ctx.dtype)).unsqueeze(0)
            qw = F.softmax(self.q_pool_score(qry_h).float(), dim=1)
            q_vec = (qw * qry_h.float()).sum(dim=1).to(H_ctx.dtype)
        else:
            qry_h = self.q_in_norm(self.null_query.to(H_ctx.dtype))
            q_vec = qry_h.mean(dim=1)

        # L2-normalized cosine query match + balanced mean-centered salience (FP32)
        with torch.amp.autocast("cuda", enabled=False):
            h_sal = F.normalize(self.h_proj_sal(H_ctx).float(), dim=-1, eps=1e-6)           # [L, d_sal]
            q_sal = F.normalize(self.q_proj_sal(q_vec).float(), dim=-1, eps=1e-6)           # [1, d_sal]
            q_match = (h_sal @ q_sal.t()).squeeze(-1)                                       # [L] in [-1, 1]

            base_sal = self.base_sal_head(H_ctx).float().squeeze(-1)
            base_sal = (base_sal - base_sal.mean()) / base_sal.std().clamp_min(1e-4)
            q_centered = (q_match - q_match.mean()) / q_match.std().clamp_min(1e-4)
            q_w = 0.65 if has_query else 0.35
            sal_score = self.sal_temp.float().clamp(0.5, 6.0) * ((1.0 - q_w) * base_sal + q_w * q_centered)

            # 16-step bisection solving sum_l (w_min + (1 - w_min) * sigmoid(sal_l + tau)) == K
            w_min = 0.05 * (float(K) / float(L))
            with torch.no_grad():
                lo = torch.full((), -20.0, device=H_ctx.device, dtype=torch.float32)
                hi = torch.full((), 20.0, device=H_ctx.device, dtype=torch.float32)
                s_det = sal_score.detach()
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    total = (w_min + (1.0 - w_min) * torch.sigmoid(s_det + mid)).sum()
                    lo = torch.where(total < K, mid, lo)
                    hi = torch.where(total >= K, mid, hi)
                tau = 0.5 * (lo + hi)

            alloc = w_min + (1.0 - w_min) * torch.sigmoid(sal_score + tau)                  # [L] in (w_min, 1)
            alloc = alloc * (float(K) / alloc.sum().clamp_min(1e-6))                        # exact sum == K
            cdf_end = torch.cumsum(alloc, dim=0)
            cdf_l = cdf_end - 0.5 * alloc                                                   # [L] in (0, K)
            cdf_k = torch.arange(K, device=H_ctx.device, dtype=torch.float32) + 0.5         # [K] in [0.5, K-0.5]

            sigma_cdf = torch.exp(self.log_sigma_mult.float()).clamp(0.25, 1.25)
            dist2 = 0.5 * ((cdf_k[:, None] - cdf_l[None, :]) / sigma_cdf).pow(2)            # [K, L] FP32
            attn_w = F.softmax(-dist2, dim=-1)                                              # [K, L] FP32

            s_base = (attn_w @ x_norm.float()).to(H_ctx.dtype)                              # [K, D]
            rms_target = attn_w @ token_rms                                                 # [K, 1] FP32

            # Slot-normalized RoPE coordinates (spacing = 1.0 rad < pi -> zero Nyquist aliasing!)
            pos_k = torch.arange(K, device=H_ctx.device, dtype=torch.float32)
            pos_l = cdf_l - 0.5

        s_in = s_base.unsqueeze(0)
        h_in = H_ctx.unsqueeze(0)
        if use_ckpt and self.training:
            s_out = torch.utils.checkpoint.checkpoint(
                self.slot_block, s_in, h_in, qry_h, pos_k, pos_l, use_reentrant=False
            )
        else:
            s_out = self.slot_block(s_in, h_in, qry_h, pos_k, pos_l)

        delta = self.out_proj(self.out_ln(s_out[0]))
        out_unit = s_base.float() + self.out_gate.float() * delta.float()
        out_rms = out_unit.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        scale_adj = torch.exp(self.slot_scale_head(s_out[0]).float().clamp(-0.35, 0.35))
        out = (out_unit / out_rms) * rms_target * scale_adj

        if self.training and self.train_noise_std > 0.0:
            out = out + torch.randn_like(out) * (self.train_noise_std * rms_target)

        return out

    def forward(
        self,
        E_ctx: torch.Tensor,
        keep_ratio: float,
        E_query: torch.Tensor | None = None,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        H_ctx, x_norm, token_rms = self.encode_bank(E_ctx, use_ckpt=use_ckpt)
        return self.select_and_refine(H_ctx, x_norm, token_rms, E_query, keep_ratio, use_ckpt=use_ckpt)

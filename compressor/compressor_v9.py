import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from compressor_v83 import (
    apply_rope_1d,
    RMSNormFP32,
    SwiGLU,
    RoPEAttention,
    BankEncoderBlock,
    QueryAwareSlotBlock,
)


class PreCDFHopAttention(nn.Module):
    """
    Lightweight 1-hop Query-to-Bank Cross-Attention (d_hop=256, 4 heads) run BEFORE CDF pruning.
    Lets each query token gather bridge/sarcasm/non-literal context from H_ctx so 2nd-pass MaxSim
    can rescue multi-hop needles without breaking Stage-1 Bank cacheability.
    """
    def __init__(self, d: int = 2048, d_hop: int = 256, n_heads: int = 4):
        super().__init__()
        assert d_hop % n_heads == 0
        self.d_hop = d_hop
        self.n_heads = n_heads
        self.d_h = d_hop // n_heads
        self.nq = RMSNormFP32(d)
        self.nk = RMSNormFP32(d)
        self.wq = nn.Linear(d, d_hop, bias=False)
        self.wk = nn.Linear(d, d_hop, bias=False)
        self.wv = nn.Linear(d, d_hop, bias=False)
        self.wo = nn.Linear(d_hop, d_hop, bias=False)

    def forward(self, qry_h: torch.Tensor, H_ctx: torch.Tensor) -> torch.Tensor:
        """
        qry_h: [1, Lq, D]
        H_ctx: [L, D]
        returns q_bridge: [Lq, d_hop] in FP32
        """
        Lq = qry_h.shape[1]
        L = H_ctx.shape[0]
        q = self.wq(self.nq(qry_h)).view(1, Lq, self.n_heads, self.d_h).transpose(1, 2)
        h_n = self.nk(H_ctx).unsqueeze(0)
        k = self.wk(h_n).view(1, L, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(h_n).view(1, L, self.n_heads, self.d_h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(Lq, self.d_hop)
        return self.wo(o).float()


def _zscore_1d(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean()) / v.std().clamp_min(1e-4)


class Full2048CompressorV9(nn.Module):
    """
    Bank-Separated Query-Aware Context Compressor (v9.2) for frozen Qwen4-35B-A3B.

    v9.2 Clean Architecture (100% exact step-0 warm-start parity with v8.4/v9.0):
      1. P1a Multi-Vector Gated SmoothMaxSim + Top-3 Conjunction: z-scored BEFORE blending, gate init 0.0.
      2. P1b Pre-CDF 1-Hop Query-to-Bank Cross-Attn + 2nd-Pass MaxSim: z-scored BEFORE adding, gate init 0.0.
      3. P2a Per-Slot Adaptive Sharpness sigma_k in [0.16, 0.85]: zero-meaned across slots + small-std init
         (breaks zero-init saddle point without competing with global log_sigma_mult).
      4. P3 Stacked 2nd QueryAwareSlotBlock (ControlNet pattern): slot2_gate=1.0 (full 1.0x grad into weights),
         internal residual output projections (ctx_xattn.wo, qry_xattn.wo, sattn.wo, ff.w2) zero-initialized
         so s_2_delta == 0 identically at step 0.
      (P4 Geodesic and P2b IPR Bypass removed after v9.1 10-session audit confirmed zero movement / attenuation.)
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
        sigma_min: float = 0.16,
        sigma_max: float = 0.85,
    ):
        super().__init__()
        self.d = d
        self.d_sal_q = d_sal_q
        self.chunk_size = chunk_size
        self.halo = halo
        self.train_noise_std = train_noise_std
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        # --- Legacy v8.3/v8.4 modules (exact attribute names for strict=False Warm-Start) ---
        self.enc = BankEncoderBlock(d=d, n_heads=n_heads, d_ff=d_ff)

        self.null_query = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        self.q_in_norm = RMSNormFP32(d)
        self.q_proj_sal = nn.Linear(d, d_sal_q, bias=False)
        self.h_proj_sal = nn.Linear(d, d_sal_q, bias=False)
        self.base_sal_head = nn.Linear(d, 1)
        nn.init.normal_(self.base_sal_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.base_sal_head.bias)
        self.q_pool_score = nn.Linear(d, 1)

        self.log_sigma_mult = nn.Parameter(torch.tensor(math.log(0.55)))
        self.sal_temp = nn.Parameter(torch.tensor(2.0))

        self.slot_block = QueryAwareSlotBlock(d=d, n_heads=n_heads, d_ff=d_ff)

        self.out_ln = RMSNormFP32(d)
        self.out_proj = nn.Linear(d, d)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)
        self.out_gate = nn.Parameter(torch.full((d,), 0.05))

        self.slot_scale_head = nn.Linear(d, 1)
        nn.init.zeros_(self.slot_scale_head.weight)
        nn.init.zeros_(self.slot_scale_head.bias)

        # --- v9.2 New Modules (exact step-0 parity + unattenuated gradients) ---
        # P1a: Multi-Vector SmoothMaxSim + Top-3 Conjunction
        self.maxsim_gate = nn.Parameter(torch.tensor(0.0))
        self.maxsim_temp = nn.Parameter(torch.tensor(8.0))

        # P1b: Pre-CDF 1-Hop Query-to-Bank Cross-Attn + 2nd-pass MaxSim
        self.hop1_attn = PreCDFHopAttention(d=d, d_hop=d_sal_q, n_heads=4)
        self.hop1_gate = nn.Parameter(torch.tensor(0.0))

        # P2a: Per-Slot Adaptive Sharpness sigma_k (zero-meaned across slots)
        self.sigma_mlp = nn.Sequential(
            RMSNormFP32(d),
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.normal_(self.sigma_mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.sigma_mlp[-1].bias)

        # P3: ControlNet-style 2nd QueryAwareSlotBlock (slot2_gate=1.0, output projs zero-init)
        self.slot_block_2 = QueryAwareSlotBlock(d=d, n_heads=n_heads, d_ff=d_ff)
        self.slot2_gate = nn.Parameter(torch.ones(d))
        self._zero_init_slot_block_2_outputs()

    @torch.no_grad()
    def _zero_init_slot_block_2_outputs(self):
        nn.init.zeros_(self.slot_block_2.ctx_xattn.wo.weight)
        nn.init.zeros_(self.slot_block_2.qry_xattn.wo.weight)
        nn.init.zeros_(self.slot_block_2.sattn.wo.weight)
        nn.init.zeros_(self.slot_block_2.ff.w2.weight)

    @torch.no_grad()
    def prepare_v92_warmstart(self):
        """
        Ensures exact step-0 parity when warm-starting from v90_best_70.pt (where v9 gates were 0
        and slot_block_2 had random untrained weights) while unblocking all v9.2 gradient paths.
        """
        self.maxsim_gate.fill_(0.0)
        self.hop1_gate.fill_(0.0)
        nn.init.normal_(self.sigma_mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.sigma_mlp[-1].bias)
        self.slot2_gate.fill_(1.0)
        self._zero_init_slot_block_2_outputs()

    def legacy_new_and_gate_param_groups(self):
        gate_names = {"maxsim_gate", "maxsim_temp", "hop1_gate", "slot2_gate"}
        new_weight_prefixes = ("hop1_attn.", "sigma_mlp.", "slot_block_2.")
        legacy_p, new_w_p, new_g_p = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name in gate_names:
                new_g_p.append(p)
            elif any(name.startswith(pref) for pref in new_weight_prefixes):
                new_w_p.append(p)
            else:
                legacy_p.append(p)
        return legacy_p, new_w_p, new_g_p

    def load_from_v83(self, v83_state_dict: dict):
        missing, unexpected = self.load_state_dict(v83_state_dict, strict=False)
        return missing, unexpected

    def encode_bank(self, E_ctx: torch.Tensor, use_ckpt: bool = False):
        """Stage 1 (cacheable per chunk; chunk-local RoPE guarantees invariance at 10k-100k+)."""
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

        cs = self.chunk_size
        hl = self.halo
        out_chunks = []
        mid_windows = []
        mid_slots = []

        for s in range(0, L, cs):
            e = min(s + cs, L)
            left = max(0, s - hl)
            right = min(L, e + hl)
            if (left == s - hl) and (right == e + hl) and ((right - left) == (cs + 2 * hl)):
                mid_slots.append(len(out_chunks))
                mid_windows.append(x_norm[left:right])
                out_chunks.append(None)
            else:
                w = x_norm[left:right].unsqueeze(0)
                pos = torch.arange(right - left, device=E_ctx.device, dtype=torch.float32)
                if use_ckpt and self.training:
                    h_w = torch.utils.checkpoint.checkpoint(self.enc, w, pos, use_reentrant=False)[0]
                else:
                    h_w = self.enc(w, pos)[0]
                out_chunks.append(h_w[(s - left):(e - left)])

        if mid_windows:
            win_batch = torch.stack(mid_windows, dim=0)
            pos_mid = torch.arange(cs + 2 * hl, device=E_ctx.device, dtype=torch.float32)
            if use_ckpt and self.training:
                h_mid = torch.utils.checkpoint.checkpoint(self.enc, win_batch, pos_mid, use_reentrant=False)
            else:
                h_mid = self.enc(win_batch, pos_mid)
            for idx, slot in enumerate(mid_slots):
                out_chunks[slot] = h_mid[idx, hl:hl + cs]

        return torch.cat(out_chunks, dim=0), x_norm, token_rms

    def select_and_refine(
        self,
        H_ctx: torch.Tensor,
        x_norm: torch.Tensor,
        token_rms: torch.Tensor,
        E_query: torch.Tensor | None,
        keep_ratio: float,
        align_mult: int = 4,
        use_ckpt: bool = False,
        return_aux: bool = False,
    ):
        L, D = H_ctx.shape
        if keep_ratio >= 0.999 or L <= align_mult:
            out = (x_norm.float() * token_rms).to(H_ctx.dtype)
            if return_aux:
                return out, {"sal_score": torch.zeros(L, device=H_ctx.device), "sigma_mean": 0.55, "ipr_mean": 1.0}
            return out

        K_raw = int(round(L * keep_ratio))
        K = max(align_mult, int(round(K_raw / align_mult)) * align_mult)
        K = min(K, (L // align_mult) * align_mult)
        K = max(1, K)

        has_query = E_query is not None and E_query.shape[0] > 0
        if has_query:
            q_rms = E_query.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            qry_h = self.q_in_norm((E_query.float() / q_rms).to(H_ctx.dtype)).unsqueeze(0)  # [1, Lq, D]
            qw = F.softmax(self.q_pool_score(qry_h).float(), dim=1)                        # [1, Lq, 1]
            q_vec = (qw * qry_h.float()).sum(dim=1).to(H_ctx.dtype)                        # [1, D]
        else:
            qry_h = self.q_in_norm(self.null_query.to(H_ctx.dtype))
            qw = torch.full((1, qry_h.shape[1], 1), 1.0 / qry_h.shape[1], device=H_ctx.device, dtype=torch.float32)
            q_vec = qry_h.mean(dim=1)

        # Pre-CDF 1-Hop Query-to-Bank Cross-Attn
        q_bridge = self.hop1_attn(qry_h, H_ctx)  # [Lq, d_sal] FP32

        with torch.amp.autocast("cuda", enabled=False):
            h_sal = F.normalize(self.h_proj_sal(H_ctx).float(), dim=-1, eps=1e-6)          # [L, d_sal]
            q_sal_pool = F.normalize(self.q_proj_sal(q_vec).float(), dim=-1, eps=1e-6)     # [1, d_sal]
            q_match_legacy = (h_sal @ q_sal_pool.t()).squeeze(-1)                          # [L]

            # P1a: Multi-Vector SmoothMaxSim + Top-3 Conjunction
            q_sal_toks = F.normalize(self.q_proj_sal(qry_h[0]).float(), dim=-1, eps=1e-6)  # [Lq, d_sal]
            sim_mat = h_sal @ q_sal_toks.t()                                               # [L, Lq]
            qw_1d = qw[0, :, 0].clamp_min(1e-6)                                            # [Lq]
            temp_ms = self.maxsim_temp.float().clamp(2.0, 20.0)
            smooth_max = (torch.logsumexp(sim_mat * temp_ms + qw_1d.log()[None, :], dim=-1) / temp_ms)
            k_conj = min(3, sim_mat.shape[1])
            top_conj = torch.topk(sim_mat, k=k_conj, dim=-1).values.mean(dim=-1)
            q_match_ms = 0.65 * smooth_max + 0.35 * top_conj

            # P1b: 2nd-Pass Bridge MaxSim
            q_bridge_n = F.normalize(q_bridge, dim=-1, eps=1e-6)                           # [Lq, d_sal]
            sim_hop = h_sal @ q_bridge_n.t()                                               # [L, Lq]
            q_match_hop = torch.logsumexp(sim_hop * temp_ms + qw_1d.log()[None, :], dim=-1) / temp_ms

            # Z-score BEFORE blending so aligned signal is never cancelled by post-blend Jacobian
            z_leg = _zscore_1d(q_match_legacy)
            z_ms = _zscore_1d(q_match_ms)
            z_hop = _zscore_1d(q_match_hop)
            g_ms = torch.tanh(self.maxsim_gate.float())
            g_hop = 0.5 * torch.tanh(self.hop1_gate.float())
            q_centered = (1.0 - g_ms) * z_leg + g_ms * z_ms + g_hop * z_hop

            base_sal = _zscore_1d(self.base_sal_head(H_ctx).float().squeeze(-1))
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

            alloc = w_min + (1.0 - w_min) * torch.sigmoid(sal_score + tau)
            alloc = alloc * (float(K) / alloc.sum().clamp_min(1e-6))
            cdf_end = torch.cumsum(alloc, dim=0)
            cdf_l = cdf_end - 0.5 * alloc                                                  # [L] in (0, K)
            cdf_k = torch.arange(K, device=H_ctx.device, dtype=torch.float32) + 0.5        # [K]

            # Pass 1 (Coarse): legacy sigma_cdf
            sigma_global = torch.exp(self.log_sigma_mult.float()).clamp(0.25, 1.25)
            d_lin = torch.abs(cdf_k[:, None] - cdf_l[None, :])                             # [K, L]
            attn_coarse = F.softmax(-0.5 * (d_lin / sigma_global).pow(2), dim=-1)          # [K, L]

            # P2a: Per-Slot Adaptive Sharpness sigma_k (zero-meaned across slots)
            s_coarse_h = (attn_coarse @ H_ctx.float()).to(H_ctx.dtype)                     # [K, D]
            raw_ds = self.sigma_mlp(s_coarse_h).float()                                    # [K, 1]
            delta_log_sigma = (raw_ds - raw_ds.mean(dim=0, keepdim=True)).clamp(-1.5, 1.0)
            sigma_k = torch.exp(self.log_sigma_mult.float() + delta_log_sigma).clamp(self.sigma_min, self.sigma_max)

            dist2_fine = 0.5 * (d_lin / sigma_k).pow(2)                                    # [K, L] FP32
            attn_w = F.softmax(-dist2_fine, dim=-1)                                        # [K, L] FP32

            s_base = (attn_w @ x_norm.float()).to(H_ctx.dtype)                             # [K, D]
            rms_target = attn_w @ token_rms                                                # [K, 1] FP32

            pos_k = torch.arange(K, device=H_ctx.device, dtype=torch.float32)
            pos_l = cdf_l - 0.5

        s_in = s_base.unsqueeze(0)
        h_in = H_ctx.unsqueeze(0)
        if use_ckpt and self.training:
            s_1 = torch.utils.checkpoint.checkpoint(
                self.slot_block, s_in, h_in, qry_h, pos_k, pos_l, use_reentrant=False
            )
            s_2_delta = torch.utils.checkpoint.checkpoint(
                self.slot_block_2, s_1, h_in, qry_h, pos_k, pos_l, use_reentrant=False
            ) - s_1
        else:
            s_1 = self.slot_block(s_in, h_in, qry_h, pos_k, pos_l)
            s_2_delta = self.slot_block_2(s_1, h_in, qry_h, pos_k, pos_l) - s_1

        # P3: ControlNet-style 2nd QueryAwareSlotBlock (s_2_delta == 0 at step 0, slot2_gate == 1.0)
        s_out = s_1 + self.slot2_gate.to(s_1.dtype) * s_2_delta

        delta = self.out_proj(self.out_ln(s_out[0]))
        out_unit = s_base.float() + self.out_gate.float()[None, :] * delta.float()
        out_rms = out_unit.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        scale_adj = torch.exp(self.slot_scale_head(s_out[0]).float().clamp(-0.35, 0.35))
        out = (out_unit / out_rms) * rms_target * scale_adj

        if self.training and self.train_noise_std > 0.0:
            out = out + torch.randn_like(out) * (self.train_noise_std * rms_target)

        if return_aux:
            with torch.no_grad():
                ipr_mean = attn_w.pow(2).sum(dim=-1).mean()
                s2_rms = s_2_delta.float().pow(2).mean().sqrt()
            aux = {
                "sal_score": sal_score.detach(),
                "sigma_mean": sigma_k.mean().detach(),
                "sigma_min": sigma_k.min().detach(),
                "sigma_max": sigma_k.max().detach(),
                "ipr_mean": ipr_mean.detach(),
                "maxsim_g": g_ms.detach(),
                "hop1_g": g_hop.detach(),
                "slot2_abs": self.slot2_gate.detach().abs().mean(),
                "s2_rms": s2_rms.detach(),
            }
            return out, aux
        return out

    def forward(
        self,
        E_ctx: torch.Tensor,
        keep_ratio: float,
        E_query: torch.Tensor | None = None,
        use_ckpt: bool = False,
        return_aux: bool = False,
    ):
        H_ctx, x_norm, token_rms = self.encode_bank(E_ctx, use_ckpt=use_ckpt)
        return self.select_and_refine(
            H_ctx, x_norm, token_rms, E_query, keep_ratio, use_ckpt=use_ckpt, return_aux=return_aux
        )

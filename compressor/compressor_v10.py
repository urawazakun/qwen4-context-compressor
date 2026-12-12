import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("engine", "compressor", "training"):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from compressor_v83 import (
    apply_rope_1d,
    RMSNormFP32,
    SwiGLU,
    RoPEAttention,
    BankEncoderBlock,
    QueryAwareSlotBlock,
)
from compressor_v9 import PreCDFHopAttention, _zscore_1d


class CustomPLEHead(nn.Module):
    """
    Low-rank continuous Custom PLE generator for Qwen4-35B-A3B Layer-1 PLE (2048-dim).
    Maps compressed slot representations [K, 2048] -> [K, 2048] residual added onto
    Qwen4's baseline `ple.image_token_id` lookup before Layer-1 `ple_apply`.
    Zero-initialized output guarantees exact Step-0 parity with v92_kl200.
    """
    def __init__(self, d: int = 2048, r: int = 256, max_mag: float = 6.0):
        super().__init__()
        self.max_mag = max_mag
        self.norm = RMSNormFP32(d)
        self.down = nn.Linear(d, r, bias=False)
        self.up = nn.Linear(r, d, bias=False)
        self.gate = nn.Parameter(torch.ones(d))
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, s_out: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.down(self.norm(s_out)))
        raw = self.up(h).float() * self.gate.float()[None, :]
        return self.max_mag * torch.tanh(raw / self.max_mag)


class LoRAAdapter(nn.Module):
    """Lightweight rank-r zero-init LoRA adapter for weight-shared Stage-2 looping."""
    def __init__(self, d_in: int, d_out: int, r: int = 32):
        super().__init__()
        self.A = nn.Linear(d_in, r, bias=False)
        self.B = nn.Linear(r, d_out, bias=False)
        nn.init.normal_(self.A.weight, mean=0.0, std=1.0 / math.sqrt(d_in))
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))


def _rope_attn_causal_optional(
    attn: RoPEAttention,
    q_in: torch.Tensor,
    kv_in: torch.Tensor,
    pos_q: torch.Tensor | None = None,
    pos_k: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    B, Tq, _ = q_in.shape
    Tk = kv_in.shape[1]
    q = attn.wq(q_in).view(B, Tq, attn.n_heads, attn.d_h).transpose(1, 2)
    k = attn.wk(kv_in).view(B, Tk, attn.n_heads, attn.d_h).transpose(1, 2)
    v = attn.wv(kv_in).view(B, Tk, attn.n_heads, attn.d_h).transpose(1, 2)
    if pos_q is not None:
        q = apply_rope_1d(q, pos_q, base=attn.rope_base)
    if pos_k is not None:
        k = apply_rope_1d(k, pos_k, base=attn.rope_base)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    o = o.transpose(1, 2).contiguous().view(B, Tq, attn.d)
    return attn.wo(o)


def slot_isotropy_loss(comp_emb: torch.Tensor, tau_cos: float = 0.25) -> torch.Tensor:
    """Penalizes off-diagonal pairwise cosine similarity > tau_cos to prevent slot collapse."""
    K = comp_emb.shape[0]
    if K <= 1:
        return comp_emb.new_zeros((), dtype=torch.float32)
    u = F.normalize(comp_emb.float(), dim=-1, eps=1e-6)
    sim = u @ u.t()
    eye = torch.eye(K, device=comp_emb.device, dtype=torch.bool)
    off = sim.masked_fill(eye, 0.0)
    excess = F.relu(off.abs() - tau_cos)
    return excess.pow(2).sum() / float(K * (K - 1))


class Full2048CompressorV10(nn.Module):
    """
    All-In V10 Continuous Context Compressor for frozen Qwen4-35B-A3B (targeting -80% to -98% / 50x).
    Exact Step-0 warm-start parity with Full2048CompressorV9 (v92_kl200_best_kl80.pt / v92_latest.pt):
      1. Legacy V9 Core (162.40M): exact attribute names for strict=False loading.
      2. CustomPLEHead (+1.05M, zero-init): generates learned 2048-dim per-slot PLE deltas injected
         directly into Qwen4-35B Layer-1 `ple_apply` across all 4 Hyper-Connection streams.
      3. Awakened Query-Aware Routing + Sharp Needle Residual Bypass: unattenuated maxsim/hop1 +
         learnable raw-embedding bypass for high-salience needles.
      4. 2-Stage Hierarchical (5x Local -> up to 10x Global = 50x) + Weight-Shared Looped Stage-2
         (`T_2 = 2..3` recurrent iterations over `slot_block` + `slot_block_2` with Stage-2 LoRA r=32,
         step embeddings, anchor injection, Dual-Bank gist+needle seeding, and Causal Matryoshka
         self-attention on macro-slots). Zero-init loop gates guarantee clean Step-0 handoff.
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
        ple_rank: int = 256,
        s2_lora_r: int = 32,
        s2_max_loops: int = 4,
        s2_default_loops: int = 2,
        s2_trigger_ratio: float = 0.18,
    ):
        super().__init__()
        self.d = d
        self.d_sal_q = d_sal_q
        self.chunk_size = chunk_size
        self.halo = halo
        self.train_noise_std = train_noise_std
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.s2_max_loops = s2_max_loops
        self.s2_default_loops = s2_default_loops
        self.s2_trigger_ratio = s2_trigger_ratio

        # --- Legacy v8.3/v8.4/v9.2 modules (exact attribute names for strict=False load) ---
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

        # v9.2 modules
        self.maxsim_gate = nn.Parameter(torch.tensor(0.0))
        self.maxsim_temp = nn.Parameter(torch.tensor(8.0))
        self.hop1_attn = PreCDFHopAttention(d=d, d_hop=d_sal_q, n_heads=4)
        self.hop1_gate = nn.Parameter(torch.tensor(0.0))

        self.sigma_mlp = nn.Sequential(
            RMSNormFP32(d),
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.normal_(self.sigma_mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.sigma_mlp[-1].bias)

        self.slot_block_2 = QueryAwareSlotBlock(d=d, n_heads=n_heads, d_ff=d_ff)
        self.slot2_gate = nn.Parameter(torch.ones(d))

        # --- V10 Upgrade 1: Custom Continuous PLE Head (+1.05M, zero-init) ---
        self.custom_ple = CustomPLEHead(d=d, r=ple_rank, max_mag=6.0)

        # --- V10 Upgrade 2: Stage-2 Hierarchical Dual-Bank + Weight-Shared Looped Refiner ---
        self.s2_sal_head = nn.Sequential(
            RMSNormFP32(d),
            nn.Linear(d, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.s2_sal_head[-1].weight)
        nn.init.zeros_(self.s2_sal_head[-1].bias)

        self.s2_q_sal = nn.Linear(d, d_sal_q, bias=False)
        self.s2_u_sal = nn.Linear(d, d_sal_q, bias=False)
        self.s2_q_gate = nn.Parameter(torch.tensor(0.25))
        self.s2_log_sigma_gist = nn.Parameter(torch.tensor(math.log(0.65)))
        self.s2_log_sigma_needle = nn.Parameter(torch.tensor(math.log(0.28)))

        # Step embeddings + anchor & loop residual gates (all zero-init for Step-0 parity)
        self.s2_step_emb = nn.Parameter(torch.zeros(s2_max_loops, d))
        self.s2_anchor_gate = nn.Parameter(torch.zeros(s2_max_loops, d))
        self.s2_loop_gate = nn.Parameter(torch.zeros(s2_max_loops, d))
        # Lightweight Stage-2 specialization LoRA applied on top of weight-shared slot_block_1/2
        self.s2_lora_in = LoRAAdapter(d, d, r=s2_lora_r)
        self.s2_lora_out = LoRAAdapter(d, d, r=s2_lora_r)
        self.s2_out_norm = RMSNormFP32(d)
        self.s2_out_gate = nn.Parameter(torch.zeros(d))

        # Sharp needle verbatim residual bypass gate (zero-init)
        self.needle_bypass_gate = nn.Parameter(torch.tensor(0.0))

    def param_groups_v10(self):
        """Split params into legacy V9 weights, V10 new weights, and V10/V9 gates (wd=0)."""
        gate_exact = {
            "maxsim_gate", "maxsim_temp", "hop1_gate", "slot2_gate",
            "s2_q_gate", "s2_log_sigma_gist", "s2_log_sigma_needle",
            "s2_step_emb", "s2_anchor_gate", "s2_loop_gate", "s2_out_gate",
            "needle_bypass_gate", "custom_ple.gate",
        }
        v10_prefixes = ("custom_ple.", "s2_")
        legacy_p, v10_w_p, gate_p = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name in gate_exact:
                gate_p.append(p)
            elif any(name.startswith(pref) for pref in v10_prefixes):
                v10_w_p.append(p)
            else:
                legacy_p.append(p)
        return legacy_p, v10_w_p, gate_p

    def load_from_v9(self, v9_state_dict: dict):
        fp32_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in v9_state_dict.items()}
        return self.load_state_dict(fp32_sd, strict=False)

    def encode_bank(self, E_ctx: torch.Tensor, use_ckpt: bool = False, max_mid_batch: int = 8):
        """Stage 1 (cacheable per chunk; bounded mid-window batching for L=8K..16K on V100 SM70)."""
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
            pos_mid = torch.arange(cs + 2 * hl, device=E_ctx.device, dtype=torch.float32)
            for b0 in range(0, len(mid_windows), max_mid_batch):
                win_batch = torch.stack(mid_windows[b0:b0 + max_mid_batch], dim=0)
                if use_ckpt and self.training:
                    h_mid = torch.utils.checkpoint.checkpoint(self.enc, win_batch, pos_mid, use_reentrant=False)
                else:
                    h_mid = self.enc(win_batch, pos_mid)
                for j, slot in enumerate(mid_slots[b0:b0 + max_mid_batch]):
                    out_chunks[slot] = h_mid[j, hl:hl + cs]

        return torch.cat(out_chunks, dim=0), x_norm, token_rms

    def _run_slot_block_causal(
        self,
        blk: QueryAwareSlotBlock,
        slots: torch.Tensor,
        ctx_h: torch.Tensor,
        qry_h: torch.Tensor,
        pos_k: torch.Tensor,
        pos_l: torch.Tensor,
    ) -> torch.Tensor:
        """Runs a weight-shared QueryAwareSlotBlock with Causal Self-Attention for Matryoshka ordering."""
        slots = slots + blk.ctx_xattn(blk.n_q1(slots), blk.n_kv1(ctx_h), pos_q=pos_k, pos_k=pos_l)
        slots = slots + blk.qry_gate.to(slots.dtype) * blk.qry_xattn(
            blk.n_q_qry(slots), blk.n_kv_qry(qry_h), pos_q=None, pos_k=None
        )
        ns = blk.n_s(slots)
        slots = slots + _rope_attn_causal_optional(blk.sattn, ns, ns, pos_q=pos_k, pos_k=pos_k, is_causal=True)
        slots = slots + blk.ff(blk.n_ff(slots))
        return slots

    def _stage2_hierarchical_loop(
        self,
        U: torch.Tensor,          # [M1, D] micro-slots (already normalized scale)
        U_rms: torch.Tensor,      # [M1, 1] FP32
        qry_h: torch.Tensor,      # [1, Lq, D]
        q_vec: torch.Tensor,      # [1, D]
        has_query: bool,
        M2: int,
        n_loops: int,
        use_ckpt: bool,
    ):
        """
        Stage 2: Dual-Bank (50% Global Gist + 50% Sharp Needles, chronologically ordered)
        + Weight-Shared Looped `slot_block_1/2` with Causal Matryoshka self-attention.
        """
        M1, D = U.shape
        U_unit = (U.float() / U_rms.clamp_min(1e-6)).to(U.dtype)

        with torch.amp.autocast("cuda", enabled=False):
            # Score every Stage-1 micro-slot
            base_s2 = self.s2_sal_head(U_unit).float().squeeze(-1)  # [M1]
            u_sal = F.normalize(self.s2_u_sal(U_unit).float(), dim=-1, eps=1e-6)
            q_sal = F.normalize(self.s2_q_sal(q_vec).float(), dim=-1, eps=1e-6)
            q_s2 = _zscore_1d((u_sal @ q_sal.t()).squeeze(-1))
            base_s2_c = (base_s2 - base_s2.mean()) / base_s2.std().clamp_min(1.0)
            sal2 = base_s2_c + (torch.tanh(self.s2_q_gate.float()) if has_query else 0.15) * q_s2

            # Dual-Bank allocation: Bank A (Global Gist) + Bank B (Sharp Needles)
            M2_a = max(1, M2 // 2)
            M2_b = max(1, M2 - M2_a)
            pos_u = torch.arange(M1, device=U.device, dtype=torch.float32)

            # Bank A: uniform global gist centers across [0, M1)
            centers_a = torch.linspace(0.5, max(0.5, float(M1) - 0.5), M2_a, device=U.device)
            sig_a = torch.exp(self.s2_log_sigma_gist.float()).clamp(0.25, 2.0) * max(1.0, float(M1) / float(M2_a))
            w_a = F.softmax(-0.5 * ((centers_a[:, None] - pos_u[None, :]) / sig_a).pow(2), dim=-1)  # [M2_a, M1]

            # Bank B: Top-M2_b sharp needles selected by salience, kept in chronological order!
            top_idx = torch.topk(sal2, k=min(M2_b, M1), dim=0).indices
            top_idx, _ = torch.sort(top_idx)
            centers_b = top_idx.float()
            sig_b = torch.exp(self.s2_log_sigma_needle.float()).clamp(0.12, 1.0)
            # Differentiable salience-modulated sharp gather
            logits_b = -0.5 * ((centers_b[:, None] - pos_u[None, :]) / sig_b).pow(2) + 0.35 * sal2[None, :]
            w_b = F.softmax(logits_b, dim=-1)  # [M2_b, M1]

            # Merge & sort chronologically so causal Qwen4 sees natural document order
            all_centers = torch.cat([centers_a, centers_b], dim=0)
            all_w = torch.cat([w_a, w_b], dim=0)
            order = torch.argsort(all_centers)
            attn_s2 = all_w[order]  # [M2, M1]

            s0_unit = (attn_s2 @ U_unit.float()).to(U.dtype)  # [M2, D]
            rms_s2 = attn_s2 @ U_rms                          # [M2, 1]
            pos_k2 = torch.arange(M2, device=U.device, dtype=torch.float32)
            pos_l2 = torch.linspace(0.0, max(1.0, float(M2) - 1.0), M1, device=U.device)

        # Weight-shared recurrent refinement loop (T_2 iterations)
        s = s0_unit.unsqueeze(0)
        s_anchor = s
        u_in = U_unit.unsqueeze(0)
        n_iters = max(1, min(int(n_loops), self.s2_max_loops))

        for t in range(n_iters):
            a_g = torch.tanh(self.s2_anchor_gate[t]).to(s.dtype)
            l_g = torch.tanh(self.s2_loop_gate[t]).to(s.dtype)
            s_step = s + a_g * s_anchor + self.s2_step_emb[t].to(s.dtype)
            s_step = s_step + self.s2_lora_in(s_step)

            if use_ckpt and self.training:
                h1 = torch.utils.checkpoint.checkpoint(
                    self._run_slot_block_causal, self.slot_block, s_step, u_in, qry_h, pos_k2, pos_l2, use_reentrant=False
                )
                h2_delta = torch.utils.checkpoint.checkpoint(
                    self._run_slot_block_causal, self.slot_block_2, h1, u_in, qry_h, pos_k2, pos_l2, use_reentrant=False
                ) - h1
            else:
                h1 = self._run_slot_block_causal(self.slot_block, s_step, u_in, qry_h, pos_k2, pos_l2)
                h2_delta = self._run_slot_block_causal(self.slot_block_2, h1, u_in, qry_h, pos_k2, pos_l2) - h1

            h_next = h1 + self.slot2_gate.to(h1.dtype) * h2_delta
            h_next = h_next + self.s2_lora_out(h_next)
            s = s + l_g * (h_next - s_step)

        s_final = s[0]
        out_unit = s_final.float() + torch.tanh(self.s2_out_gate.float())[None, :] * self.s2_out_norm(s_final - s0_unit).float()
        out_rms = out_unit.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        out = (out_unit / out_rms) * rms_s2
        ple_delta = self.custom_ple(s_final)
        return out, ple_delta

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
        return_ple: bool = True,
        s2_loops: int | None = None,
    ):
        L, D = H_ctx.shape
        if keep_ratio >= 0.999 or L <= align_mult:
            out = (x_norm.float() * token_rms).to(H_ctx.dtype)
            ple_zero = torch.zeros_like(out, dtype=torch.float32)
            if return_aux:
                aux = {"sal_score": torch.zeros(L, device=H_ctx.device), "sigma_mean": 0.55, "ipr_mean": 1.0, "used_s2": 0}
                return (out, ple_zero, aux) if return_ple else (out, aux)
            return (out, ple_zero) if return_ple else out

        # Determine whether to trigger 2-Stage Hierarchical Looped compression
        use_stage2 = (keep_ratio <= self.s2_trigger_ratio) and (L >= 64)
        if use_stage2:
            s1_ratio = 0.20
            M2_raw = int(round(L * keep_ratio))
            M2 = max(align_mult, int(round(M2_raw / align_mult)) * align_mult)
            K_s1_raw = int(round(L * s1_ratio))
            K = max(M2 * 2, align_mult, int(round(K_s1_raw / align_mult)) * align_mult)
            K = min(K, (L // align_mult) * align_mult)
            if K <= M2:
                use_stage2 = False
                K = M2
        else:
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
            qw = torch.full((1, qry_h.shape[1], 1), 1.0 / qry_h.shape[1], device=H_ctx.device, dtype=torch.float32)
            q_vec = qry_h.mean(dim=1)

        q_bridge = self.hop1_attn(qry_h, H_ctx)

        with torch.amp.autocast("cuda", enabled=False):
            h_sal = F.normalize(self.h_proj_sal(H_ctx).float(), dim=-1, eps=1e-6)
            q_sal_pool = F.normalize(self.q_proj_sal(q_vec).float(), dim=-1, eps=1e-6)
            q_match_legacy = (h_sal @ q_sal_pool.t()).squeeze(-1)

            q_sal_toks = F.normalize(self.q_proj_sal(qry_h[0]).float(), dim=-1, eps=1e-6)
            sim_mat = h_sal @ q_sal_toks.t()
            qw_1d = qw[0, :, 0].clamp_min(1e-6)
            temp_ms = self.maxsim_temp.float().clamp(2.0, 20.0)
            smooth_max = (torch.logsumexp(sim_mat * temp_ms + qw_1d.log()[None, :], dim=-1) / temp_ms)
            k_conj = min(3, sim_mat.shape[1])
            top_conj = torch.topk(sim_mat, k=k_conj, dim=-1).values.mean(dim=-1)
            q_match_ms = 0.65 * smooth_max + 0.35 * top_conj

            q_bridge_n = F.normalize(q_bridge, dim=-1, eps=1e-6)
            sim_hop = h_sal @ q_bridge_n.t()
            q_match_hop = torch.logsumexp(sim_hop * temp_ms + qw_1d.log()[None, :], dim=-1) / temp_ms

            z_leg = _zscore_1d(q_match_legacy)
            z_ms = _zscore_1d(q_match_ms)
            z_hop = _zscore_1d(q_match_hop)
            g_ms = torch.tanh(self.maxsim_gate.float())
            g_hop = 0.5 * torch.tanh(self.hop1_gate.float())
            q_centered = (1.0 - g_ms) * z_leg + g_ms * z_ms + g_hop * z_hop

            base_sal = _zscore_1d(self.base_sal_head(H_ctx).float().squeeze(-1))
            q_w = 0.65 if has_query else 0.35
            sal_score = self.sal_temp.float().clamp(0.5, 6.0) * ((1.0 - q_w) * base_sal + q_w * q_centered)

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
            cdf_l = cdf_end - 0.5 * alloc
            cdf_k = torch.arange(K, device=H_ctx.device, dtype=torch.float32) + 0.5

            sigma_global = torch.exp(self.log_sigma_mult.float()).clamp(0.25, 1.25)
            d_lin = torch.abs(cdf_k[:, None] - cdf_l[None, :])
            attn_coarse = F.softmax(-0.5 * (d_lin / sigma_global).pow(2), dim=-1)

            s_coarse_h = (attn_coarse @ H_ctx.float()).to(H_ctx.dtype)
            raw_ds = self.sigma_mlp(s_coarse_h).float()
            delta_log_sigma = (raw_ds - raw_ds.mean(dim=0, keepdim=True)).clamp(-1.5, 1.0)
            sigma_k = torch.exp(self.log_sigma_mult.float() + delta_log_sigma).clamp(self.sigma_min, self.sigma_max)

            dist2_fine = 0.5 * (d_lin / sigma_k).pow(2)
            attn_w = F.softmax(-dist2_fine, dim=-1)

            s_base = (attn_w @ x_norm.float()).to(H_ctx.dtype)
            rms_target = attn_w @ token_rms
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

        s_out = s_1 + self.slot2_gate.to(s_1.dtype) * s_2_delta
        delta = self.out_proj(self.out_ln(s_out[0]))

        # Needle verbatim residual bypass (zero-init at Step 0)
        ipr_slot = attn_w.pow(2).sum(dim=-1, keepdim=True)  # [K, 1] in (0, 1]
        # Note: exact Step-0 parity: subtract baseline when gate==0
        bypass_eff = torch.tanh(self.needle_bypass_gate.float()).clamp_min(0.0) * ipr_slot
        eff_gate = self.out_gate.float()[None, :] * (1.0 - 0.5 * bypass_eff)

        out_unit = s_base.float() + eff_gate * delta.float()
        out_rms = out_unit.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        scale_adj = torch.exp(self.slot_scale_head(s_out[0]).float().clamp(-0.35, 0.35))
        out_s1 = (out_unit / out_rms) * rms_target * scale_adj

        if use_stage2:
            n_l = self.s2_default_loops if s2_loops is None else s2_loops
            out, ple_delta = self._stage2_hierarchical_loop(
                out_s1, rms_target, qry_h, q_vec, has_query, M2=M2, n_loops=n_l, use_ckpt=use_ckpt
            )
        else:
            out = out_s1
            ple_delta = self.custom_ple(s_out[0])

        if self.training and self.train_noise_std > 0.0:
            out_r = out.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            out = out + torch.randn_like(out) * (self.train_noise_std * out_r)

        if return_aux:
            with torch.no_grad():
                ipr_mean = ipr_slot.mean()
                s2_rms = s_2_delta.float().pow(2).mean().sqrt()
                ple_rms = ple_delta.float().pow(2).mean().sqrt()
                loop_g_abs = self.s2_loop_gate.detach().abs().mean()
            aux = {
                "sal_score": sal_score.detach(),
                "sigma_mean": sigma_k.mean().detach(),
                "ipr_mean": ipr_mean.detach(),
                "maxsim_g": g_ms.detach(),
                "hop1_g": g_hop.detach(),
                "s2_rms": s2_rms.detach(),
                "ple_rms": ple_rms.detach(),
                "loop_g": loop_g_abs.detach(),
                "used_s2": int(use_stage2),
            }
            return (out, ple_delta, aux) if return_ple else (out, aux)
        return (out, ple_delta) if return_ple else out

    def forward(
        self,
        E_ctx: torch.Tensor,
        keep_ratio: float,
        E_query: torch.Tensor | None = None,
        use_ckpt: bool = False,
        return_aux: bool = False,
        return_ple: bool = True,
        s2_loops: int | None = None,
    ):
        H_ctx, x_norm, token_rms = self.encode_bank(E_ctx, use_ckpt=use_ckpt)
        return self.select_and_refine(
            H_ctx, x_norm, token_rms, E_query, keep_ratio,
            use_ckpt=use_ckpt, return_aux=return_aux, return_ple=return_ple, s2_loops=s2_loops,
        )

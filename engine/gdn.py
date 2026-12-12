"""Chunked gated delta rule in pure PyTorch (trainable), after Hugging Face transformers'
models/qwen3_next/modeling_qwen3_next.py torch_chunk_gated_delta_rule (Apache-2.0).

Optimized v8.4:
- Batched FP32 cuBLAS TRSM solving (I + L) X = [v_beta, k_beta * exp(g)]
- Permutes once to (N, BH, C, D) contiguous for zero-copy chunk slicing
- Hoists inter-chunk & intra-chunk matmuls outside the loop in FP16 Tensor Cores
- # plain eager (deterministic saved-tensor order under checkpoint use_reentrant=False) recurrence with FP32 state accumulation + FP16 TC bmm
"""
import torch
import torch.nn.functional as F

_GDN_MASK_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


# plain eager (deterministic saved-tensor order under checkpoint use_reentrant=False)
def _gdn_recurrence_fp16tc(
    k_cumdecay: torch.Tensor,   # [N, BH, C, Dk] fp16
    k_decay_t: torch.Tensor,    # [N, BH, Dk, C] fp16
    v_all: torch.Tensor,        # [N, BH, C, Dv] fp32
    g_last_exp: torch.Tensor,   # [N, BH, 1, 1]  fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    N = k_cumdecay.shape[0]
    BH = k_cumdecay.shape[1]
    Dk = k_cumdecay.shape[3]
    Dv = v_all.shape[3]
    state = torch.zeros((BH, Dk, Dv), dtype=torch.float32, device=v_all.device)
    states = torch.empty((N, BH, Dk, Dv), dtype=torch.float16, device=v_all.device)
    v_news = torch.empty_like(v_all)
    for i in range(N):
        st_h = state.to(torch.float16)
        states[i] = st_h
        v_prime = torch.bmm(k_cumdecay[i], st_h).to(torch.float32)
        v_new = v_all[i] - v_prime
        v_news[i] = v_new
        state = state * g_last_exp[i] + torch.bmm(k_decay_t[i], v_new.to(torch.float16)).to(torch.float32)
    return states, v_news


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size: int = 64):
    initial_dtype = query.dtype
    with torch.amp.autocast("cuda", enabled=False):
        q, k, v, beta_f, g_f = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
        B, H, T, Dk = k.shape
        Dv = v.shape[-1]
        BH = B * H
        pad_size = (chunk_size - T % chunk_size) % chunk_size
        if pad_size:
            q = F.pad(q, (0, 0, 0, pad_size))
            k = F.pad(k, (0, 0, 0, pad_size))
            v = F.pad(v, (0, 0, 0, pad_size))
            beta_f = F.pad(beta_f, (0, pad_size))
            g_f = F.pad(g_f, (0, pad_size))
        N = (T + pad_size) // chunk_size
        q = q * (1.0 / (Dk ** 0.5))

        v_beta = v * beta_f.unsqueeze(-1)
        k_beta = k * beta_f.unsqueeze(-1)
        q = q.reshape(BH, N, chunk_size, Dk)
        k = k.reshape(BH, N, chunk_size, Dk)
        k_beta = k_beta.reshape(BH, N, chunk_size, Dk)
        v_beta = v_beta.reshape(BH, N, chunk_size, Dv)
        g_f = g_f.reshape(BH, N, chunk_size).cumsum(dim=-1)

        mkey = (q.device, chunk_size)
        masks = _GDN_MASK_CACHE.get(mkey)
        if masks is None:
            mask0 = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
            mask1 = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
            masks = (mask0, mask1)
            _GDN_MASK_CACHE[mkey] = masks
        else:
            mask0, mask1 = masks

        decay_mask = ((g_f.unsqueeze(-1) - g_f.unsqueeze(-2)).tril().exp()).tril()
        kk = torch.matmul(k_beta.half(), k.half().transpose(-1, -2)).float()
        L = (kk * decay_mask).masked_fill(mask0, 0.0)
        rhs = torch.cat([v_beta, k_beta * g_f.exp().unsqueeze(-1)], dim=-1)
        sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        v_sol, k_cumdecay = sol.split([Dv, Dk], dim=-1)

        k_cumdecay_n = k_cumdecay.transpose(0, 1).contiguous().half()
        v_n = v_sol.transpose(0, 1).contiguous()
        g_last = g_f[:, :, -1]
        g_last_exp = g_last.exp().transpose(0, 1).contiguous().unsqueeze(-1).unsqueeze(-1)
        k_decay = k * (g_last.unsqueeze(-1) - g_f).exp().unsqueeze(-1)
        k_decay_t = k_decay.permute(1, 0, 3, 2).contiguous().half()

        states, v_news = _gdn_recurrence_fp16tc(k_cumdecay_n, k_decay_t, v_n, g_last_exp)

        q_n = q.transpose(0, 1)
        k_n = k.transpose(0, 1)
        g_n = g_f.transpose(0, 1)
        dm_n = decay_mask.transpose(0, 1)

        q_exp = (q_n * g_n.exp().unsqueeze(-1)).half()
        inter = torch.matmul(q_exp, states).float()
        attn = (torch.matmul(q_n.half(), k_n.half().transpose(-1, -2)).float() * dm_n).masked_fill(mask1, 0.0)
        intra = torch.matmul(attn.half(), v_news.half()).float()
        out = (inter + intra).transpose(0, 1).reshape(B, H, N * chunk_size, Dv)[:, :, :T]
    return out.transpose(1, 2).contiguous().to(initial_dtype)


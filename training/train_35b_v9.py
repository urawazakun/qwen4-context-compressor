import os, sys, time, math, json, glob, random, gc, argparse
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.8"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("engine", "compressor", "training"):
    _p = os.path.join(_REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
from q4gguf import GGUFModel
from q4model import Q4Config, Q4Model, ple_rows as _ple_rows
from tokenizer_compat import tokenizer
from compressor_v9 import Full2048CompressorV9
from train_35b_v84_bp import (
    atomic_save,
    load_val_40,
    eval_val_packed,
)

LAB      = os.environ.get("QWEN4_WORK_DIR", os.path.join(_REPO_ROOT, "work"))
E2E_DIR  = os.environ.get("QWEN4_RUN_DIR", os.path.join(LAB, "runs"))
PREBAKE_DEFAULT = os.environ.get("QWEN4_PREBAKE_DIR", os.path.join(LAB, "data", "prebake_top128"))
FIRST    = os.environ.get("QWEN4_TRUNK_GGUF", "./models/qwen4-35b-a3b-iq2xxs-trunk40.gguf")
PLE_FILE = os.environ.get("QWEN4_PLE_GGUF", "./models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf")

# Symmetric QSA layers (5 on G0, 5 on G1 with split_at=20)
UNCKPT_QSA = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
UNCKPT_GDN_2 = {18, 20}


def select_unckpt_layers(T_orig: int, safe_mode: bool = False) -> set[int]:
    if safe_mode or T_orig > 1000:
        return UNCKPT_QSA
    return UNCKPT_QSA | UNCKPT_GDN_2


def per_seq_sparse_top128_kd_ce_loss(
    mixed_all: torch.Tensor,
    output_layer: nn.Module,
    top_idx: torch.Tensor,
    top_val: torch.Tensor,
    lse_T: torch.Tensor,
    y_tgt: torch.Tensor,
    seq_id: torch.Tensor,
    is_cont_seq: torch.Tensor,
    T_kd: float = 1.25,
    chunk_toks: int = 128,
    qa_w_kd: float = 0.4,
    qa_w_ce: float = 0.6,
):
    """
    Computes exact log-domain sparse Top-128 KD + CE per token in chunks, then reduces to
    PER-SEQUENCE means [B] so 96-tok Cont sequences never drown 3-tok QA sequences.
    """
    N = mixed_all.shape[0]
    B = is_cont_seq.shape[0]
    dev = mixed_all.device
    cm_tok = is_cont_seq[seq_id]

    seq_loss = torch.zeros(B, dtype=torch.float32, device=dev)
    seq_kd = torch.zeros(B, dtype=torch.float32, device=dev)
    seq_ce = torch.zeros(B, dtype=torch.float32, device=dev)

    for s in range(0, N, chunk_toks):
        e = min(s + chunk_toks, N)
        s_log = output_layer(mixed_all[s:e]).float()
        ti = top_idx[s:e].long()
        tv = top_val[s:e].float()
        t_lse = lse_T[s:e].float()
        cm = cm_tok[s:e]
        sid = seq_id[s:e]

        t_logp_top = (tv / T_kd) - t_lse[:, None]
        t_p_top = t_logp_top.exp()
        t_p_tail = (1.0 - t_p_top.sum(dim=-1)).clamp(min=1e-7, max=1.0)
        t_logp_tail = t_p_tail.log()

        s_log_T = s_log / T_kd
        s_lse = torch.logsumexp(s_log_T, dim=-1)
        s_logp_top = s_log_T.gather(-1, ti) - s_lse[:, None]
        s_log_tail_in = s_log_T.scatter(-1, ti, float("-inf"))
        s_logp_tail = (torch.logsumexp(s_log_tail_in, dim=-1) - s_lse).clamp(min=-30.0, max=0.0)

        kl_top = (t_p_top * (t_logp_top - s_logp_top)).sum(dim=-1)
        kl_tail = t_p_tail * (t_logp_tail - s_logp_tail)
        kd_tok = (kl_top + kl_tail).clamp_min(0.0) * (T_kd * T_kd)
        ce_tok = F.cross_entropy(s_log, y_tgt[s:e], reduction="none")

        w_kd = torch.where(cm, 1.0, qa_w_kd)
        w_ce = torch.where(cm, 0.0, qa_w_ce)
        tok_l = w_kd * kd_tok + w_ce * ce_tok

        seq_loss = seq_loss.scatter_add(0, sid, tok_l)
        seq_kd = seq_kd.scatter_add(0, sid, kd_tok.detach())
        seq_ce = seq_ce.scatter_add(0, sid, ce_tok.detach())

    seq_n = torch.bincount(seq_id, minlength=B).clamp_min(1).to(torch.float32)
    return seq_loss / seq_n, seq_kd / seq_n, seq_ce / seq_n


def per_seq_hid_align_loss(s_mixed: torch.Tensor, t_hid: torch.Tensor, seq_id: torch.Tensor, B: int) -> torch.Tensor:
    s_n = F.normalize(s_mixed.float(), dim=-1, eps=1e-6)
    t_n = F.normalize(t_hid.float(), dim=-1, eps=1e-6)
    cos_l = 1.0 - (s_n * t_n).sum(dim=-1)
    per_tok = (1.0 + 1.0 / float(s_mixed.shape[-1])) * cos_l
    seq_hid = torch.zeros(B, dtype=torch.float32, device=s_mixed.device)
    seq_hid = seq_hid.scatter_add(0, seq_id, per_tok)
    seq_n = torch.bincount(seq_id, minlength=B).clamp_min(1).to(torch.float32)
    return seq_hid / seq_n


def get_alpha_hid(step: int, warm_started: bool = True) -> float:
    if warm_started:
        p = min(1.0, max(0.0, step / 1000.0))
        return 0.10 - 0.08 * p  # 0.10 -> 0.02 over 1000 steps
    p = min(1.0, max(0.0, step / 2000.0))
    return 0.40 - 0.35 * p


def get_wsd_mult(step: int, warmup: int, decay_start: int | None, decay_steps: int, min_mult: float = 0.05) -> float:
    if step <= warmup:
        return step / float(max(1, warmup))
    if decay_start is not None and step > decay_start:
        prog = min(1.0, (step - decay_start) / float(max(1, decay_steps)))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return 1.0


def get_legacy_mult(step: int, freeze_steps: int, ramp_steps: int, decay_start: int | None, decay_steps: int, min_mult: float = 0.05) -> float:
    if step <= freeze_steps:
        return 0.0
    if step <= freeze_steps + ramp_steps:
        prog = (step - freeze_steps) / float(max(1, ramp_steps))
        return 0.5 * (1.0 - math.cos(math.pi * prog))
    if decay_start is not None and step > decay_start:
        prog = min(1.0, (step - decay_start) / float(max(1, decay_steps)))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return 1.0


def sample_k_high() -> float:
    u = random.random()
    if u < 0.65: return 0.30
    if u < 0.90: return 0.50
    return round(random.uniform(0.35, 0.55), 3)


def sample_k_low() -> float:
    u = random.random()
    if u < 0.70: return 0.20
    if u < 0.90: return 0.15
    return round(random.uniform(0.18, 0.28), 3)


def sample_ratio_pair_v92() -> tuple[float, float]:
    u = random.random()
    if u < 0.50: return (0.30, 0.20)
    if u < 0.75: return (0.50, 0.20)
    if u < 0.90: return (0.30, 0.15)
    return (round(random.uniform(0.35, 0.60), 3), round(random.uniform(0.18, 0.28), 3))


class PrebakeShardSampler:
    """Loads all prebake shards into RAM once, filters ultra-short QA ctx (<128), provides stratified LPT packing."""
    def __init__(self, shard_dir: str, min_qa_ctx: int = 128):
        self.paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.pt")))
        self.qa_pool = []
        self.cont_pool = []
        self.qa_pos = 0
        self.cont_pos = 0
        dropped_short = 0
        if self.paths:
            t0 = time.time()
            for sp in self.paths:
                blob = torch.load(sp, map_location="cpu", weights_only=False)
                for rec in blob["records"]:
                    rec.pop("lse_1", None)
                    rec.pop("teacher_ce", None)
                    if rec.get("is_cont", False):
                        self.cont_pool.append(rec)
                    else:
                        if len(rec["ctx_ids"]) < min_qa_ctx:
                            dropped_short += 1
                            continue
                        self.qa_pool.append(rec)
            random.shuffle(self.qa_pool)
            random.shuffle(self.cont_pool)
            print(
                f"[V92] Preloaded {len(self.paths)} shards into RAM in {time.time()-t0:.1f}s "
                f"(qa={len(self.qa_pool)}, cont={len(self.cont_pool)}, dropped_short_qa={dropped_short})",
                flush=True,
            )

    def available(self) -> bool:
        return (len(self.qa_pool) + len(self.cont_pool)) > 0

    def _draw_from(self, is_cont: bool):
        pool = self.cont_pool if is_cont else self.qa_pool
        if not pool:
            pool = self.qa_pool if is_cont else self.cont_pool
            is_cont = not is_cont
        if is_cont:
            if self.cont_pos >= len(self.cont_pool):
                random.shuffle(self.cont_pool)
                self.cont_pos = 0
            rec = self.cont_pool[self.cont_pos]
            self.cont_pos += 1
            return rec
        else:
            if self.qa_pos >= len(self.qa_pool):
                random.shuffle(self.qa_pool)
                self.qa_pos = 0
            rec = self.qa_pool[self.qa_pos]
            self.qa_pos += 1
            return rec

    def sample_macro_packs(
        self,
        macro_seqs: int = 12,
        max_pack_toks: int = 1600,
        b_max: int = 6,
        n_cont_fixed: int = 2,
    ):
        """
        Deterministic stratified sampling (e.g. 10 QA + 2 Cont) with 50/50 paired k_high / k_low
        across BOTH QA and Cont, packed via Least-Loaded-Bin (LPT) to minimize peak VRAM and keep pk=2.
        """
        n_c = min(n_cont_fixed, macro_seqs) if self.cont_pool else 0
        n_q = macro_seqs - n_c
        items = []
        for i in range(n_c):
            kr = sample_k_high() if (i % 2 == 0) else sample_k_low()
            items.append((kr, self._draw_from(True)))
        for i in range(n_q):
            kr = sample_k_high() if (i % 2 == 0) else sample_k_low()
            items.append((kr, self._draw_from(False)))

        def est_len(pair):
            kr, r = pair
            return len(r["prefix_ids"]) + max(4, int(round(len(r["ctx_ids"]) * kr))) + len(r["suffix_ids"])

        items_sorted = sorted(items, key=est_len, reverse=True)
        tot_est = sum(est_len(p) for p in items_sorted)
        target_pk = max(math.ceil(len(items_sorted) / float(b_max)), math.ceil(tot_est / float(max_pack_toks)))
        packs: list[list] = [[] for _ in range(target_pk)]
        pack_toks: list[int] = [0 for _ in range(target_pk)]

        for pair in items_sorted:
            L = est_len(pair)
            # LPT: pick the least-loaded eligible bin
            best_pi = -1
            best_load = 10**9
            for pi in range(len(packs)):
                if len(packs[pi]) < b_max and (pack_toks[pi] + L) <= max_pack_toks:
                    if pack_toks[pi] < best_load:
                        best_load = pack_toks[pi]
                        best_pi = pi
            if best_pi >= 0:
                packs[best_pi].append(pair)
                pack_toks[best_pi] += L
            else:
                packs.append([pair])
                pack_toks.append(L)

        return [pk for pk in packs if pk]


def _batched_embed_microbatch(model: Q4Model, batch_recs, d0: str):
    """Single batched model.embed() call across all prefix/ctx/q/suffix tokens in microbatch."""
    chunks = []
    splits = []
    has_q = []
    for _, rec in batch_recs:
        p = np.asarray(rec["prefix_ids"], dtype=np.int64)
        c = np.asarray(rec["ctx_ids"], dtype=np.int64)
        q = rec["q_only_ids"]
        s = np.asarray(rec["suffix_ids"], dtype=np.int64)
        chunks.extend([p, c])
        splits.extend([len(p), len(c)])
        if q is not None and len(q) > 0:
            qa = np.asarray(q, dtype=np.int64)
            chunks.append(qa)
            splits.append(len(qa))
            has_q.append(True)
        else:
            has_q.append(False)
        chunks.append(s)
        splits.append(len(s))

    all_toks = torch.from_numpy(np.concatenate(chunks, axis=0)).pin_memory().to(d0, non_blocking=True)
    all_emb = model.embed(all_toks).float().detach()
    parts = list(all_emb.split(splits, dim=0))

    e_pre_list, e_ctx_list, e_q_list, e_suf_list = [], [], [], []
    idx = 0
    for hq in has_q:
        e_pre_list.append(parts[idx]); idx += 1
        e_ctx_list.append(parts[idx]); idx += 1
        if hq:
            e_q_list.append(parts[idx]); idx += 1
        else:
            e_q_list.append(None)
        e_suf_list.append(parts[idx]); idx += 1
    return e_pre_list, e_ctx_list, e_q_list, e_suf_list


def run_prebake_microbatch(
    model: Q4Model,
    comp: Full2048CompressorV9,
    batch_recs,
    ple_embd_tok: int,
    T_kd: float,
    safe_ckpt: bool,
    scaler: torch.amp.GradScaler,
    macro_weight_sum: float,
    w_cont: float,
    alpha_hid: float,
    qa_w_kd: float = 0.4,
    qa_w_ce: float = 0.6,
    multi_ratio_pair: tuple[float, float] | None = None,
):
    d0, dl = model.devices[0], model.devices[-1]
    B = len(batch_recs)

    with torch.no_grad():
        top_idx_all = torch.cat([r["top_idx"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
        top_val_all = torch.cat([r["top_val"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
        lse_T_all = torch.cat([r["lse_T"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
        y_tgt_np = np.concatenate([np.asarray(r["suffix_ids"][-int(r["n_tgt"]):], dtype=np.int64) for _, r in batch_recs], axis=0)
        y_tgt_all = torch.from_numpy(y_tgt_np).pin_memory().to(dl, non_blocking=True)

        seq_id_np = np.concatenate([np.full(int(r["n_tgt"]), i, dtype=np.int64) for i, (_, r) in enumerate(batch_recs)], axis=0)
        seq_id_all = torch.from_numpy(seq_id_np).pin_memory().to(dl, non_blocking=True)
        is_cont_seq = torch.tensor([bool(r["is_cont"]) for _, r in batch_recs], dtype=torch.bool, device=dl)
        w_seq = torch.where(is_cont_seq, float(w_cont), 1.0)

        has_hid = (alpha_hid > 0.0) and all(("hid_tgt" in r and r["hid_tgt"] is not None) for _, r in batch_recs)
        hid_tgt_all = (
            torch.cat([r["hid_tgt"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
            if has_hid else None
        )

        e_pre_list, e_ctx_list, e_q_list, e_suf_list = _batched_embed_microbatch(model, batch_recs, d0)

    H_ctx_list, x_norm_list, rms_list = [], [], []
    for i in range(B):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h_i, xn_i, tr_i = comp.encode_bank(e_ctx_list[i], use_ckpt=True)
        H_ctx_list.append(h_i)
        x_norm_list.append(xn_i)
        rms_list.append(tr_i)

    use_multi = (multi_ratio_pair is not None) and (len(multi_ratio_pair) >= 2)
    ratios_seq = list(multi_ratio_pair) if use_multi else [None]
    n_passes = len(ratios_seq)
    H_leaf_list = [h.float().detach().requires_grad_(True) for h in H_ctx_list] if use_multi else H_ctx_list

    denom = float(max(1e-6, macro_weight_sum * n_passes))
    acc_loss = torch.zeros((), dtype=torch.float32, device=dl)
    acc_qa_l = torch.zeros((), dtype=torch.float32, device=dl)
    acc_co_l = torch.zeros((), dtype=torch.float32, device=dl)
    acc_qa_h = torch.zeros((), dtype=torch.float32, device=dl)
    acc_co_h = torch.zeros((), dtype=torch.float32, device=dl)
    n_qa_pass = 0
    n_co_pass = 0
    last_aux = None
    ran_ok = False

    for r_override in ratios_seq:
        seq_embeds, ple_toks_list, n_tgts = [], [], []
        for i, (keep_r_orig, rec) in enumerate(batch_recs):
            kr = r_override if r_override is not None else keep_r_orig
            need_aux = (i == B - 1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_c = comp.select_and_refine(
                    H_leaf_list[i], x_norm_list[i], rms_list[i], e_q_list[i],
                    keep_ratio=kr, use_ckpt=True, return_aux=need_aux,
                )
            if need_aux:
                comp_emb, aux = out_c
                last_aux = aux
            else:
                comp_emb = out_c

            K = comp_emb.shape[0]
            seq_embeds.append(torch.cat([e_pre_list[i], comp_emb.float(), e_suf_list[i]], dim=0))
            ple_toks_list.append(np.concatenate([
                np.asarray(rec["prefix_ids"], dtype=np.int64),
                np.full(K, ple_embd_tok, dtype=np.int64),
                np.asarray(rec["suffix_ids"], dtype=np.int64),
            ]))
            n_tgts.append(int(rec["n_tgt"]))

        T_orig = sum(se.shape[0] for se in seq_embeds)
        unckpt = select_unckpt_layers(T_orig, safe_mode=safe_ckpt)
        res_all = model.hidden_packed_embeds(seq_embeds, ple_toks_list, unckpt_layers=unckpt, use_ckpt=True)

        sel_idx = []
        off = 0
        for se, nt in zip(seq_embeds, n_tgts):
            L = se.shape[0]
            sel_idx.extend(range(off + L - nt - 1, off + L - 1))
            off += L
        res_tgt = res_all[torch.tensor(sel_idx, dtype=torch.long, device=res_all.device)].to(dl, non_blocking=True)
        del res_all
        mixed_all, _ = model.head_mix(res_tgt)
        del res_tgt

        seq_loss, seq_kd, seq_ce = per_seq_sparse_top128_kd_ce_loss(
            mixed_all, model.output,
            top_idx_all, top_val_all, lse_T_all, y_tgt_all, seq_id_all, is_cont_seq,
            T_kd=T_kd, chunk_toks=128, qa_w_kd=qa_w_kd, qa_w_ce=qa_w_ce,
        )
        if has_hid:
            seq_hid = per_seq_hid_align_loss(mixed_all, hid_tgt_all, seq_id_all, B)
        else:
            seq_hid = torch.zeros(B, dtype=torch.float32, device=dl)

        seq_total = seq_loss + alpha_hid * seq_hid
        pass_loss = (w_seq * seq_total).sum() / denom

        scaler.scale(pass_loss).backward()
        ran_ok = True
        acc_loss = acc_loss + pass_loss.detach()
        qa_m = ~is_cont_seq
        co_m = is_cont_seq
        n_q_b = int(qa_m.sum().item())
        n_c_b = int(co_m.sum().item())
        if n_q_b > 0:
            acc_qa_l = acc_qa_l + seq_loss.detach()[qa_m].sum()
            acc_qa_h = acc_qa_h + seq_hid.detach()[qa_m].sum()
            n_qa_pass += n_q_b
        if n_c_b > 0:
            acc_co_l = acc_co_l + seq_loss.detach()[co_m].sum()
            acc_co_h = acc_co_h + seq_hid.detach()[co_m].sum()
            n_co_pass += n_c_b

        del mixed_all, seq_loss, seq_hid, seq_total, pass_loss, seq_embeds

    if use_multi and ran_ok:
        valid_h, valid_g = [], []
        for h_orig, h_leaf in zip(H_ctx_list, H_leaf_list):
            if h_orig.requires_grad and (h_leaf.grad is not None):
                valid_h.append(h_orig)
                valid_g.append(h_leaf.grad.to(h_orig.dtype))
        if valid_h:
            torch.autograd.backward(valid_h, valid_g)

    return ran_ok, acc_loss, acc_qa_l, acc_co_l, acc_qa_h, acc_co_h, n_qa_pass, n_co_pass, last_aux


def _state_dict_fp16(mod: nn.Module) -> dict:
    return {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in mod.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prebake_dir", default=PREBAKE_DEFAULT)
    ap.add_argument("--init_from_v84", default="")
    ap.add_argument("--init_from_ckpt", default="")
    ap.add_argument("--legacy_lr", type=float, default=6.0e-6)
    ap.add_argument("--new_lr", type=float, default=8.0e-5)
    ap.add_argument("--gate_lr", type=float, default=3.0e-4)
    ap.add_argument("--legacy_freeze", type=int, default=100)
    ap.add_argument("--legacy_ramp", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--decay_start", type=int, default=2100)
    ap.add_argument("--decay_steps", type=int, default=900)
    ap.add_argument("--min_lr_mult", type=float, default=0.05)
    ap.add_argument("--macro_seqs", type=int, default=12)
    ap.add_argument("--max_pack_toks", type=int, default=1600)
    ap.add_argument("--b_max", type=int, default=6)
    ap.add_argument("--n_cont_fixed", type=int, default=2)
    ap.add_argument("--w_cont", type=float, default=0.75)
    ap.add_argument("--min_qa_ctx", type=int, default=128)
    ap.add_argument("--multi_ratio", action="store_true", default=False)
    ap.add_argument("--no_multi_ratio", dest="multi_ratio", action="store_false")
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--tag", default="v92")
    args = ap.parse_args()

    t0 = time.time()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    for _gi in (0, 1):
        torch.cuda.set_per_process_memory_fraction(0.94, _gi)
        _a = torch.ones((16, 16), device=f"cuda:{_gi}", dtype=torch.float16, requires_grad=True)
        (_a @ _a).sum().backward()
        del _a
        torch.cuda.empty_cache()

    print(f"[V92] Loading frozen Qwen4-35B-A3B (IQ2_XXS) across cuda:0,cuda:1 (split_at=20, threads=2)...", flush=True)
    g = GGUFModel(FIRST, [PLE_FILE])
    cfg = Q4Config.from_gguf(g, loop_passes=1)
    ple_embd_tok = int(g.hp("ple.image_token_id", cfg.ple_eos) or cfg.ple_eos)
    model = Q4Model(g, cfg, ["cuda:0", "cuda:1"], split_at=20)
    if cfg.ple_layers:
        _warm = np.full(8, ple_embd_tok, dtype=np.int64)
        _ = model.ple_embed(_warm, "cuda:0")
        model._ple_cache_pinned.update(int(r) for r in np.unique(_ple_rows(_warm, cfg)))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    print(f"[V92] Loaded 35B in {time.time()-t0:.1f}s | G0={torch.cuda.memory_allocated(0)/1e9:.2f}GB G1={torch.cuda.memory_allocated(1)/1e9:.2f}GB", flush=True)

    tk = tokenizer()
    val_items = load_val_40()
    prebake = PrebakeShardSampler(args.prebake_dir, min_qa_ctx=args.min_qa_ctx)
    assert prebake.available(), f"No prebake shards found in {args.prebake_dir}"
    print(
        f"[V92] CONFIG: macro_seqs={args.macro_seqs} (fixed {args.macro_seqs-args.n_cont_fixed} QA + {args.n_cont_fixed} Cont, w_cont={args.w_cont}) | "
        f"LPT max_pack_toks={args.max_pack_toks} b_max={args.b_max} multi_ratio={args.multi_ratio} | "
        f"LR leg={args.legacy_lr:.1e}(freeze {args.legacy_freeze}+ramp {args.legacy_ramp}) new={args.new_lr:.1e} gate={args.gate_lr:.1e}",
        flush=True,
    )

    comp = Full2048CompressorV9(d=2048, n_heads=16, d_ff=2048, chunk_size=320, halo=64, train_noise_std=0.01).to("cuda:0")
    n_params = sum(p.numel() for p in comp.parameters())
    print(f"[V92] Full2048CompressorV9 params = {n_params/1e6:.2f}M", flush=True)

    legacy_p, new_w_p, new_g_p = comp.legacy_new_and_gate_param_groups()
    opt = torch.optim.AdamW(
        [
            {"params": legacy_p, "lr": args.legacy_lr, "weight_decay": 0.0,  "group_name": "legacy"},
            {"params": new_w_p,  "lr": args.new_lr,    "weight_decay": 0.01, "group_name": "new_weights"},
            {"params": new_g_p,  "lr": args.gate_lr,   "weight_decay": 0.0,  "group_name": "new_gates"},
        ],
        lr=args.new_lr, betas=(0.9, 0.99), eps=1e-6, fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=64.0, growth_interval=2000)

    latest_path = os.path.join(E2E_DIR, f"{args.tag}_latest.pt")
    best70_path = os.path.join(E2E_DIR, f"{args.tag}_best_70.pt")
    best80_path = os.path.join(E2E_DIR, f"{args.tag}_best_80.pt")

    step = 0
    best_ce70, best_ce80 = 999.0, 999.0
    warm_started = False

    if os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        comp.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["comp"].items()}, strict=True)
        if "opt" in ck:
            try: opt.load_state_dict(ck["opt"])
            except Exception as e: print(f"[V92] Note: skipped opt state load ({e})", flush=True)
        if "scaler" in ck:
            try: scaler.load_state_dict(ck["scaler"])
            except Exception: pass
        step = int(ck.get("step", 0))
        best_ce70 = float(ck.get("best_ce70", 999.0))
        best_ce80 = float(ck.get("best_ce80", 999.0))
        warm_started = bool(ck.get("warm_started", False))
        print(f"[V92] Resumed {os.path.basename(latest_path)} at step={step} (best_ce70={best_ce70:.3f}, best_ce80={best_ce80:.3f})", flush=True)
    elif args.init_from_ckpt and os.path.exists(args.init_from_ckpt):
        ck = torch.load(args.init_from_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = comp.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["comp"].items()}, strict=False)
        comp.prepare_v92_warmstart()
        warm_started = True
        print(f"[V92] Warm-started from {os.path.basename(args.init_from_ckpt)} (missing={len(missing)}, dropped_old={len(unexpected)}) + prepare_v92_warmstart()!", flush=True)
    elif args.init_from_v84 and os.path.exists(args.init_from_v84):
        ck = torch.load(args.init_from_v84, map_location="cpu", weights_only=False)
        missing, unexpected = comp.load_from_v83(ck["comp"])
        comp.prepare_v92_warmstart()
        warm_started = True
        print(f"[V92] Warm-started from {os.path.basename(args.init_from_v84)} (new_keys={len(missing)})", flush=True)
    else:
        print("[V92] Pure from-scratch initialization.", flush=True)

    # Mandatory Step-0 baseline eval on warm-start to verify exact parity before step 1
    if step == 0 and warm_started:
        gc.collect(); torch.cuda.empty_cache()
        t_ev = time.time()
        ev0 = eval_val_packed(model, comp, tk, val_items, ratios=(0.30, 0.20), ple_embd_tok=ple_embd_tok, pack_bsz=4)
        h70, tot70, ce70, d70 = ev0[0.30]
        h80, tot80, ce80, d80 = ev0[0.20]
        print(f"[V92] EVAL step=00000 ({time.time()-t_ev:.1f}s) @-70%: {h70}/{tot70} ({100*h70/max(1,tot70):.1f}%) ce={ce70:.3f} | {d70}", flush=True)
        print(f"[V92] EVAL step=00000 ({time.time()-t_ev:.1f}s) @-80%: {h80}/{tot80} ({100*h80/max(1,tot80):.1f}%) ce={ce80:.3f} | {d80}", flush=True)
        best_ce70 = min(best_ce70, ce70)
        best_ce80 = min(best_ce80, ce80)
        del ev0; gc.collect(); torch.cuda.empty_cache()

    decay_start = args.decay_start if args.decay_start > 0 else None
    T_kd = 1.25
    d0, dl = model.devices[0], model.devices[-1]
    safe_ckpt = False
    skip_cnt = 0

    comp.train()
    while step < args.max_steps:
        t_upd = time.time()
        microbatches = prebake.sample_macro_packs(
            macro_seqs=args.macro_seqs,
            max_pack_toks=args.max_pack_toks,
            b_max=args.b_max,
            n_cont_fixed=args.n_cont_fixed,
        )
        macro_seqs = sum(len(mb) for mb in microbatches)
        n_cont = sum(1 for mb in microbatches for _, r in mb if r["is_cont"])
        n_qa = macro_seqs - n_cont
        macro_weight_sum = float(n_qa) * 1.0 + float(n_cont) * float(args.w_cont)
        if not microbatches or macro_weight_sum <= 0:
            continue

        alpha_hid = get_alpha_hid(step, warm_started=warm_started)
        ratio_pair = sample_ratio_pair_v92() if args.multi_ratio else None

        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.reset_peak_memory_stats(1)
        comp.zero_grad(set_to_none=True)

        all_ok = True
        loss_t = torch.zeros((), dtype=torch.float32, device=dl)
        qa_l_sum = torch.zeros((), dtype=torch.float32, device=dl)
        co_l_sum = torch.zeros((), dtype=torch.float32, device=dl)
        qa_h_sum = torch.zeros((), dtype=torch.float32, device=dl)
        co_h_sum = torch.zeros((), dtype=torch.float32, device=dl)
        qa_n_tot, co_n_tot = 0, 0
        aux = None

        for mb in microbatches:
            ok_mb = False
            try:
                ok_mb, l_m, ql_m, cl_m, qh_m, ch_m, qn_m, cn_m, a_m = run_prebake_microbatch(
                    model, comp, mb, ple_embd_tok, T_kd, safe_ckpt,
                    scaler, macro_weight_sum, args.w_cont, alpha_hid,
                    qa_w_kd=0.4, qa_w_ce=0.6, multi_ratio_pair=ratio_pair,
                )
                if ok_mb:
                    loss_t = loss_t + l_m
                    qa_l_sum = qa_l_sum + ql_m; co_l_sum = co_l_sum + cl_m
                    qa_h_sum = qa_h_sum + qh_m; co_h_sum = co_h_sum + ch_m
                    qa_n_tot += qn_m; co_n_tot += cn_m
                    aux = a_m
            except RuntimeError as e:
                if ("out of memory" in str(e).lower() or "cublas_status_alloc_failed" in str(e).lower()):
                    print(f"[V92] OOM on packed B={len(mb)} -> enabling safe_ckpt & splitting pack in half", flush=True)
                    safe_ckpt = True
                    gc.collect(); torch.cuda.empty_cache()
                    mid = max(1, len(mb) // 2)
                    ok_sub = 0
                    for sub in (mb[:mid], mb[mid:]):
                        if not sub: continue
                        try:
                            o_s, l_s, ql_s, cl_s, qh_s, ch_s, qn_s, cn_s, a_s = run_prebake_microbatch(
                                model, comp, sub, ple_embd_tok, T_kd, True,
                                scaler, macro_weight_sum, args.w_cont, alpha_hid,
                                qa_w_kd=0.4, qa_w_ce=0.6, multi_ratio_pair=ratio_pair,
                            )
                            if o_s:
                                ok_sub += 1
                                loss_t = loss_t + l_s
                                qa_l_sum = qa_l_sum + ql_s; co_l_sum = co_l_sum + cl_s
                                qa_h_sum = qa_h_sum + qh_s; co_h_sum = co_h_sum + ch_s
                                qa_n_tot += qn_s; co_n_tot += cn_s
                                aux = a_s
                        except RuntimeError as e2:
                            if ("out of memory" in str(e2).lower() or "cublas_status_alloc_failed" in str(e2).lower()):
                                gc.collect(); torch.cuda.empty_cache()
                                continue
                            raise
                    ok_mb = (ok_sub > 0)
                else:
                    raise
            if not ok_mb:
                all_ok = False
                break

        if not all_ok:
            opt.zero_grad(set_to_none=True)
            continue

        nxt = step + 1
        m_leg = get_legacy_mult(nxt, args.legacy_freeze, args.legacy_ramp, decay_start, args.decay_steps, args.min_lr_mult) if warm_started else get_wsd_mult(nxt, args.warmup, decay_start, args.decay_steps, args.min_lr_mult)
        m_new = get_wsd_mult(nxt, args.warmup, decay_start, args.decay_steps, args.min_lr_mult)
        lr_leg_cur = args.legacy_lr * m_leg
        lr_new_cur = args.new_lr * m_new
        lr_gate_cur = args.gate_lr * m_new

        for pg in opt.param_groups:
            gn = pg.get("group_name")
            if gn == "legacy":
                pg["lr"] = lr_leg_cur
            elif gn == "new_weights":
                pg["lr"] = lr_new_cur
            elif gn == "new_gates":
                pg["lr"] = lr_gate_cur

        scaler.unscale_(opt)
        gn_leg = torch.nn.utils.clip_grad_norm_(legacy_p, 1.0, foreach=True).item()
        gn_nw = torch.nn.utils.clip_grad_norm_(new_w_p, 1.0, foreach=True).item()
        gn_ng = torch.nn.utils.clip_grad_norm_(new_g_p, 1.0, foreach=True).item()
        gnorm = max(gn_leg, gn_nw, gn_ng)

        if not (math.isfinite(gn_leg) and math.isfinite(gn_nw) and math.isfinite(gn_ng)):
            skip_cnt += 1
            print(f"[V92] WARNING: non-finite gnorm=({gn_leg:.1f},{gn_nw:.1f},{gn_ng:.1f}) sc={scaler.get_scale():.0f} skips={skip_cnt}, backoff & skip", flush=True)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            continue

        if gnorm > 500.0:
            skip_cnt += 1
            print(f"[V92] WARNING: catastrophe gnorm={gnorm:.1f} > 500.0 skips={skip_cnt}, skipping step cleanly", flush=True)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            continue

        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1

        loss_v = loss_t.item()
        qa_lv = (qa_l_sum.item() / max(1, qa_n_tot))
        co_lv = (co_l_sum.item() / max(1, co_n_tot))
        qa_hv = (qa_h_sum.item() / max(1, qa_n_tot))
        co_hv = (co_h_sum.item() / max(1, co_n_tot))
        dt = time.time() - t_upd
        p0 = torch.cuda.max_memory_allocated(0) / 1e9
        p1 = torch.cuda.max_memory_allocated(1) / 1e9
        aux_str = ""
        if aux is not None:
            aux_str = (
                f" | sig={float(aux['sigma_mean']):.2f}[{float(aux['sigma_min']):.2f},{float(aux['sigma_max']):.2f}]"
                f" ipr={float(aux['ipr_mean']):.2f} ms={float(aux['maxsim_g']):.3f} hop={float(aux['hop1_g']):.3f}"
                f" s2r={float(aux['s2_rms']):.3f}"
            )
        print(
            f"[V92] step={step:05d} (Beff={macro_seqs}, pk={len(microbatches)}, qa={n_qa}, co={n_cont}) | "
            f"loss={loss_v:.3f} (qaL={qa_lv:.3f}, coL={co_lv:.3f}, qaH={qa_hv:.3f}, coH={co_hv:.3f}) | "
            f"gn={gn_leg:.1f}/{gn_nw:.1f}/{gn_ng:.1f} sc={scaler.get_scale():.0f} lr={lr_leg_cur:.1e}/{lr_new_cur:.1e} | "
            f"dt={dt:.2f}s | G0={p0:.2f}G G1={p1:.2f}G{aux_str}",
            flush=True
        )

        if step % args.eval_every == 0:
            gc.collect(); torch.cuda.empty_cache()
            t_ev = time.time()
            ev = eval_val_packed(model, comp, tk, val_items, ratios=(0.30, 0.20), ple_embd_tok=ple_embd_tok, pack_bsz=4)
            h70, tot70, ce70, d70 = ev[0.30]
            h80, tot80, ce80, d80 = ev[0.20]
            print(f"[V92] EVAL step={step:05d} ({time.time()-t_ev:.1f}s) @-70%: {h70}/{tot70} ({100*h70/max(1,tot70):.1f}%) ce={ce70:.3f} | {d70}", flush=True)
            print(f"[V92] EVAL step={step:05d} ({time.time()-t_ev:.1f}s) @-80%: {h80}/{tot80} ({100*h80/max(1,tot80):.1f}%) ce={ce80:.3f} | {d80}", flush=True)
            if ce70 < best_ce70:
                best_ce70 = ce70
                atomic_save({"comp": _state_dict_fp16(comp), "step": step, "hits70": h70, "ce70": ce70, "ce80": ce80}, best70_path)
                print(f"[V92]   *** NEW BEST @-70% SAVED (FP16)! {h70}/{tot70} ce={ce70:.3f} ***", flush=True)
            if ce80 < best_ce80:
                best_ce80 = ce80
                atomic_save({"comp": _state_dict_fp16(comp), "step": step, "hits80": h80, "ce70": ce70, "ce80": ce80}, best80_path)
                print(f"[V92]   *** NEW BEST @-80% SAVED (FP16)! {h80}/{tot80} ce={ce80:.3f} ***", flush=True)
            atomic_save({
                "comp": comp.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "best_ce70": best_ce70, "best_ce80": best_ce80, "warm_started": warm_started,
            }, latest_path)
            del ev; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

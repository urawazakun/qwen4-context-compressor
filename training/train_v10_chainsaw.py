import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("engine", "compressor", "training"):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import os, sys, time, math, gc, random, ctypes, argparse
from collections import defaultdict
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.8"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass

import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(2)

from q4gguf import GGUFModel
from q4model import Q4Config, Q4Model, ple_rows as _ple_rows
from tokenizer_compat import tokenizer
from compressor_v10 import Full2048CompressorV10, slot_isotropy_loss
from train_35b_v84_bp import atomic_save, load_val_40, encode_qa_item
from train_35b_v9 import (
    E2E_DIR, PREBAKE_DEFAULT, FIRST, PLE_FILE,
    PrebakeShardSampler, _batched_embed_microbatch,
    per_seq_sparse_top128_kd_ce_loss, per_seq_hid_align_loss,
    select_unckpt_layers, _state_dict_fp16,
)
from train_v92_kl200 import precompute_val_teacher


@torch.no_grad()
def eval_v10_fidelity(
    model: Q4Model,
    comp: Full2048CompressorV10,
    val_cached: list[dict],
    ratios=(0.30, 0.20, 0.15, 0.10),
    ple_embd_tok: int = 248056,
    pack_bsz: int = 4,
):
    comp.eval()
    d0, dl = model.devices[0], model.devices[-1]
    queue = []
    ple_norms = {r: [] for r in ratios}
    for idx, it in enumerate(val_cached):
        e_pre = it["e_pre"].to(d0); e_ctx = it["e_ctx"].to(d0)
        e_q   = it["e_q"].to(d0);   e_suf = it["e_suf"].to(d0)
        n_pre = e_pre.shape[0]; n_suf = e_suf.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            H_ctx, x_norm, token_rms = comp.encode_bank(e_ctx, use_ckpt=False)
            for r in ratios:
                c_emb, c_ple = comp.select_and_refine(
                    H_ctx, x_norm, token_rms, e_q, keep_ratio=r, use_ckpt=False, return_ple=True
                )
                c_emb = c_emb.float()
                c_ple = c_ple.float()
                K = c_emb.shape[0]
                ple_norms[r].append(float(c_ple.pow(2).mean().sqrt().item()))
                seq_emb = torch.cat([e_pre, c_emb, e_suf], dim=0)
                ple_toks = np.concatenate([
                    it["prefix_ids"], np.full(K, ple_embd_tok, dtype=np.int64), it["suffix_ids"]
                ])
                ple_delta = torch.cat([
                    torch.zeros((n_pre, c_ple.shape[-1]), dtype=torch.float32, device=d0),
                    c_ple,
                    torch.zeros((n_suf, c_ple.shape[-1]), dtype=torch.float32, device=d0),
                ], dim=0)
                queue.append({
                    "idx": idx, "ratio": r, "emb": seq_emb, "ple": ple_toks,
                    "ple_delta": ple_delta, "len": seq_emb.shape[0],
                })
    queue.sort(key=lambda x: x["len"])
    stats = {r: defaultdict(lambda: {"kl": [], "agree": [], "ce": [], "hits": 0, "n": 0}) for r in ratios}
    for i in range(0, len(queue), pack_bsz):
        batch = queue[i:i + pack_bsz]
        res_all = model.hidden_packed_embeds(
            [b["emb"] for b in batch],
            [b["ple"] for b in batch],
            use_ckpt=False,
            ple_deltas_list=[b["ple_delta"] for b in batch],
        )
        sel_idx = []
        off = 0
        for b in batch:
            it = val_cached[b["idx"]]
            L, na = b["len"], it["n_ans"]
            sel_idx.extend(range(off + L - na - 1, off + L - 1))
            off += L
        res_tgt = res_all[torch.tensor(sel_idx, dtype=torch.long, device=res_all.device)].to(dl, non_blocking=True)
        mixed, _ = model.head_mix(res_tgt)
        logits_all = model.output(mixed).float()
        chunks = logits_all.split([val_cached[b["idx"]]["n_ans"] for b in batch], dim=0)
        for b, s_log in zip(batch, chunks):
            it = val_cached[b["idx"]]
            y_ans = torch.tensor(it["ans_ids"], dtype=torch.long, device=dl)
            t_logp = it["t_logp"].to(dl)
            t_top1 = it["t_top1"].to(dl)
            s_logp = F.log_softmax(s_log, dim=-1)
            kl = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean").item()
            agree = float((s_log.argmax(-1) == t_top1).float().mean().item())
            ce = F.cross_entropy(s_log, y_ans).item()
            ck = min(it["n_ans"], 8)
            hit = int((s_log.argmax(-1)[:ck] == y_ans[:ck]).all().item())
            st = stats[b["ratio"]][it["group"]]
            st["kl"].append(kl); st["agree"].append(agree); st["ce"].append(ce)
            st["hits"] += hit; st["n"] += 1
    comp.train()
    out = {}
    for r in ratios:
        all_kl, all_ag, all_ce, tot_h, tot_n = [], [], [], 0, 0
        parts = []
        for g in ("nolima", "lme_hard", "ruler_jp", "scen_val"):
            st = stats[r][g]
            if st["n"] == 0:
                continue
            all_kl.extend(st["kl"]); all_ag.extend(st["agree"]); all_ce.extend(st["ce"])
            tot_h += st["hits"]; tot_n += st["n"]
            parts.append(f"{g}:kl={np.mean(st['kl']):.2f}")
        out[r] = (
            float(np.mean(all_kl)),
            float(np.mean(all_ag)),
            float(np.mean(all_ce)),
            tot_h, tot_n,
            float(np.mean(ple_norms[r])),
            " | ".join(parts),
        )
    return out


def sample_v10_ratio(step: int, ctx_len: int, stage: int = 1) -> float:
    """Progressive Chainsaw curriculum: Stage 1 (-70%..-90%), Stage 2 (-85%..-98% 50x)."""
    if stage >= 2:
        if step < 120:
            pool = (0.15, 0.10, 0.08, 0.05, 0.05)
        elif step < 260:
            pool = (0.10, 0.08, 0.05, 0.03, 0.02)
        else:
            pool = (0.10, 0.05, 0.03, 0.02, 0.02)
        min_k = 4.0
    else:
        if step < 200:
            pool = (0.30, 0.20, 0.15, 0.15, 0.12)
        elif step < 450:
            pool = (0.25, 0.20, 0.15, 0.10, 0.10)
        else:
            pool = (0.20, 0.15, 0.10, 0.08, 0.05)
        min_k = 8.0
    r = random.choice(pool)
    min_r = min_k / max(16.0, float(ctx_len))
    return max(r, min_r)


def run_v10_microbatch(
    model: Q4Model,
    comp: Full2048CompressorV10,
    batch_recs: list[tuple[float, dict]],
    scaler: torch.amp.GradScaler,
    ple_embd_tok: int,
    step: int,
    macro_weight_sum: float,
    T_kd: float = 1.25,
    w_cont: float = 0.75,
    alpha_hid: float = 0.12,
    alpha_iso: float = 0.02,
    alpha_ple: float = 0.001,
    qry_drop_p: float = 0.25,
    safe_ckpt: bool = False,
    stage: int = 1,
):
    d0, dl = model.devices[0], model.devices[-1]
    B = len(batch_recs)
    with torch.no_grad():
        top_idx_all = torch.cat([r["top_idx"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
        top_val_all = torch.cat([r["top_val"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
        lse_T_all   = torch.cat([r["lse_T"]   for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
        y_tgt_np    = np.concatenate([np.asarray(r["suffix_ids"][-int(r["n_tgt"]):], dtype=np.int64) for _, r in batch_recs], axis=0)
        y_tgt_all   = torch.from_numpy(y_tgt_np).pin_memory().to(dl, non_blocking=True)
        seq_id_all  = torch.cat([torch.full((int(r["n_tgt"]),), i, dtype=torch.long) for i, (_, r) in enumerate(batch_recs)], dim=0).to(dl, non_blocking=True)
        is_cont_seq = torch.tensor([bool(r["is_cont"]) for _, r in batch_recs], dtype=torch.bool, device=dl)
        w_seq = torch.where(is_cont_seq, float(w_cont), 1.0)
        has_hid = (alpha_hid > 0.0) and all(("hid_tgt" in r and r["hid_tgt"] is not None) for _, r in batch_recs)
        hid_tgt_all = (
            torch.cat([r["hid_tgt"] for _, r in batch_recs], dim=0).pin_memory().to(dl, non_blocking=True)
            if has_hid else None
        )
        e_pre_list, e_ctx_list, e_q_list, e_suf_list = _batched_embed_microbatch(model, batch_recs, d0)

    seq_embeds, ple_toks_list, ple_deltas_list, n_tgts = [], [], [], []
    iso_losses = []
    ple_reg_losses = []
    last_aux = None
    s2_loops = 3 if stage >= 2 else (2 if step < 300 else random.choice((2, 3)))

    for i, (_, rec) in enumerate(batch_recs):
        ctx_len = e_ctx_list[i].shape[0]
        kr = sample_v10_ratio(step, ctx_len, stage=stage)
        eq = e_q_list[i]
        if (eq is not None) and (random.random() < qry_drop_p):
            eq = None
        need_aux = (i == B - 1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h_i, xn_i, tr_i = comp.encode_bank(e_ctx_list[i], use_ckpt=True)
            out_c = comp.select_and_refine(
                h_i, xn_i, tr_i, eq, keep_ratio=kr, use_ckpt=True,
                return_aux=need_aux, return_ple=True, s2_loops=s2_loops,
            )
        if need_aux:
            comp_emb, comp_ple, aux = out_c
            last_aux = aux
        else:
            comp_emb, comp_ple = out_c

        comp_emb_f = comp_emb.float()
        comp_ple_f = comp_ple.float()
        if alpha_iso > 0.0:
            iso_losses.append(slot_isotropy_loss(comp_emb_f, tau_cos=0.25))
        if alpha_ple > 0.0:
            ple_reg_losses.append(comp_ple_f.pow(2).mean())

        K = comp_emb_f.shape[0]
        n_pre = e_pre_list[i].shape[0]
        n_suf = e_suf_list[i].shape[0]
        seq_embeds.append(torch.cat([e_pre_list[i], comp_emb_f, e_suf_list[i]], dim=0))
        ple_toks_list.append(np.concatenate([
            np.asarray(rec["prefix_ids"], dtype=np.int64),
            np.full(K, ple_embd_tok, dtype=np.int64),
            np.asarray(rec["suffix_ids"], dtype=np.int64),
        ]))
        ple_deltas_list.append(torch.cat([
            torch.zeros((n_pre, comp_ple_f.shape[-1]), dtype=torch.float32, device=d0),
            comp_ple_f,
            torch.zeros((n_suf, comp_ple_f.shape[-1]), dtype=torch.float32, device=d0),
        ], dim=0))
        n_tgts.append(int(rec["n_tgt"]))

    T_orig = sum(se.shape[0] for se in seq_embeds)
    unckpt = select_unckpt_layers(T_orig, safe_mode=safe_ckpt)
    res_all = model.hidden_packed_embeds(
        seq_embeds, ple_toks_list, unckpt_layers=unckpt, use_ckpt=True, ple_deltas_list=ple_deltas_list
    )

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

    # Pure Teacher-KL (qa_w_kd=1.0, qa_w_ce=0.0)
    seq_loss, _, _ = per_seq_sparse_top128_kd_ce_loss(
        mixed_all, model.output,
        top_idx_all, top_val_all, lse_T_all, y_tgt_all, seq_id_all, is_cont_seq,
        T_kd=T_kd, chunk_toks=128, qa_w_kd=1.0, qa_w_ce=0.0,
    )
    seq_hid = per_seq_hid_align_loss(mixed_all, hid_tgt_all, seq_id_all, B) if has_hid else torch.zeros(B, dtype=torch.float32, device=dl)
    seq_total = seq_loss + alpha_hid * seq_hid

    denom = float(max(1e-6, macro_weight_sum))
    pass_loss = (w_seq * seq_total).sum() / denom
    if iso_losses:
        iso_mean = torch.stack(iso_losses).mean().to(dl)
        pass_loss = pass_loss + alpha_iso * iso_mean * (float(B) / denom)
    if ple_reg_losses:
        ple_mean = torch.stack(ple_reg_losses).mean().to(dl)
        pass_loss = pass_loss + alpha_ple * ple_mean * (float(B) / denom)

    scaler.scale(pass_loss).backward()
    qa_m = ~is_cont_seq
    co_m = is_cont_seq
    qa_l = float(seq_loss.detach()[qa_m].sum().item()) if qa_m.any() else 0.0
    co_l = float(seq_loss.detach()[co_m].sum().item()) if co_m.any() else 0.0
    return (
        float(pass_loss.detach().item()),
        qa_l, co_l, int(qa_m.sum().item()), int(co_m.sum().item()), last_aux,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--base_ckpt", default=os.path.join(E2E_DIR, "v92_kl200_best_kl80.pt"))
    ap.add_argument("--tag", default="v10_s1")
    ap.add_argument("--stage", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    for _gi in (0, 1):
        torch.cuda.set_per_process_memory_fraction(0.94, _gi)
        _a = torch.ones((16, 16), device=f"cuda:{_gi}", dtype=torch.float16, requires_grad=True)
        (_a @ _a).sum().backward()
        del _a
        torch.cuda.empty_cache()

    print(f"[V10] Loading frozen Qwen4-35B-A3B (IQ2_XXS) across cuda:0,cuda:1 (split_at=20, threads=2)...", flush=True)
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

    tk = tokenizer()
    val_items = load_val_40()
    val_cached = precompute_val_teacher(model, tk, val_items)
    prebake = PrebakeShardSampler(PREBAKE_DEFAULT, min_qa_ctx=128)
    print(f"[V10] Ready in {time.time()-t0:.1f}s | val={len(val_cached)} | ple_layers={cfg.ple_layers}", flush=True)

    comp = Full2048CompressorV10(d=2048, n_heads=16, d_ff=2048, chunk_size=320, halo=64, train_noise_std=0.01).to("cuda:0")
    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    sd = ck["comp"] if "comp" in ck else ck
    missing, unexpected = comp.load_from_v9(sd)
    n_tot = sum(p.numel() for p in comp.parameters())
    print(f"[V10] Loaded {os.path.basename(args.base_ckpt)} | total_params={n_tot/1e6:.2f}M | new_v10_keys={len(missing)} unexpected={len(unexpected)}", flush=True)
    del ck, sd

    legacy_p, v10_w_p, gate_p = comp.param_groups_v10()
    base_lrs = {"legacy": 5.0e-6, "v10_w": 3.0e-5, "gates": 1.0e-4} if args.stage >= 2 else {"legacy": 2.0e-6, "v10_w": 4.0e-5, "gates": 1.5e-4}
    eval_ratios = (0.15, 0.10, 0.05, 0.02) if args.stage >= 2 else (0.30, 0.20, 0.15, 0.10)
    track_specs = ((0.10, f"{args.tag}_best_kl90.pt"), (0.05, f"{args.tag}_best_kl95.pt"), (0.02, f"{args.tag}_best_kl98.pt")) if args.stage >= 2 else ((0.20, f"{args.tag}_best_kl80.pt"), (0.15, f"{args.tag}_best_kl85.pt"), (0.10, f"{args.tag}_best_kl90.pt"))
    opt = torch.optim.AdamW(
        [
            {"params": legacy_p, "lr": base_lrs["legacy"], "weight_decay": 0.0,  "group_name": "legacy"},
            {"params": v10_w_p,  "lr": base_lrs["v10_w"],  "weight_decay": 0.01, "group_name": "v10_w"},
            {"params": gate_p,   "lr": base_lrs["gates"],  "weight_decay": 0.0,  "group_name": "gates"},
        ],
        lr=6.0e-5, betas=(0.9, 0.99), eps=1e-6, fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=64.0, growth_interval=2000)

    # Step 0 baseline across 4 ratios (-70%, -80%, -85% S2, -90% S2)
    t_ev = time.time()
    ev0 = eval_v10_fidelity(model, comp, val_cached, ratios=eval_ratios, ple_embd_tok=ple_embd_tok)
    for r in eval_ratios:
        kl, ag, ce, h, n, prms, desc = ev0[r]
        pct = int(round((1.0 - r) * 100))
        print(f"[V10] EVAL step=00000 ({time.time()-t_ev:.1f}s) @-{pct}%: KL={kl:.3f} ple_rms={prms:.4f} | {desc}", flush=True)
    best_kl = {r: ev0[r][0] for r, _ in track_specs}

    WARMUP = 30
    step = 0
    skip_cnt = 0
    safe_ckpt = False
    comp.train()

    while step < args.max_steps:
        t_upd = time.time()
        microbatches = prebake.sample_macro_packs(macro_seqs=12, max_pack_toks=1600, b_max=6, n_cont_fixed=2)
        macro_seqs = sum(len(mb) for mb in microbatches)
        n_cont = sum(1 for mb in microbatches for _, r in mb if r["is_cont"])
        n_qa = macro_seqs - n_cont
        macro_weight_sum = float(n_qa) * 1.0 + float(n_cont) * 0.75
        if not microbatches or macro_weight_sum <= 0:
            continue

        opt.zero_grad(set_to_none=True)
        tot_l, qa_ls, co_ls, qa_n, co_n = 0.0, 0.0, 0.0, 0, 0
        last_aux = None
        oom_hit = False
        for mb in microbatches:
            try:
                pl, ql, cl, qn, cn, aux = run_v10_microbatch(
                    model, comp, mb, scaler, ple_embd_tok, step, macro_weight_sum, safe_ckpt=safe_ckpt, stage=args.stage
                )
                tot_l += pl; qa_ls += ql; co_ls += cl; qa_n += qn; co_n += cn
                if aux is not None:
                    last_aux = aux
            except torch.cuda.OutOfMemoryError:
                oom_hit = True
                safe_ckpt = True
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[V10] OOM at step={step+1}, enabling safe_ckpt=True and retrying", flush=True)
                break
        if oom_hit:
            continue

        # Schedule LR (linear warmup + cosine decay)
        if step < WARMUP:
            mult = float(step + 1) / float(WARMUP)
        else:
            prog = float(step - WARMUP) / float(max(1, args.max_steps - WARMUP))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lrs[pg["group_name"]] * mult

        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0).item())
        if (not math.isfinite(gn)) or (step >= WARMUP and gn > 500.0):
            skip_cnt += 1
            scaler.update()
            opt.zero_grad(set_to_none=True)
            print(f"[V10] SKIP step={step+1} gn={gn:.2f} (skips={skip_cnt})", flush=True)
            continue

        scaler.step(opt)
        scaler.update()
        step += 1

        if step % 10 == 0 or step <= 5:
            q_avg = qa_ls / max(1, qa_n)
            c_avg = co_ls / max(1, co_n)
            a = last_aux or {}
            g0 = torch.cuda.max_memory_allocated(0) / 1e9
            g1 = torch.cuda.max_memory_allocated(1) / 1e9
            print(
                f"[V10] step={step:04d}/{args.max_steps} ({time.time()-t_upd:.1f}s) "
                f"loss={tot_l:.3f} qa={q_avg:.3f} co={c_avg:.3f} gn={gn:.2f} "
                f"ple={float(a.get('ple_rms', 0)):.4f} loop={float(a.get('loop_g', 0)):.4f} "
                f"ms={float(a.get('maxsim_g', 0)):+.3f} hop={float(a.get('hop1_g', 0)):+.3f} "
                f"G0={g0:.2f}G G1={g1:.2f}G",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            t_ev = time.time()
            ev = eval_v10_fidelity(model, comp, val_cached, ratios=eval_ratios, ple_embd_tok=ple_embd_tok)
            for r in eval_ratios:
                kl, ag, ce, h, n, prms, desc = ev[r]
                pct = int(round((1.0 - r) * 100))
                print(f"[V10] EVAL step={step:04d} ({time.time()-t_ev:.1f}s) @-{pct}%: KL={kl:.3f} ple_rms={prms:.4f} | {desc}", flush=True)
            for r, fname in track_specs:
                if ev[r][0] < best_kl[r]:
                    best_kl[r] = ev[r][0]
                    atomic_save({"comp": _state_dict_fp16(comp), "step": step, "kl": best_kl[r], "ratio": r}, os.path.join(E2E_DIR, fname))
                    print(f"[V10] NEW BEST {fname}: KL={best_kl[r]:.3f}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

        if step % 100 == 0 or step == args.max_steps:
            atomic_save({"comp": _state_dict_fp16(comp), "step": step, "best_kl": best_kl}, os.path.join(E2E_DIR, f"{args.tag}_final.pt"))

    print(f"[V10] DONE {step} steps in {(time.time()-t0)/60:.1f} min | best_kl={best_kl}", flush=True)


if __name__ == "__main__":
    main()

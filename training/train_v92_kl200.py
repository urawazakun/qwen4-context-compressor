import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("engine", "compressor", "training"):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import os, sys, time, math, gc, random, ctypes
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
from compressor_v9 import Full2048CompressorV9
from train_35b_v84_bp import atomic_save, load_val_40, encode_qa_item
from train_35b_v9 import (
    E2E_DIR, PREBAKE_DEFAULT, FIRST, PLE_FILE,
    PrebakeShardSampler, run_prebake_microbatch, _state_dict_fp16,
)

@torch.no_grad()
def precompute_val_teacher(model, tk, val_items):
    d0, dl = model.devices[0], model.devices[-1]
    cached = []
    for it in val_items:
        prefix_ids, ctx_ids, q_only_ids, q_ids, ans_ids = encode_qa_item(tk, it, max_ctx=1024, max_ans=48)
        if len(ctx_ids) < 12 or len(ans_ids) < 1:
            continue
        suffix_ids = np.concatenate([q_ids, ans_ids])
        n_ans = len(ans_ids)
        e_pre = model.embed(torch.tensor(prefix_ids, dtype=torch.long, device=d0)).float()
        e_ctx = model.embed(torch.tensor(ctx_ids, dtype=torch.long, device=d0)).float()
        e_q   = model.embed(torch.tensor(q_only_ids, dtype=torch.long, device=d0)).float()
        e_suf = model.embed(torch.tensor(suffix_ids, dtype=torch.long, device=d0)).float()
        raw_emb = torch.cat([e_pre, e_ctx, e_suf], dim=0)
        raw_ple = np.concatenate([prefix_ids, ctx_ids, suffix_ids])
        res = model.hidden_packed_embeds([raw_emb], [raw_ple], use_ckpt=False)
        L = raw_emb.shape[0]
        res_tgt = res[L - n_ans - 1 : L - 1].to(dl)
        mixed, _ = model.head_mix(res_tgt)
        t_log = model.output(mixed).float()
        t_top1 = t_log.argmax(dim=-1).cpu()
        t_logp = F.log_softmax(t_log, dim=-1).cpu()
        cached.append({
            "group": it["group"], "prefix_ids": prefix_ids, "suffix_ids": suffix_ids,
            "ans_ids": ans_ids, "n_ans": n_ans,
            "e_pre": e_pre.cpu(), "e_ctx": e_ctx.cpu(), "e_q": e_q.cpu(), "e_suf": e_suf.cpu(),
            "t_top1": t_top1, "t_logp": t_logp,
        })
    return cached

@torch.no_grad()
def eval_teacher_fidelity(model, comp, val_cached, ratios=(0.30, 0.20), ple_embd_tok=248056, pack_bsz=4):
    comp.eval()
    d0, dl = model.devices[0], model.devices[-1]
    queue = []
    for idx, it in enumerate(val_cached):
        e_pre = it["e_pre"].to(d0); e_ctx = it["e_ctx"].to(d0)
        e_q   = it["e_q"].to(d0);   e_suf = it["e_suf"].to(d0)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            H_ctx, x_norm, token_rms = comp.encode_bank(e_ctx, use_ckpt=False)
            for r in ratios:
                c_emb = comp.select_and_refine(H_ctx, x_norm, token_rms, e_q, keep_ratio=r, use_ckpt=False).float()
                K = c_emb.shape[0]
                seq_emb = torch.cat([e_pre, c_emb, e_suf], dim=0)
                ple_toks = np.concatenate([it["prefix_ids"], np.full(K, ple_embd_tok, dtype=np.int64), it["suffix_ids"]])
                queue.append({"idx": idx, "ratio": r, "emb": seq_emb, "ple": ple_toks, "len": seq_emb.shape[0]})
    queue.sort(key=lambda x: x["len"])
    stats = {r: defaultdict(lambda: {"kl": [], "agree": [], "ce": [], "hits": 0, "n": 0}) for r in ratios}
    for i in range(0, len(queue), pack_bsz):
        batch = queue[i:i + pack_bsz]
        res_all = model.hidden_packed_embeds([b["emb"] for b in batch], [b["ple"] for b in batch], use_ckpt=False)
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
            if st["n"] == 0: continue
            all_kl.extend(st["kl"]); all_ag.extend(st["agree"]); all_ce.extend(st["ce"])
            tot_h += st["hits"]; tot_n += st["n"]
            parts.append(f"{g}:kl={np.mean(st['kl']):.2f},ag={100*np.mean(st['agree']):.0f}%,ce={np.mean(st['ce']):.2f}")
        out[r] = (float(np.mean(all_kl)), float(np.mean(all_ag)), float(np.mean(all_ce)), tot_h, tot_n, " | ".join(parts))
    return out

def main():
    t0 = time.time()
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    for _gi in (0, 1):
        torch.cuda.set_per_process_memory_fraction(0.94, _gi)
        _a = torch.ones((16, 16), device=f"cuda:{_gi}", dtype=torch.float16, requires_grad=True)
        (_a @ _a).sum().backward()
        del _a
        torch.cuda.empty_cache()

    print("[KL200] Loading frozen Qwen4-35B-A3B (IQ2_XXS) across cuda:0,cuda:1 (split_at=20, threads=2)...", flush=True)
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
    print(f"[KL200] Ready in {time.time()-t0:.1f}s | val={len(val_cached)} (teacher logits cached)", flush=True)

    comp = Full2048CompressorV9(d=2048, n_heads=16, d_ff=2048, chunk_size=320, halo=64, train_noise_std=0.01).to("cuda:0")
    base_ckpt = os.path.join(E2E_DIR, "v92_latest.pt")
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    comp.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["comp"].items()}, strict=True)
    print(f"[KL200] Loaded base v92_latest.pt (step={ck.get('step')}) in full FP32 (strict=True, Pure KL qa_w_kd=1.0 qa_w_ce=0.0)", flush=True)
    del ck

    legacy_p, new_w_p, new_g_p = comp.legacy_new_and_gate_param_groups()
    base_lrs = {"legacy": 2.0e-6, "new_weights": 2.0e-5, "new_gates": 8.0e-5}
    opt = torch.optim.AdamW(
        [
            {"params": legacy_p, "lr": base_lrs["legacy"],      "weight_decay": 0.0,  "group_name": "legacy"},
            {"params": new_w_p,  "lr": base_lrs["new_weights"], "weight_decay": 0.01, "group_name": "new_weights"},
            {"params": new_g_p,  "lr": base_lrs["new_gates"],   "weight_decay": 0.0,  "group_name": "new_gates"},
        ],
        lr=2.0e-5, betas=(0.9, 0.99), eps=1e-6, fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=64.0, growth_interval=2000)

    best70_path = os.path.join(E2E_DIR, "v92_kl200_best_kl70.pt")
    best80_path = os.path.join(E2E_DIR, "v92_kl200_best_kl80.pt")
    final_path  = os.path.join(E2E_DIR, "v92_kl200_final.pt")

    # Step 0 baseline
    t_ev = time.time()
    ev0 = eval_teacher_fidelity(model, comp, val_cached, ratios=(0.30, 0.20), ple_embd_tok=ple_embd_tok, pack_bsz=4)
    kl70, ag70, ce70, h70, n70, d70 = ev0[0.30]
    kl80, ag80, ce80, h80, n80, d80 = ev0[0.20]
    print(f"[KL200] EVAL step=00000 ({time.time()-t_ev:.1f}s) @-70%: KL={kl70:.3f} agree={100*ag70:.1f}% ce={ce70:.3f} ({h70}/{n70}) | {d70}", flush=True)
    print(f"[KL200] EVAL step=00000 ({time.time()-t_ev:.1f}s) @-80%: KL={kl80:.3f} agree={100*ag80:.1f}% ce={ce80:.3f} ({h80}/{n80}) | {d80}", flush=True)
    best_kl70, best_kl80 = kl70, kl80

    MAX_STEPS = 200
    WARMUP = 20
    T_kd = 1.25
    alpha_hid = 0.10
    dl = model.devices[-1]
    safe_ckpt = False
    step = 0
    skip_cnt = 0

    comp.train()
    while step < MAX_STEPS:
        t_upd = time.time()
        microbatches = prebake.sample_macro_packs(macro_seqs=12, max_pack_toks=1600, b_max=6, n_cont_fixed=2)
        macro_seqs = sum(len(mb) for mb in microbatches)
        n_cont = sum(1 for mb in microbatches for _, r in mb if r["is_cont"])
        n_qa = macro_seqs - n_cont
        macro_weight_sum = float(n_qa) * 1.0 + float(n_cont) * 0.75
        if not microbatches or macro_weight_sum <= 0:
            continue

        comp.zero_grad(set_to_none=True)
        all_ok = True
        loss_t = torch.zeros((), dtype=torch.float32, device=dl)
        qa_l_sum = torch.zeros((), dtype=torch.float32, device=dl)
        co_l_sum = torch.zeros((), dtype=torch.float32, device=dl)
        qa_n_tot = co_n_tot = 0

        for mb in microbatches:
            ok_mb = False
            try:
                ok_mb, l_m, ql_m, cl_m, qh_m, ch_m, qn_m, cn_m, _ = run_prebake_microbatch(
                    model, comp, mb, ple_embd_tok, T_kd, safe_ckpt,
                    scaler, macro_weight_sum, 0.75, alpha_hid,
                    qa_w_kd=1.0, qa_w_ce=0.0, multi_ratio_pair=None,
                )
                if ok_mb:
                    loss_t = loss_t + l_m; qa_l_sum = qa_l_sum + ql_m; co_l_sum = co_l_sum + cl_m
                    qa_n_tot += qn_m; co_n_tot += cn_m
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    safe_ckpt = True
                    gc.collect(); torch.cuda.empty_cache()
                    mid = max(1, len(mb) // 2)
                    ok_sub = 0
                    for sub in (mb[:mid], mb[mid:]):
                        if not sub: continue
                        o_s, l_s, ql_s, cl_s, _, _, qn_s, cn_s, _ = run_prebake_microbatch(
                            model, comp, sub, ple_embd_tok, T_kd, True,
                            scaler, macro_weight_sum, 0.75, alpha_hid,
                            qa_w_kd=1.0, qa_w_ce=0.0, multi_ratio_pair=None,
                        )
                        if o_s:
                            ok_sub += 1; loss_t = loss_t + l_s; qa_l_sum = qa_l_sum + ql_s; co_l_sum = co_l_sum + cl_s
                            qa_n_tot += qn_s; co_n_tot += cn_s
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
        if nxt <= WARMUP:
            mult = nxt / float(WARMUP)
        else:
            p = (nxt - WARMUP) / float(MAX_STEPS - WARMUP)
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = base_lrs[pg["group_name"]] * mult

        scaler.unscale_(opt)
        gn_leg = torch.nn.utils.clip_grad_norm_(legacy_p, 1.0, foreach=True).item()
        gn_nw  = torch.nn.utils.clip_grad_norm_(new_w_p,  1.0, foreach=True).item()
        gn_ng  = torch.nn.utils.clip_grad_norm_(new_g_p,  1.0, foreach=True).item()
        gnorm  = max(gn_leg, gn_nw, gn_ng)
        if (not (math.isfinite(gn_leg) and math.isfinite(gn_nw) and math.isfinite(gn_ng))) or gnorm > 500.0:
            skip_cnt += 1
            print(f"[KL200] SKIP step={nxt} gn={gnorm:.1f} skips={skip_cnt}", flush=True)
            scaler.update(); opt.zero_grad(set_to_none=True)
            continue

        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        dt = time.time() - t_upd
        if step % 5 == 0 or step == 1 or step == MAX_STEPS:
            print(
                f"[KL200] step={step:03d}/{MAX_STEPS} | loss={loss_t.item():.3f} (qaKL={qa_l_sum.item()/max(1,qa_n_tot):.3f}, coKL={co_l_sum.item()/max(1,co_n_tot):.3f}) | "
                f"gn={gn_leg:.1f}/{gn_nw:.1f}/{gn_ng:.1f} mult={mult:.2f} | dt={dt:.2f}s",
                flush=True
            )

        if step % 25 == 0 or step == MAX_STEPS:
            gc.collect(); torch.cuda.empty_cache()
            t_ev = time.time()
            ev = eval_teacher_fidelity(model, comp, val_cached, ratios=(0.30, 0.20), ple_embd_tok=ple_embd_tok, pack_bsz=4)
            kl70, ag70, ce70, h70, n70, d70 = ev[0.30]
            kl80, ag80, ce80, h80, n80, d80 = ev[0.20]
            print(f"[KL200] EVAL step={step:05d} ({time.time()-t_ev:.1f}s) @-70%: KL={kl70:.3f} agree={100*ag70:.1f}% ce={ce70:.3f} ({h70}/{n70}) | {d70}", flush=True)
            print(f"[KL200] EVAL step={step:05d} ({time.time()-t_ev:.1f}s) @-80%: KL={kl80:.3f} agree={100*ag80:.1f}% ce={ce80:.3f} ({h80}/{n80}) | {d80}", flush=True)
            if kl70 < best_kl70:
                best_kl70 = kl70
                atomic_save({"comp": _state_dict_fp16(comp), "step": step, "kl70": kl70, "ag70": ag70, "ce70": ce70}, best70_path)
                print(f"[KL200]   *** NEW BEST KL @-70% SAVED! KL={kl70:.3f} agree={100*ag70:.1f}% ***", flush=True)
            if kl80 < best_kl80:
                best_kl80 = kl80
                atomic_save({"comp": _state_dict_fp16(comp), "step": step, "kl80": kl80, "ag80": ag80, "ce80": ce80}, best80_path)
                print(f"[KL200]   *** NEW BEST KL @-80% SAVED! KL={kl80:.3f} agree={100*ag80:.1f}% ***", flush=True)
            del ev; gc.collect(); torch.cuda.empty_cache()

    atomic_save({"comp": _state_dict_fp16(comp), "step": step, "best_kl70": best_kl70, "best_kl80": best_kl80}, final_path)
    print(f"[KL200] DONE 200 steps in {(time.time()-t0)/60:.1f} min! Saved {final_path}", flush=True)

if __name__ == "__main__":
    main()

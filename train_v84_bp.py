"""v8.4 Turbo Pack Trainer: Bank-Separated Query-Aware Context Compressor on frozen Qwen4-35B-A3B (2x V100-16GB)."""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

torch.set_num_threads(2)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "runtime"))
from q4gguf import GGUFModel
from q4model import Q4Config, Q4Model, ple_rows as _ple_rows
from compressor_v83 import Full2048CompressorV83

# Uncheckpoint all 10 QSA attention layers (fits safely inside 2x 16GB V100 at Packed B=4)
UNCKPT_QSA = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def encode_qa_item(tk, item, max_ctx=768, max_ans=48):
    c, q, a = item["context"], item["question"], item["answer"]
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", add_special_tokens=False), dtype=np.int64)
    ctx_ids = np.array(tk.encode(c, add_special_tokens=False)[:max_ctx], dtype=np.int64)
    q_only_ids = np.array(tk.encode(q, add_special_tokens=False)[:128], dtype=np.int64)
    tail_str = f"\n\nQuestion: {q}\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    q_ids = np.array(tk.encode(tail_str, add_special_tokens=False), dtype=np.int64)
    ans_ids = np.array(tk.encode(a, add_special_tokens=False)[:max_ans], dtype=np.int64)
    return prefix_ids, ctx_ids, q_only_ids, q_ids, ans_ids


def encode_cont_item(tk, item, max_total=768, n_cont=96):
    c = item["context"]
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", add_special_tokens=False), dtype=np.int64)
    all_ids = np.array(tk.encode(c, add_special_tokens=False)[:max_total], dtype=np.int64)
    if len(all_ids) < 160:
        return None
    n_tgt = min(n_cont, max(32, len(all_ids) // 4))
    return prefix_ids, all_ids[:-n_tgt], all_ids[-n_tgt:]


@torch.no_grad()
def teacher_packed_tgt_logits(model: Q4Model, full_ids_list, n_tgts, max_pack_toks: int = 1600):
    dl = model.devices[-1]
    out = [None] * len(full_ids_list)
    i = 0
    while i < len(full_ids_list):
        sub_idx, tot_l = [], 0
        while i < len(full_ids_list) and (not sub_idx or tot_l + len(full_ids_list[i]) <= max_pack_toks):
            sub_idx.append(i)
            tot_l += len(full_ids_list[i])
            i += 1
        sub_seqs = [full_ids_list[j] for j in sub_idx]
        sub_nts = [n_tgts[j] for j in sub_idx]
        res_all = model.hidden_packed_tokens(sub_seqs)
        sel_idx, off = [], 0
        for seq, nt in zip(sub_seqs, sub_nts):
            L = len(seq)
            sel_idx.extend(range(off + L - nt - 1, off + L - 1))
            off += L
        res_tgt = res_all[torch.tensor(sel_idx, dtype=torch.long, device=res_all.device)].to(dl, non_blocking=True)
        mixed, _ = model.head_mix(res_tgt)
        logits_all = model.output(mixed).float().detach()
        for j, lg in zip(sub_idx, logits_all.split(sub_nts, dim=0)):
            out[j] = lg
    return out


def chunked_kd_ce_loss(mixed_tgt, output_layer, t_logits, y_tgt, is_cont: bool, T_kd: float = 1.25, chunk_toks: int = 16):
    N = mixed_tgt.shape[0]
    kd_sum = torch.zeros((), dtype=torch.float32, device=mixed_tgt.device)
    ce_sum = torch.zeros((), dtype=torch.float32, device=mixed_tgt.device)
    for s in range(0, N, chunk_toks):
        e = min(s + chunk_toks, N)
        s_log = output_layer(mixed_tgt[s:e]).float()
        t_log = t_logits[s:e].float()
        kd_sum = kd_sum + F.kl_div(
            F.log_softmax(s_log / T_kd, dim=-1),
            F.log_softmax(t_log / T_kd, dim=-1),
            log_target=True, reduction="sum",
        ) * (T_kd * T_kd)
        ce_sum = ce_sum + F.cross_entropy(s_log, y_tgt[s:e], reduction="sum")
    kd, ce = kd_sum / float(N), ce_sum / float(N)
    return (kd if is_cont else 0.5 * kd + 0.5 * ce), kd.detach(), ce.detach()


def get_lr(step: int, base_lr: float, warmup: int = 40, total_steps: int = 2000, min_lr: float = 1.5e-5) -> float:
    if step <= warmup:
        return base_lr * (step / float(warmup))
    prog = min(1.0, (step - warmup) / float(max(1, total_steps - warmup)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def sample_keep_ratio(step: int) -> float:
    u = random.random()
    if step < 40:
        return 0.30 if u < 0.40 else (0.20 if u < 0.70 else (0.50 if u < 0.90 else 0.70))
    return 0.20 if u < 0.45 else (0.30 if u < 0.80 else (0.15 if u < 0.90 else random.choice([0.50, 0.70])))


def run_packed_microbatch(model, comp, items, ple_embd_tok, T_kd, unckpt_layers):
    d0, dl = model.devices[0], model.devices[-1]
    B = len(items)
    with torch.no_grad():
        t_logits_list = teacher_packed_tgt_logits(model, [x[6] for x in items], [x[7] for x in items])
        e_pre, e_ctx, e_q, e_suf, y_tgt = [], [], [], [], []
        for is_cont, keep_r, prefix_ids, ctx_ids, q_only_ids, suffix_ids, full_ids, n_tgt in items:
            e_pre.append(model.embed(torch.tensor(prefix_ids, dtype=torch.long, device=d0)).float().detach())
            e_ctx.append(model.embed(torch.tensor(ctx_ids, dtype=torch.long, device=d0)).float().detach())
            e_q.append(model.embed(torch.tensor(q_only_ids, dtype=torch.long, device=d0)).float().detach() if q_only_ids is not None else None)
            e_suf.append(model.embed(torch.tensor(suffix_ids, dtype=torch.long, device=d0)).float().detach())
            y_tgt.append(torch.tensor(suffix_ids[-n_tgt:], dtype=torch.long, device=dl))

    seq_embeds, ple_toks_list, n_tgts = [], [], []
    for i, (is_cont, keep_r, prefix_ids, ctx_ids, q_only_ids, suffix_ids, full_ids, n_tgt) in enumerate(items):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            comp_emb = comp(e_ctx[i], keep_ratio=keep_r, E_query=e_q[i], use_ckpt=True)
        K = comp_emb.shape[0]
        seq_embeds.append(torch.cat([e_pre[i], comp_emb.float(), e_suf[i]], dim=0))
        ple_toks_list.append(np.concatenate([prefix_ids, np.full(K, ple_embd_tok, dtype=np.int64), suffix_ids]))
        n_tgts.append(n_tgt)

    res_all = model.hidden_packed_embeds(seq_embeds, ple_toks_list, unckpt_layers=unckpt_layers, use_ckpt=True)
    sel_idx, off = [], 0
    for se, nt in zip(seq_embeds, n_tgts):
        L = se.shape[0]
        sel_idx.extend(range(off + L - nt - 1, off + L - 1))
        off += L
    res_tgt = res_all[torch.tensor(sel_idx, dtype=torch.long, device=res_all.device)].to(dl, non_blocking=True)
    mixed_all, _ = model.head_mix(res_tgt)
    mixed_list = mixed_all.split(n_tgts, dim=0)

    total_loss = torch.zeros((), dtype=torch.float32, device=dl)
    sum_kd = sum_ce = 0.0
    for i, (is_cont, *_) in enumerate(items):
        l_i, kd_i, ce_i = chunked_kd_ce_loss(mixed_list[i], model.output, t_logits_list[i], y_tgt[i], is_cont=is_cont, T_kd=T_kd)
        total_loss = total_loss + l_i
        sum_kd += kd_i.item()
        sum_ce += ce_i.item()

    mean_loss = total_loss / float(B)
    if (not torch.isfinite(mean_loss)) or (not mean_loss.requires_grad):
        return False, 0.0, 0.0, 0.0
    mean_loss.backward()
    return True, mean_loss.item(), sum_kd / float(B), sum_ce / float(B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-gguf", required=True)
    ap.add_argument("--ple-gguf", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train-jsonl", required=True, help="JSONL with fields: context, question, answer")
    ap.add_argument("--out-dir", default="./checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=768)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--split-at", type=int, default=18)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    n_gpu = torch.cuda.device_count()
    devices = ["cuda:0", "cuda:1"] if n_gpu >= 2 else ["cuda:0"]
    for gi in range(len(devices)):
        torch.cuda.set_per_process_memory_fraction(0.94, gi)
        _a = torch.ones((16, 16), device=f"cuda:{gi}", dtype=torch.float16, requires_grad=True)
        (_a @ _a).sum().backward()
        del _a
        torch.cuda.empty_cache()

    g = GGUFModel(args.model_gguf, [args.ple_gguf])
    cfg = Q4Config.from_gguf(g, loop_passes=1)
    ple_embd_tok = int(g.hp("ple.image_token_id", cfg.ple_eos) or cfg.ple_eos)
    model = Q4Model(g, cfg, devices, split_at=args.split_at if len(devices) > 1 else 0)
    if cfg.ple_layers:
        _warm = np.full(8, ple_embd_tok, dtype=np.int64)
        _ = model.ple_embed(_warm, "cuda:0")
        model._ple_cache_pinned.update(int(r) for r in np.unique(_ple_rows(_warm, cfg)))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    tk = AutoTokenizer.from_pretrained(args.tokenizer)
    data = [json.loads(l) for l in open(args.train_jsonl, encoding="utf-8") if len(l) > 10]
    comp = Full2048CompressorV83(d=2048, n_heads=16, d_ff=2048, chunk_size=320, halo=64, train_noise_std=0.01).to("cuda:0")
    opt = torch.optim.AdamW(comp.parameters(), lr=args.lr, weight_decay=0.01, fused=True)

    step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        comp.load_state_dict(ck.get("comp", ck))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        print(f"[V8.4] Resumed at step={step}", flush=True)

    comp.train()
    while step < args.steps:
        items = []
        while len(items) < args.batch_size:
            it = data[random.randrange(len(data))]
            keep_r = sample_keep_ratio(step)
            if random.random() < 0.25:
                enc = encode_cont_item(tk, it, max_total=args.max_ctx, n_cont=96)
                if enc is None:
                    continue
                pre, ctx, cont = enc
                items.append((True, keep_r, pre, ctx, None, cont, np.concatenate([pre, ctx, cont]), len(cont)))
            else:
                pre, ctx, q_only, q_ids, ans = encode_qa_item(tk, it, max_ctx=args.max_ctx, max_ans=48)
                if len(ctx) < 20 or len(ans) < 1:
                    continue
                suf = np.concatenate([q_ids, ans])
                items.append((False, keep_r, pre, ctx, q_only, suf, np.concatenate([pre, ctx, suf]), len(ans)))

        t0 = time.time()
        comp.zero_grad(set_to_none=True)
        try:
            ok, lv, kv, cv = run_packed_microbatch(model, comp, items, ple_embd_tok, 1.25, UNCKPT_QSA)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "cublas_status_alloc_failed" in str(e).lower():
                comp.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
                continue
            raise
        if not ok:
            continue

        step += 1
        lr_cur = get_lr(step, args.lr, total_steps=args.steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        gn = torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0, foreach=True).item()
        if not math.isfinite(gn):
            opt.zero_grad(set_to_none=True); step -= 1; continue
        opt.step(); opt.zero_grad(set_to_none=True)
        print(f"[V8.4] step={step:05d} | loss={lv:.3f} (kd={kv:.3f}, ce={cv:.3f}) | gnorm={gn:.2f} lr={lr_cur:.1e} | dt={time.time()-t0:.2f}s", flush=True)
        if step % 25 == 0:
            atomic_save({"comp": comp.state_dict(), "opt": opt.state_dict(), "step": step}, os.path.join(args.out_dir, "latest.pt"))


if __name__ == "__main__":
    main()

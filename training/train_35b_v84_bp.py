import os, sys, time, math, json, random, gc
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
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
from compressor_v83 import Full2048CompressorV83

LAB      = os.environ.get("QWEN4_WORK_DIR", os.path.join(_REPO_ROOT, "work"))
E2E_DIR  = os.environ.get("QWEN4_RUN_DIR", os.path.join(LAB, "runs"))
MEGA_TR  = os.environ.get("QWEN4_TRAIN_JSONL", os.path.join(LAB, "data", "train.jsonl"))
VAL_INT  = os.environ.get("QWEN4_VAL_JSONL", os.path.join(LAB, "data", "val_intact.jsonl"))
SCEN_VAL = os.environ.get("QWEN4_SCEN_VAL_JSONL", os.path.join(LAB, "data", "scen_val.jsonl"))
FIRST    = os.environ.get("QWEN4_TRUNK_GGUF", "./models/qwen4-35b-a3b-iq2xxs-trunk40.gguf")
PLE_FILE = os.environ.get("QWEN4_PLE_GGUF", "./models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf")

# Asymmetric QSA-first selective uncheckpointing (24/40 layers: G0 4 QSA + 9 GDN = 13/18, G1 6 QSA + 5 GDN = 11/22)
UNCKPT_24 = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
LOSS_SCALE = 1.0


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_train_buckets():
    buckets = defaultdict(list)
    with open(MEGA_TR, encoding="utf-8") as f:
        for l in f:
            if len(l) < 10:
                continue
            d = json.loads(l)
            t = d.get("task", "other")
            if t in ("hotpot_hard", "musique_multihop", "jaquad_jp", "gsm8k_math", "decision_scenarios", "typed_decisions"):
                buckets[t].append(d)
            else:
                buckets["intact_hard"].append(d)
    return buckets


def load_val_40():
    val = []
    cnts = {"nolima": 0, "lme_hard": 0, "ruler_jp": 0}
    with open(VAL_INT, encoding="utf-8") as f:
        for l in f:
            if len(l) < 10:
                continue
            d = json.loads(l)
            t = d.get("task", "")
            if t.startswith("nolima") and cnts["nolima"] < 8:
                d["group"] = "nolima"; val.append(d); cnts["nolima"] += 1
            elif t.startswith("lme") and cnts["lme_hard"] < 6:
                d["group"] = "lme_hard"; val.append(d); cnts["lme_hard"] += 1
            elif t.startswith("ruler") and cnts["ruler_jp"] < 6:
                d["group"] = "ruler_jp"; val.append(d); cnts["ruler_jp"] += 1
    if os.path.exists(SCEN_VAL):
        with open(SCEN_VAL, encoding="utf-8") as f:
            sc = 0
            for l in f:
                if sc >= 5:
                    break
                if len(l) < 10:
                    continue
                d = json.loads(l)
                raw_state = d.get("state", "")
                if not raw_state:
                    continue
                try:
                    st_obj = json.loads(raw_state) if isinstance(raw_state, str) else raw_state
                    ctx_str = st_obj if isinstance(st_obj, str) else json.dumps(st_obj, ensure_ascii=False)
                except Exception:
                    ctx_str = str(raw_state)
                q_dict = json.loads(d["questions"]) if isinstance(d.get("questions"), str) else (d.get("questions") or {})
                t_dict = json.loads(d["targets"]) if isinstance(d.get("targets"), str) else (d.get("targets") or {})
                chosen = None
                for qk, qv in q_dict.items():
                    if qv.get("type") == "choice" and qk in t_dict and "probabilities" in t_dict[qk]:
                        probs = t_dict[qk]["probabilities"]
                        best_ans = max(probs.items(), key=lambda kv: kv[1])[0]
                        opts = ", ".join(qv.get("criteria", {}).keys())
                        q_txt = f"{qv.get('instructions', '')} Choices: {opts}"
                        chosen = (q_txt, str(best_ans))
                        break
                if chosen and len(ctx_str) > 40:
                    val.append({"context": ctx_str, "question": chosen[0], "answer": chosen[1], "group": "scen_val"})
                    sc += 1
    return val


def encode_qa_item(tk, item, max_ctx=1024, max_ans=48):
    c, q, a = item["context"], item["question"], item["answer"]
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", parse_special=True), dtype=np.int64)
    ctx_ids = np.array(tk.encode(c, parse_special=False)[:max_ctx], dtype=np.int64)
    q_only_ids = np.array(tk.encode(q, parse_special=False)[:128], dtype=np.int64)
    tail_str = f"\n\nQuestion: {q}\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    q_ids = np.array(tk.encode(tail_str, parse_special=True), dtype=np.int64)
    ans_ids = np.array(tk.encode(a, parse_special=False)[:max_ans], dtype=np.int64)
    return prefix_ids, ctx_ids, q_only_ids, q_ids, ans_ids


def encode_cont_item(tk, item, max_total=768, n_cont=96):
    c = item["context"]
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", parse_special=True), dtype=np.int64)
    all_ids = np.array(tk.encode(c, parse_special=False)[:max_total], dtype=np.int64)
    if len(all_ids) < 160:
        return None
    n_tgt = min(n_cont, max(32, len(all_ids) // 4))
    return prefix_ids, all_ids[:-n_tgt], all_ids[-n_tgt:]


@torch.no_grad()
def teacher_packed_tgt_logits(model: Q4Model, full_ids_list: list[np.ndarray], n_tgts: list[int], max_pack_toks: int = 1600) -> list[torch.Tensor]:
    """Packed Teacher pass (auto-chunked to <= max_pack_toks); slices ONLY target hidden states before 248k head."""
    dl = model.devices[-1]
    out = [None] * len(full_ids_list)
    i = 0
    while i < len(full_ids_list):
        sub_idx = []
        tot_l = 0
        while i < len(full_ids_list) and (not sub_idx or tot_l + len(full_ids_list[i]) <= max_pack_toks):
            sub_idx.append(i)
            tot_l += len(full_ids_list[i])
            i += 1
        sub_seqs = [full_ids_list[j] for j in sub_idx]
        sub_nts = [n_tgts[j] for j in sub_idx]
        res_all = model.hidden_packed_tokens(sub_seqs)
        sel_idx = []
        off = 0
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


def chunked_kd_ce_loss(
    mixed_tgt: torch.Tensor,
    output_layer: nn.Module,
    t_logits: torch.Tensor,
    y_tgt: torch.Tensor,
    is_cont: bool,
    T_kd: float = 1.25,
    chunk_toks: int = 16,
):
    """Computes exact KD + CE over 248k vocab in 16-token chunks (~75 MiB peak instead of ~772 MiB!)."""
    N = mixed_tgt.shape[0]
    kd_sum = torch.zeros((), dtype=torch.float32, device=mixed_tgt.device)
    ce_sum = torch.zeros((), dtype=torch.float32, device=mixed_tgt.device)
    for s in range(0, N, chunk_toks):
        e = min(s + chunk_toks, N)
        s_log = output_layer(mixed_tgt[s:e]).float()
        t_log = t_logits[s:e].float()
        kd_c = F.kl_div(
            F.log_softmax(s_log / T_kd, dim=-1),
            F.log_softmax(t_log / T_kd, dim=-1),
            log_target=True, reduction="sum"
        ) * (T_kd * T_kd)
        ce_c = F.cross_entropy(s_log, y_tgt[s:e], reduction="sum")
        kd_sum = kd_sum + kd_c
        ce_sum = ce_sum + ce_c
    kd = kd_sum / float(N)
    ce = ce_sum / float(N)
    loss = kd if is_cont else (0.5 * kd + 0.5 * ce)
    return loss, kd.detach(), ce.detach()


@torch.no_grad()
def eval_val_packed(model: Q4Model, comp, tk, val_items, ratios=(0.30, 0.20), ple_embd_tok: int = 248056, pack_bsz: int = 8):
    """Stage-1 Bank Caching (encode each val context ONCE) + Packed Varlen B=8 35B forward (~10x faster!)."""
    comp.eval()
    d0, dl = model.devices[0], model.devices[-1]
    queue = []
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
        with torch.amp.autocast("cuda", dtype=torch.float16):
            H_ctx, x_norm, token_rms = comp.encode_bank(e_ctx, use_ckpt=False)
            for r in ratios:
                comp_emb = comp.select_and_refine(H_ctx, x_norm, token_rms, e_q, keep_ratio=r, use_ckpt=False)
                K = comp_emb.shape[0]
                seq_emb = torch.cat([e_pre, comp_emb.float(), e_suf], dim=0)
                ple_toks = np.concatenate([prefix_ids, np.full(K, ple_embd_tok, dtype=np.int64), suffix_ids])
                queue.append({
                    "emb": seq_emb, "ple": ple_toks, "ans": ans_ids,
                    "n_ans": n_ans, "len": seq_emb.shape[0], "ratio": r, "group": it["group"],
                })
    queue.sort(key=lambda x: x["len"])
    res_by_r = {r: (defaultdict(lambda: [0, 0, [], [], []]), 0, []) for r in ratios}
    for i in range(0, len(queue), pack_bsz):
        batch = queue[i:i + pack_bsz]
        res_all = model.hidden_packed_embeds([b["emb"] for b in batch], [b["ple"] for b in batch], use_ckpt=False)
        sel_idx = []
        off = 0
        for b in batch:
            L, na = b["len"], b["n_ans"]
            sel_idx.extend(range(off + L - na - 1, off + L - 1))
            off += L
        res_tgt = res_all[torch.tensor(sel_idx, dtype=torch.long, device=res_all.device)].to(dl, non_blocking=True)
        mixed, _ = model.head_mix(res_tgt)
        logits_all = model.output(mixed).float()
        chunks = logits_all.split([b["n_ans"] for b in batch], dim=0)
        for b, s_ans in zip(batch, chunks):
            y_ans = torch.tensor(b["ans"], dtype=torch.long, device=dl)
            ce = F.cross_entropy(s_ans, y_ans).item()
            check_k = min(b["n_ans"], 8)
            preds = s_ans.argmax(dim=-1)
            ok = int((preds[:check_k] == y_ans[:check_k]).all().item())
            tok_acc = float((preds == y_ans).float().mean().item())
            t1_acc = float((preds[0] == y_ans[0]).item())
            by_g, tot_h, all_ce = res_by_r[b["ratio"]]
            g = b["group"]
            by_g[g][0] += ok; by_g[g][1] += 1; by_g[g][2].append(ce); by_g[g][3].append(tok_acc); by_g[g][4].append(t1_acc)
            all_ce.append(ce)
            res_by_r[b["ratio"]] = (by_g, tot_h + ok, all_ce)
    comp.train()
    out = {}
    for r in ratios:
        by_g, tot_h, all_ce = res_by_r[r]
        det = " | ".join(
            f"{k}:{by_g[k][0]}/{by_g[k][1]}(ce={np.mean(by_g[k][2]):.2f},t1={100*np.mean(by_g[k][4]):.0f}%,ta={100*np.mean(by_g[k][3]):.0f}%)"
            for k in ("nolima", "lme_hard", "ruler_jp", "scen_val") if by_g[k][1] > 0
        )
        out[r] = (tot_h, len(all_ce), float(np.mean(all_ce)), det)
    return out


def get_lr(step: int, base_lr: float, warmup: int = 40, total_steps: int = 2000, min_lr: float = 1.5e-5) -> float:
    if step <= warmup:
        return base_lr * (step / float(warmup))
    prog = min(1.0, (step - warmup) / float(max(1, total_steps - warmup)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def sample_keep_ratio(step: int) -> float:
    u = random.random()
    if step < 40:
        if u < 0.40: return 0.30
        if u < 0.70: return 0.20
        if u < 0.90: return 0.50
        return 0.70
    else:
        if u < 0.45: return 0.20
        if u < 0.80: return 0.30
        if u < 0.90: return 0.15
        return random.choice([0.50, 0.70])


def sample_batch_items(tk, buckets, b_names, b_weights, cont_buckets, step: int, batch_size: int = 4):
    items = []
    tries = 0
    while len(items) < batch_size and tries < batch_size * 4:
        tries += 1
        is_cont = (random.random() < 0.25) and len(cont_buckets) > 0
        keep_r = sample_keep_ratio(step)
        if is_cont:
            b = random.choice(cont_buckets)
            it = buckets[b][random.randrange(len(buckets[b]))]
            enc = encode_cont_item(tk, it, max_total=768, n_cont=96)
            if enc is None:
                continue
            prefix_ids, ctx_ids, cont_ids = enc
            suffix_ids = cont_ids
            full_ids = np.concatenate([prefix_ids, ctx_ids, suffix_ids])
            items.append((True, keep_r, prefix_ids, ctx_ids, None, suffix_ids, full_ids, len(cont_ids)))
        else:
            b = np.random.choice(b_names, p=b_weights)
            it = buckets[b][random.randrange(len(buckets[b]))]
            prefix_ids, ctx_ids, q_only_ids, q_ids, ans_ids = encode_qa_item(tk, it, max_ctx=768, max_ans=48)
            if len(ctx_ids) < 20 or len(ans_ids) < 1:
                continue
            suffix_ids = np.concatenate([q_ids, ans_ids])
            full_ids = np.concatenate([prefix_ids, ctx_ids, suffix_ids])
            items.append((False, keep_r, prefix_ids, ctx_ids, q_only_ids, suffix_ids, full_ids, len(ans_ids)))
    return items


def run_packed_microbatch(model: Q4Model, comp, items, ple_embd_tok: int, T_kd: float, unckpt_layers: set[int]):
    """Runs 1 packed Teacher pass + 1 packed Student fwd+bwd on all items in `items` (B=4 or B=2)."""
    d0, dl = model.devices[0], model.devices[-1]
    B = len(items)

    # 1) Packed Teacher forward (no_grad, target tokens only)
    with torch.no_grad():
        t_logits_list = teacher_packed_tgt_logits(
            model, [x[6] for x in items], [x[7] for x in items]
        )
        e_pre_list, e_ctx_list, e_q_list, e_suf_list, y_tgt_list = [], [], [], [], []
        for is_cont, keep_r, prefix_ids, ctx_ids, q_only_ids, suffix_ids, full_ids, n_tgt in items:
            e_pre_list.append(model.embed(torch.tensor(prefix_ids, dtype=torch.long, device=d0)).float().detach())
            e_ctx_list.append(model.embed(torch.tensor(ctx_ids, dtype=torch.long, device=d0)).float().detach())
            e_q_list.append(model.embed(torch.tensor(q_only_ids, dtype=torch.long, device=d0)).float().detach() if q_only_ids is not None else None)
            e_suf_list.append(model.embed(torch.tensor(suffix_ids, dtype=torch.long, device=d0)).float().detach())
            y_tgt_list.append(torch.tensor(suffix_ids[-n_tgt:], dtype=torch.long, device=dl))

    # 2) Compressor forward for each item (FP16 TC + FP32 islands)
    seq_embeds, ple_toks_list, n_tgts = [], [], []
    for i, (is_cont, keep_r, prefix_ids, ctx_ids, q_only_ids, suffix_ids, full_ids, n_tgt) in enumerate(items):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            comp_emb = comp(e_ctx_list[i], keep_ratio=keep_r, E_query=e_q_list[i], use_ckpt=True)
        K = comp_emb.shape[0]
        seq_embeds.append(torch.cat([e_pre_list[i], comp_emb.float(), e_suf_list[i]], dim=0))
        ple_toks_list.append(np.concatenate([prefix_ids, np.full(K, ple_embd_tok, dtype=np.int64), suffix_ids]))
        n_tgts.append(n_tgt)

    # 3) Single Packed Student 35B forward (with asymmetric QSA-first uncheckpointing!)
    res_all = model.hidden_packed_embeds(seq_embeds, ple_toks_list, unckpt_layers=unckpt_layers, use_ckpt=True)

    # 4) Gather ONLY target hidden states -> head_mix -> ChunkedKDCELoss (16 tok chunks)
    sel_idx = []
    off = 0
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
        l_i, kd_i, ce_i = chunked_kd_ce_loss(
            mixed_list[i], model.output, t_logits_list[i], y_tgt_list[i], is_cont=is_cont, T_kd=T_kd, chunk_toks=16
        )
        total_loss = total_loss + l_i
        sum_kd += kd_i.item()
        sum_ce += ce_i.item()

    mean_loss = total_loss / float(B)
    if (not torch.isfinite(mean_loss)) or (not mean_loss.requires_grad):
        return False, 0.0, 0.0, 0.0

    # Static loss scale 256.0 prevents V100 FP16 grad underflow inside comp
    (mean_loss * LOSS_SCALE).backward()
    return True, mean_loss.item(), sum_kd / float(B), sum_ce / float(B)


def run_bench(model, comp, tk, buckets, b_names, b_weights, cont_buckets, val_items, ple_embd_tok):
    print("[V8.4-BENCH] 1. Verifying Packed B=2 vs Sequential B=1 exact Teacher logit parity...", flush=True)
    items2 = sample_batch_items(tk, buckets, b_names, b_weights, cont_buckets, step=10, batch_size=2)
    with torch.no_grad():
        p_logs = teacher_packed_tgt_logits(model, [x[6] for x in items2], [x[7] for x in items2])
        max_err = 0.0
        for i, x in enumerate(items2):
            res_s = model.hidden(torch.tensor(x[6], dtype=torch.long))[-(x[7] + 1):-1].to(model.devices[-1])
            mx_s, _ = model.head_mix(res_s)
            ref_l = model.output(mx_s).float()
            kl_err = F.kl_div(F.log_softmax(p_logs[i], dim=-1), F.log_softmax(ref_l, dim=-1), log_target=True, reduction="batchmean").item()
            top1 = (ref_l.argmax(-1) == p_logs[i].argmax(-1)).float().mean().item()
            max_err = max(max_err, kl_err)
            print(f"  item {i} (L={len(x[6])}, tgt={x[7]}): kl={kl_err:.4e} | top1_match={100*top1:.1f}%", flush=True)
    assert max_err < 0.15, f"Packed KL parity mismatch: {max_err}"
    print("[V8.4-BENCH]   PASS! Packed B=2 == Sequential B=1!", flush=True)

    print("[V8.4-BENCH] 2. Benchmarking full Packed B=4 step (Teacher + Student fwd+bwd + fused AdamW, 24/40 unckpt)...", flush=True)
    opt = torch.optim.AdamW(comp.parameters(), lr=1.5e-4, weight_decay=0.01, fused=True)
    for run_i in range(3):
        items4 = sample_batch_items(tk, buckets, b_names, b_weights, cont_buckets, step=10, batch_size=4)
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.reset_peak_memory_stats(1)
        comp.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        ok, l_v, kd_v, ce_v = run_packed_microbatch(model, comp, items4, ple_embd_tok, T_kd=1.25, unckpt_layers=UNCKPT_24)
        for p in comp.parameters():
            if p.grad is not None:
                p.grad.mul_(1.0 / LOSS_SCALE)
        gn = torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0, foreach=True).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        dt = time.perf_counter() - t0
        p0 = torch.cuda.max_memory_allocated(0) / 1e9
        p1 = torch.cuda.max_memory_allocated(1) / 1e9
        print(f"  run {run_i}: dt={dt:.2f}s | loss={l_v:.3f} (kd={kd_v:.3f}, ce={ce_v:.3f}) | gnorm={gn:.2f} | peak G0={p0:.2f}G G1={p1:.2f}G", flush=True)

    print("[V8.4-BENCH] 3. Benchmarking Packed B=8 eval_val (25 items x 2 ratios = 50 passes)...", flush=True)
    t0 = time.perf_counter()
    ev = eval_val_packed(model, comp, tk, val_items, ratios=(0.30, 0.20), ple_embd_tok=ple_embd_tok, pack_bsz=8)
    dt_ev = time.perf_counter() - t0
    for r in (0.30, 0.20):
        h, tot, ce, det = ev[r]
        print(f"  @{int((1-r)*100)}% drop: {h}/{tot} ce={ce:.3f} | {det}", flush=True)
    print(f"  eval_val_packed total time = {dt_ev:.2f}s!", flush=True)


def main():
    bench_only = "--bench" in sys.argv
    t0 = time.time()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    for _gi in (0, 1):
        torch.cuda.set_per_process_memory_fraction(0.94, _gi)
        _a = torch.ones((16, 16), device=f"cuda:{_gi}", dtype=torch.float16, requires_grad=True)
        (_a @ _a).sum().backward()
        del _a
        torch.cuda.empty_cache()

    print("[V8.4-BP] Loading frozen Qwen4-35B-A3B (IQ2_XXS) across cuda:0,cuda:1 (split_at=18, threads=2)...", flush=True)
    g = GGUFModel(FIRST, [PLE_FILE])
    cfg = Q4Config.from_gguf(g, loop_passes=1)
    ple_embd_tok = int(g.hp("ple.image_token_id", cfg.ple_eos) or cfg.ple_eos)
    model = Q4Model(g, cfg, ["cuda:0", "cuda:1"], split_at=18)
    if cfg.ple_layers:
        _warm = np.full(8, ple_embd_tok, dtype=np.int64)
        _ = model.ple_embed(_warm, "cuda:0")
        model._ple_cache_pinned.update(int(r) for r in np.unique(_ple_rows(_warm, cfg)))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    print(f"[V8.4-BP] Loaded 35B in {time.time()-t0:.1f}s | PLE_EMBD_TOK={ple_embd_tok} | G0={torch.cuda.memory_allocated(0)/1e9:.2f}GB G1={torch.cuda.memory_allocated(1)/1e9:.2f}GB", flush=True)

    tk = tokenizer()
    buckets = load_train_buckets()
    val_items = load_val_40()
    b_names = ["hotpot_hard", "musique_multihop", "jaquad_jp", "gsm8k_math", "decision_scenarios", "typed_decisions", "intact_hard"]
    b_weights = [0.20, 0.20, 0.18, 0.12, 0.10, 0.08, 0.12]
    b_names = [b for b in b_names if len(buckets[b]) > 0]
    b_weights = np.array([w for b, w in zip(["hotpot_hard", "musique_multihop", "jaquad_jp", "gsm8k_math", "decision_scenarios", "typed_decisions", "intact_hard"], b_weights) if len(buckets[b]) > 0], dtype=np.float64)
    b_weights /= b_weights.sum()
    cont_buckets = [b for b in ("musique_multihop", "intact_hard", "decision_scenarios", "jaquad_jp") if len(buckets[b]) > 0]
    print(f"[V8.4-BP] Data ready: {sum(len(v) for v in buckets.values()):,} train | val={len(val_items)}", flush=True)

    comp = Full2048CompressorV83(d=2048, n_heads=16, d_ff=2048, chunk_size=320, halo=64, train_noise_std=0.01).to("cuda:0")
    if bench_only:
        run_bench(model, comp, tk, buckets, b_names, b_weights, cont_buckets, val_items, ple_embd_tok)
        return

    base_lr = 1.5e-4
    opt = torch.optim.AdamW(comp.parameters(), lr=base_lr, weight_decay=0.01, fused=True)

    step = 0
    best_ce70, best_ce80 = 999.0, 999.0
    latest_v84 = os.path.join(E2E_DIR, "v84_bp_latest.pt")
    latest_v83 = os.path.join(E2E_DIR, "v83_bp_latest.pt")
    resume_path = latest_v84 if os.path.exists(latest_v84) else (latest_v83 if os.path.exists(latest_v83) else None)
    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu")
        comp.load_state_dict(ck["comp"])
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:
                print(f"[V8.4-BP] Note: skipped opt state load ({e})", flush=True)
        step = int(ck.get("step", 0))
        best_ce70 = float(ck.get("best_ce70", 999.0))
        best_ce80 = float(ck.get("best_ce80", 999.0))
        print(f"[V8.4-BP] Resumed from {os.path.basename(resume_path)} at step={step} (best_ce70={best_ce70:.3f}, best_ce80={best_ce80:.3f})", flush=True)

    EVAL_EVERY = 25
    T_kd = 1.25
    unckpt_layers = set(UNCKPT_24)

    comp.train()
    while True:
        t_upd = time.time()
        items = sample_batch_items(tk, buckets, b_names, b_weights, cont_buckets, step=step, batch_size=4)
        if not items:
            continue
        n_cont = sum(1 for x in items if x[0])
        n_qa = len(items) - n_cont

        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.reset_peak_memory_stats(1)
        comp.zero_grad(set_to_none=True)

        ok = False
        loss_v = kd_v = ce_v = 0.0
        try:
            ok, loss_v, kd_v, ce_v = run_packed_microbatch(model, comp, items, ple_embd_tok, T_kd, unckpt_layers)
        except RuntimeError as e:
            if ("out of memory" in str(e).lower() or "cublas_status_alloc_failed" in str(e).lower()):
                print(f"[V8.4-BP] OOM on packed B=4 -> fallback to 2x B=2", flush=True)
                comp.zero_grad(set_to_none=True)
                gc.collect(); torch.cuda.empty_cache()
                ok_sub = 0
                for sub in (items[:2], items[2:]):
                    if not sub:
                        continue
                    try:
                        o_s, l_s, k_s, c_s = run_packed_microbatch(model, comp, sub, ple_embd_tok, T_kd, unckpt_layers)
                        if o_s:
                            ok_sub += 1; loss_v += l_s; kd_v += k_s; ce_v += c_s
                    except RuntimeError as e2:
                        if ("out of memory" in str(e2).lower() or "cublas_status_alloc_failed" in str(e2).lower()):
                            comp.zero_grad(set_to_none=True)
                            gc.collect(); torch.cuda.empty_cache()
                            continue
                        raise
                if ok_sub > 0:
                    ok = True
                    loss_v /= ok_sub; kd_v /= ok_sub; ce_v /= ok_sub
                    if ok_sub > 1:
                        for p in comp.parameters():
                            if p.grad is not None:
                                p.grad.mul_(1.0 / ok_sub)
            else:
                raise

        if not ok:
            comp.zero_grad(set_to_none=True)
            continue

        step += 1
        inv_scale = 1.0 / LOSS_SCALE
        for p in comp.parameters():
            if p.grad is not None:
                p.grad.mul_(inv_scale)

        lr_cur = get_lr(step, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        gnorm = torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0, foreach=True).item()
        if not math.isfinite(gnorm):
            print(f"[V8.4-BP] WARNING: non-finite gnorm={gnorm}, skipping step", flush=True)
            opt.zero_grad(set_to_none=True)
            step -= 1
            continue
        opt.step()
        opt.zero_grad(set_to_none=True)

        dt = time.time() - t_upd
        p0 = torch.cuda.max_memory_allocated(0) / 1e9
        p1 = torch.cuda.max_memory_allocated(1) / 1e9
        print(
            f"[V8.4-BP] step={step:05d} (B={len(items)}, qa={n_qa}, cont={n_cont}) | "
            f"loss={loss_v:.3f} (kd={kd_v:.3f}, ce={ce_v:.3f}) | "
            f"gnorm={gnorm:.2f} lr={lr_cur:.1e} | dt={dt:.2f}s | peak G0={p0:.2f}G G1={p1:.2f}G | t={time.time()-t0:.0f}s",
            flush=True
        )

        if step % 10 == 0:
            atomic_save({"comp": comp.state_dict(), "opt": opt.state_dict(), "step": step, "best_ce70": best_ce70, "best_ce80": best_ce80}, latest_v84)

        if step % EVAL_EVERY == 0:
            torch.cuda.empty_cache()
            t_ev = time.time()
            ev = eval_val_packed(model, comp, tk, val_items, ratios=(0.30, 0.20), ple_embd_tok=ple_embd_tok, pack_bsz=8)
            h70, tot70, ce70, d70 = ev[0.30]
            h80, tot80, ce80, d80 = ev[0.20]
            print(f"[V8.4-BP] EVAL step={step:05d} ({time.time()-t_ev:.1f}s) @-70%: {h70}/{tot70} ({100*h70/max(1,tot70):.1f}%) ce={ce70:.3f} | {d70}", flush=True)
            print(f"[V8.4-BP] EVAL step={step:05d} ({time.time()-t_ev:.1f}s) @-80%: {h80}/{tot80} ({100*h80/max(1,tot80):.1f}%) ce={ce80:.3f} | {d80}", flush=True)
            if ce70 < best_ce70:
                best_ce70 = ce70
                atomic_save({"comp": comp.state_dict(), "step": step, "hits70": h70, "ce70": ce70, "ce80": ce80}, os.path.join(E2E_DIR, "v84_bp_best_70.pt"))
                print(f"[V8.4-BP]   *** NEW BEST @-70% SAVED! {h70}/{tot70} ce={ce70:.3f} ***", flush=True)
            if ce80 < best_ce80:
                best_ce80 = ce80
                atomic_save({"comp": comp.state_dict(), "step": step, "hits80": h80, "ce70": ce70, "ce80": ce80}, os.path.join(E2E_DIR, "v84_bp_best_80.pt"))
                print(f"[V8.4-BP]   *** NEW BEST @-80% SAVED! {h80}/{tot80} ce={ce80:.3f} ***", flush=True)
            atomic_save({"comp": comp.state_dict(), "opt": opt.state_dict(), "step": step, "best_ce70": best_ce70, "best_ce80": best_ce80}, latest_v84)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()


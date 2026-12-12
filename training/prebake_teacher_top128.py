import os, sys, time, json, random, argparse
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("engine", "compressor", "training"):
    _p = os.path.join(_REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
from q4gguf import GGUFModel
from q4model import Q4Config, Q4Model
from tokenizer_compat import tokenizer

LAB        = os.environ.get("QWEN4_WORK_DIR", os.path.join(_REPO_ROOT, "work"))
MEGA_TR    = os.environ.get("QWEN4_TRAIN_JSONL", os.path.join(LAB, "data", "train.jsonl"))
OUT_DIR    = os.environ.get("QWEN4_PREBAKE_DIR", os.path.join(LAB, "data", "prebake_top128"))
FIRST      = os.environ.get("QWEN4_TRUNK_GGUF", "./models/qwen4-35b-a3b-iq2xxs-trunk40.gguf")
PLE_FILE   = os.environ.get("QWEN4_PLE_GGUF", "./models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf")


def load_rebalanced_buckets():
    """Loads strictly public web datasets from mega_train_60k.jsonl (zero synthetic data)."""
    buckets = defaultdict(list)
    with open(MEGA_TR, encoding="utf-8") as f:
        for line in f:
            if len(line) < 10:
                continue
            d = json.loads(line)
            t = d.get("task", "other")
            if t.startswith("nolima"):
                continue  # held out strictly for eval
            elif t in ("hotpot_hard", "musique_multihop", "jaquad_jp", "gsm8k_math", "decision_scenarios", "typed_decisions"):
                buckets[t].append(d)
            else:
                buckets["intact_hard"].append(d)
    return buckets


def encode_qa_item(tk, item, max_ctx=1536, max_ans=48):
    c, q, a = item["context"], item["question"], item["answer"]
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", parse_special=True), dtype=np.int32)
    ctx_ids = np.array(tk.encode(c, parse_special=False)[:max_ctx], dtype=np.int32)
    q_only_ids = np.array(tk.encode(q, parse_special=False)[:128], dtype=np.int32)
    tail_str = f"\n\nQuestion: {q}\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    q_ids = np.array(tk.encode(tail_str, parse_special=True), dtype=np.int32)
    ans_ids = np.array(tk.encode(a, parse_special=False)[:max_ans], dtype=np.int32)
    return prefix_ids, ctx_ids, q_only_ids, q_ids, ans_ids


def encode_cont_item(tk, item, max_total=1536, n_cont=96):
    c = item["context"]
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", parse_special=True), dtype=np.int32)
    all_ids = np.array(tk.encode(c, parse_special=False)[:max_total], dtype=np.int32)
    if len(all_ids) < 160:
        return None
    n_tgt = min(n_cont, max(32, len(all_ids) // 4))
    return prefix_ids, all_ids[:-n_tgt], all_ids[-n_tgt:]


@torch.inference_mode()
def teacher_bake_batch(
    model: Q4Model,
    full_ids_list: list[np.ndarray],
    n_tgts: list[int],
    y_tgts_list: list[np.ndarray],
    top_k: int = 128,
    T_kd: float = 1.25,
    max_pack_toks: int = 4096,
):
    """
    Packed inference-mode Teacher forward with:
      - High-fill packing (max_pack_toks=4096)
      - Chunked lm_head + topk(128) (64-tok chunks) to keep GPU1 peak VRAM low
      - Saves Post-RMSNorm `hid_tgt` ([n_tgt, 2048] FP16 = 4 KB/tok) for Final-Layer Hidden Alignment
      - Computes exact `teacher_ce` per sequence for synthetic NoLiMa quality gating
    """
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
        sub_seqs = [full_ids_list[j].astype(np.int64) for j in sub_idx]
        sub_nts = [n_tgts[j] for j in sub_idx]
        res_all = model.hidden_packed_tokens(sub_seqs)
        sel_idx = []
        off = 0
        for seq, nt in zip(sub_seqs, sub_nts):
            L = len(seq)
            sel_idx.extend(range(off + L - nt - 1, off + L - 1))
            off += L
        res_tgt = res_all[torch.tensor(sel_idx, dtype=torch.long, device=res_all.device)].to(dl, non_blocking=True)
        mixed, _ = model.head_mix(res_tgt)  # exact post-RMSNorm vector right before model.output!

        # Concatenate targets for fast vectorized CE calculation
        y_all = torch.tensor(np.concatenate([y_tgts_list[j] for j in sub_idx]), dtype=torch.long, device=dl)

        # Chunked lm_head + topk(128) + CE (64 tokens at a time)
        top_vals_list, top_idxs_list, lse1_list, lseT_list, ce_tok_list = [], [], [], [], []
        N_tot = mixed.shape[0]
        for s in range(0, N_tot, 64):
            e = min(s + 64, N_tot)
            lg = model.output(mixed[s:e]).float()
            lse1 = torch.logsumexp(lg, dim=-1)
            lseT = torch.logsumexp(lg / T_kd, dim=-1)
            tv, ti = torch.topk(lg, k=top_k, dim=-1)
            ce_tok = F.cross_entropy(lg, y_all[s:e], reduction="none")
            top_vals_list.append(tv.to(torch.float16).cpu())
            top_idxs_list.append(ti.to(torch.int32).cpu())
            lse1_list.append(lse1.cpu())
            lseT_list.append(lseT.cpu())
            ce_tok_list.append(ce_tok.cpu())

        hid_cpu = mixed.to(torch.float16).cpu()
        tv_all = torch.cat(top_vals_list, dim=0)
        ti_all = torch.cat(top_idxs_list, dim=0)
        l1_all = torch.cat(lse1_list, dim=0)
        lT_all = torch.cat(lseT_list, dim=0)
        ce_all = torch.cat(ce_tok_list, dim=0)

        off = 0
        for j, nt in zip(sub_idx, sub_nts):
            out[j] = {
                "top_val":    tv_all[off:off + nt].clone(),
                "top_idx":    ti_all[off:off + nt].clone(),
                "lse_1":      l1_all[off:off + nt].clone(),
                "lse_T":      lT_all[off:off + nt].clone(),
                "hid_tgt":    hid_cpu[off:off + nt].clone(),
                "teacher_ce": float(ce_all[off:off + nt].mean().item()),
            }
            off += nt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--num_seqs", type=int, default=20000)
    ap.add_argument("--shard_size", type=int, default=500)
    ap.add_argument("--top_k", type=int, default=128)
    ap.add_argument("--T_kd", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_pack_toks", type=int, default=4096)
    ap.add_argument("--split_at", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    for _gi in (0, 1):
        torch.cuda.set_per_process_memory_fraction(0.92, _gi)

    t0 = time.time()
    print(f"[PREBAKE-V2] Loading frozen Qwen4-35B-A3B (IQ2_XXS, split_at={args.split_at}, max_pack={args.max_pack_toks})...", flush=True)
    g = GGUFModel(FIRST, [PLE_FILE])
    cfg = Q4Config.from_gguf(g, loop_passes=1)
    model = Q4Model(g, cfg, ["cuda:0", "cuda:1"], split_at=args.split_at)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    print(f"[PREBAKE-V2] Loaded 35B in {time.time()-t0:.1f}s | G0={torch.cuda.memory_allocated(0)/1e9:.2f}G G1={torch.cuda.memory_allocated(1)/1e9:.2f}G", flush=True)

    tk = tokenizer()
    buckets = load_rebalanced_buckets()
    # Shuffle nolima bucket so each unique synthetic item is drawn sequentially without duplicates!
    random.shuffle(buckets["nolima"])
    nolima_cursor = 0

    b_spec = [
        ("hotpot_hard",        0.20),
        ("musique_multihop",   0.22),
        ("jaquad_jp",          0.19),
        ("gsm8k_math",         0.10),
        ("decision_scenarios", 0.10),
        ("typed_decisions",    0.07),
        ("intact_hard",        0.12),
    ]
    b_names = [b for b, _ in b_spec if len(buckets[b]) > 0]
    b_weights = np.array([w for b, w in b_spec if len(buckets[b]) > 0], dtype=np.float64)
    b_weights /= b_weights.sum()
    cont_buckets = [b for b in ("musique_multihop", "intact_hard", "decision_scenarios", "jaquad_jp") if len(buckets[b]) > 0]
    print(f"[PREBAKE-V2] Buckets ready: " + ", ".join(f"{b}={len(buckets[b])}" for b in b_names), flush=True)

    n_shards = (args.num_seqs + args.shard_size - 1) // args.shard_size
    baked_total = 0
    for shard_id in range(n_shards):
        shard_path = os.path.join(args.out_dir, f"shard_{shard_id:04d}.pt")
        target_n = min(args.shard_size, args.num_seqs - shard_id * args.shard_size)
        if os.path.exists(shard_path):
            baked_total += target_n
            print(f"[PREBAKE-V2] Skipping existing {os.path.basename(shard_path)} ({baked_total}/{args.num_seqs})", flush=True)
            continue

        t_sh = time.time()
        # 1) Pre-sample & tokenize the whole shard on CPU, then LENGTH-SORT for 100% pack fill!
        candidates = []
        tries = 0
        while len(candidates) < target_n and tries < target_n * 5:
            tries += 1
            u_len = random.random()
            max_ctx = 768 if u_len < 0.50 else (1536 if u_len < 0.80 else 2048)
            is_cont = (random.random() < 0.22) and len(cont_buckets) > 0
            if is_cont:
                b = random.choice(cont_buckets)
                it = buckets[b][random.randrange(len(buckets[b]))]
                enc = encode_cont_item(tk, it, max_total=min(max_ctx, 1536), n_cont=96)
                if enc is None:
                    continue
                prefix_ids, ctx_ids, suffix_ids = enc
                q_only_ids = None
                n_tgt = len(suffix_ids)
                y_tgt = suffix_ids
            else:
                b = str(np.random.choice(b_names, p=b_weights))
                if b == "nolima":
                    it = buckets["nolima"][nolima_cursor % len(buckets["nolima"])]
                    nolima_cursor += 1
                else:
                    it = buckets[b][random.randrange(len(buckets[b]))]
                prefix_ids, ctx_ids, q_only_ids, q_ids, ans_ids = encode_qa_item(tk, it, max_ctx=max_ctx, max_ans=48)
                if len(ctx_ids) < 20 or len(ans_ids) < 1:
                    continue
                suffix_ids = np.concatenate([q_ids, ans_ids])
                n_tgt = len(ans_ids)
                y_tgt = ans_ids

            full_ids = np.concatenate([prefix_ids, ctx_ids, suffix_ids])
            candidates.append({
                "is_cont": is_cont,
                "task": b,
                "prefix_ids": prefix_ids,
                "ctx_ids": ctx_ids,
                "q_only_ids": q_only_ids,
                "suffix_ids": suffix_ids,
                "n_tgt": n_tgt,
                "full_ids": full_ids,
                "y_tgt": y_tgt,
            })

        # Length-sort ascending for near-100% pack efficiency
        candidates.sort(key=lambda x: len(x["full_ids"]))

        # 2) Run Teacher in large packed chunks (32 candidates -> auto-packed to max_pack_toks=4096)
        records = []
        dropped_nl = 0
        for start in range(0, len(candidates), 32):
            sub = candidates[start:start + 32]
            baked = teacher_bake_batch(
                model,
                [c["full_ids"] for c in sub],
                [c["n_tgt"] for c in sub],
                [c["y_tgt"] for c in sub],
                top_k=args.top_k,
                T_kd=args.T_kd,
                max_pack_toks=args.max_pack_toks,
            )
            for c, bk in zip(sub, baked):
                pass
                rec = {
                    "is_cont":    c["is_cont"],
                    "task":       c["task"],
                    "prefix_ids": c["prefix_ids"],
                    "ctx_ids":    c["ctx_ids"],
                    "q_only_ids": c["q_only_ids"],
                    "suffix_ids": c["suffix_ids"],
                    "n_tgt":      c["n_tgt"],
                }
                rec.update(bk)
                records.append(rec)

        random.shuffle(records)
        tmp_path = shard_path + ".tmp"
        torch.save({"T_kd": args.T_kd, "top_k": args.top_k, "has_hid": True, "records": records}, tmp_path)
        os.replace(tmp_path, shard_path)
        baked_total += len(records)
        mb = os.path.getsize(shard_path) / (1024 * 1024)
        print(
            f"[PREBAKE-V2] Saved {os.path.basename(shard_path)} ({len(records)} seqs, drop_nl={dropped_nl}, {mb:.1f} MiB) "
            f"in {time.time()-t_sh:.1f}s | total={baked_total}/{args.num_seqs}",
            flush=True
        )


if __name__ == "__main__":
    main()

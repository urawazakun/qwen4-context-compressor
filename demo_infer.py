"""Minimal standalone inference demo: Bank-Separated Query-Aware Context Compression on frozen Qwen4-35B-A3B."""
import argparse
import os
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "runtime"))
from q4gguf import GGUFModel
from q4model import Q4Config, Q4Model, ple_rows as _ple_rows
from compressor_v83 import Full2048CompressorV83


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-gguf", required=True, help="Path to Qwen4-35B-A3B trunk40 GGUF (IQ2_XXS / IQ3_XXS)")
    ap.add_argument("--ple-gguf", required=True, help="Path to Qwen4-35B-A3B PLE GGUF shard")
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer dir or repo id")
    ap.add_argument("--ckpt", required=True, help="Path to compressor checkpoint (.pt)")
    ap.add_argument("--context-file", required=True, help="Text file containing long context")
    ap.add_argument("--question", required=True, help="Question to ask about the context")
    ap.add_argument("--keep-ratio", type=float, default=0.25, help="Fraction of context tokens to keep (e.g. 0.25 = -75%)")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--split-at", type=int, default=18, help="Layer split index across cuda:0 and cuda:1")
    args = ap.parse_args()

    t0 = time.time()
    g = GGUFModel(args.model_gguf, [args.ple_gguf])
    cfg = Q4Config.from_gguf(g, loop_passes=1)
    ple_embd_tok = int(g.hp("ple.image_token_id", cfg.ple_eos) or cfg.ple_eos)
    devices = ["cuda:0", "cuda:1"] if torch.cuda.device_count() >= 2 else ["cuda:0"]
    model = Q4Model(g, cfg, devices, split_at=args.split_at if len(devices) > 1 else 0)
    if cfg.ple_layers:
        _warm = np.full(8, ple_embd_tok, dtype=np.int64)
        _ = model.ple_embed(_warm, "cuda:0")
        model._ple_cache_pinned.update(int(r) for r in np.unique(_ple_rows(_warm, cfg)))
    model.eval()

    comp = Full2048CompressorV83(d=2048, n_heads=16, d_ff=2048, chunk_size=320, halo=64, train_noise_std=0.0).to("cuda:0")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    comp.load_state_dict(ck.get("comp", ck))
    comp.eval()

    tk = AutoTokenizer.from_pretrained(args.tokenizer)
    ctx_text = open(args.context_file, encoding="utf-8").read()
    prefix_ids = np.array(tk.encode("<|im_start|>user\n ", add_special_tokens=False), dtype=np.int64)
    ctx_ids = np.array(tk.encode(ctx_text, add_special_tokens=False), dtype=np.int64)
    q_only_ids = np.array(tk.encode(args.question, add_special_tokens=False)[:128], dtype=np.int64)
    tail_str = f"\n\nQuestion: {args.question}\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    q_ids = np.array(tk.encode(tail_str, add_special_tokens=False), dtype=np.int64)

    d0, dl = model.devices[0], model.devices[-1]
    e_pre = model.embed(torch.tensor(prefix_ids, dtype=torch.long, device=d0)).float()
    e_ctx = model.embed(torch.tensor(ctx_ids, dtype=torch.long, device=d0)).float()
    e_q = model.embed(torch.tensor(q_only_ids, dtype=torch.long, device=d0)).float()
    e_suf = model.embed(torch.tensor(q_ids, dtype=torch.long, device=d0)).float()

    t_s1 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        H_ctx, x_norm, token_rms = comp.encode_bank(e_ctx, use_ckpt=False)
        t_s2 = time.perf_counter()
        comp_emb = comp.select_and_refine(H_ctx, x_norm, token_rms, e_q, keep_ratio=args.keep_ratio, use_ckpt=False)
    torch.cuda.synchronize(0)
    t_end = time.perf_counter()

    K = comp_emb.shape[0]
    print(f"[DEMO] Loaded in {time.time()-t0:.1f}s | ctx={len(ctx_ids)} -> {K} toks ({100*(1-K/len(ctx_ids)):.1f}% drop) | Stage1={(t_s2-t_s1)*1000:.1f}ms Stage2={(t_end-t_s2)*1000:.1f}ms")

    seq_emb = torch.cat([e_pre, comp_emb.float(), e_suf], dim=0)
    ple_toks = np.concatenate([prefix_ids, np.full(K, ple_embd_tok, dtype=np.int64), q_ids])
    gen_ids = []
    for _ in range(args.max_new_tokens):
        res_all = model.hidden_packed_embeds([seq_emb], [ple_toks], use_ckpt=False)
        mixed, _ = model.head_mix(res_all[-1:].to(dl))
        nxt = int(model.output(mixed).float().argmax(dim=-1).item())
        if nxt == tk.eos_token_id:
            break
        gen_ids.append(nxt)
        nxt_e = model.embed(torch.tensor([nxt], dtype=torch.long, device=d0)).float()
        seq_emb = torch.cat([seq_emb, nxt_e], dim=0)
        ple_toks = np.append(ple_toks, nxt)
    print("\n--- Answer ---")
    print(tk.decode(gen_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()

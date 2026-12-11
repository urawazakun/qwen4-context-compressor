# Qwen4 Continuous Context Compressor (`v8.3` / `v8.4 Turbo Pack`)

> **Research Snapshot (Work-in-Progress / Baton Pass)**
> Bank-Separated, Query-Aware Continuous-Vector Context Compressor (`97.56M` params) feeding Layer-0 of a **completely frozen `Qwen4-35B-A3B`** (via its multimodal `ple.image_token_id` lane), trained end-to-end on **2× Tesla V100-SXM2-16GB (SM70)** using custom bit-exact CuPy GGUF dequantization kernels.

---

## Why This Repo Exists

Most context-compression papers either compress uniformly without seeing the query (hitting a ~4× ceiling) or require LoRA fine-tuning of the base LLM. Meanwhile, training a 35B MoE in the loop is normally assumed to require H100/A100 clusters.

This project explores two ideas together:
1. **Continuous Context Compression on a Frozen Multimodal 35B**: `Qwen4-35B-A3B` natively ingests continuous vision/audio embeddings at Layer-0 (2048-dim). By feeding compressed text embeddings through that same `ple.image_token_id` lane, we keep all 35B weights **100% frozen** (zero forgetting, plug-and-play frontend) while dynamically allocating 1:1 slots to high-salience tokens and 5–20× compression to redundant context.
2. **V100×2 End-to-End GGUF Training (`4.7–8.7s/step`)**: Custom SM70 CuPy fused dequant kernels for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ3_XXS` (`0.13ms` / 32 experts, `0 MB` intermediate VRAM, bit-exact `max_abs = 0.000000` vs FP32), paired with zero-sync MoE autograd, FP16 Tensor Core GDN, and Packed Varlen `cu_seqlens` (`B=4`).

We are releasing this **intermediate research snapshot (`step=370` benchmark / `step=590` weights)** openly so researchers and engineers with stronger hardware can push it further!

---

## Architecture (`compressor_v83.py` — `Full2048CompressorV83`, 97.56M params)

- **Stage 1 (`encode_bank` — Cacheable per chunk)**
  - RMS-normalizes frozen 35B `embed` vectors (`[L, 2048]`) while saving per-token `token_rms`.
  - Encodes context in **320-token chunks with ±64-token Halo overlap** using chunk-local RoPE (`0 .. win_len-1`), guaranteeing position-invariant caching that scales cleanly to 10k–100k+ tokens.
- **Stage 2 (`select_and_refine` — Runs per query in milliseconds)**
  - Computes L2-normalized cosine query match (`65%`) + base salience (`35%`), solves exact budget allocation via 16-step bisection (`sum(alloc) == K`, 4-token aligned for QSA `kpool=4`), and constructs a continuous CDF.
  - Samples `K` continuous slots via a learnable Gaussian window (`sigma_cdf`, init `0.55`) over overlapping real-valued coordinates, refines via `QueryAwareSlotBlock` (Context Cross-Attn → Query Cross-Attn → Slot-Normalized RoPE Self-Attn → SwiGLU), and restores local RMS scale via a soft residual gate (`out_gate`, init `0.05`).

---

## V100 (SM70) × 2 Runtime (`runtime/` — `v8.4 Turbo Pack`)

| Optimization | File | Measured Impact (2× V100-SXM2-16GB) |
| :--- | :--- | :--- |
| Fused SM70 CuPy kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`) | `runtime/q4gguf.py` | **17×–40×** faster (`0.130–0.135ms` / 32 experts), **`0 MB`** temp VRAM, `max_abs = 0.000000` |
| Hoisted FP16 TC GDN (FP32 state/TRSM) | `runtime/gdn.py` | `fwd_err = 3.1e-5`, `bwd_err = 3.7e-4` |
| Pre-fused `raw_gu` + Zero-sync `_IQ2ExpertsFn` (64-row Sentinel Sink) | `runtime/q4model.py` | Eliminates ~1,920 `aten::nonzero` syncs/sample |
| SM70 HMMA 8-aligned `FusedFrozenLinear` + Packed Varlen `cu_seqlens` (`B=4`) | `runtime/q4model.py` | End-to-end step time: `470s (v8.2) → 35s (v8.3) →` **`4.7–8.7s/step (v8.4)`** |
| Stage-1 Bank Caching + Packed `B=8` validation | `train_v84_bp.py` | 50-pass eval in **`12.5s`** |

---

## Honest Intermediate Benchmark (`step=370`, 25 items × 9 ratios = 225 passes)

Evaluated against the **true uncompressed `Qwen4-35B-A3B` (`UD-IQ2_XXS`) baseline (`keep=1.00`)** across 4 domains (`nolima`, `lme_hard`, `ruler_jp`, `scen_val`), trained only up to `step=370` (`max_ctx=768`):

| Keep Ratio | Actual Drop | Exact Match (vs Uncomp.) | Token Acc (vs Uncomp.) | Mean CE | `nolima` | `lme_hard` | `scen_val` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.00` | `0.0%` | `6/25` (`100%`) | `47.2%` (`100%`) | `2.391` | `88%` | `25%` | `61%` |
| `0.70` | **`-30.3%`** | `5/25` (`83.3%`) | `42.7%` (`90.4%`) | `2.440` | `69%` | `24%` | **`65%`** |
| `0.50` | **`-50.3%`** | `3/25` (`50.0%`) | `33.2%` (`70.4%`) | `2.800` | `44%` | `22%` | **`65%`** |
| `0.40` | **`-59.7%`** | `3/25` (`50.0%`) | `30.7%` (`65.0%`) | `3.031` | `31%` | `25%` | **`68%`** |
| `0.30` | **`-70.3%`** | `3/25` (`50.0%`) | `24.1%` (`51.1%`) | `3.202` | `19%` | `19%` | **`68%`** |
| `0.25` | **`-75.2%`** | `1/25` (`16.7%`) | `23.6%` (`49.9%`) | `3.127` | `12%` | **`28%`** | **`64%`** |
| `0.20` | **`-79.9%`** | `0/25` (`0.0%`) | `16.9%` (`35.7%`) | `3.219` | `0%` | `15%` | **`61%`** |
| `0.15` | **`-84.9%`** | `0/25` (`0.0%`) | `19.9%` (`42.1%`) | `3.221` | `12%` | `15%` | **`61%`** |

### Key Takeaways
- **80%-of-uncompressed retention (`step=370`)**: Uniform **`-40.7%`** (tok_acc) / **`-32.3%`** (exact); per-item adaptive mean **`-52.4%`** (median **`-55.1%`**).
- **Structured / Redundant Context (`scen_val`)**: Already matches uncompressed (`61%`) at **`-84.9%` (~1/7 compression)** and **beats uncompressed (`65–68%`, CE `1.42 → 1.00`)** at `-30%..-70%`. Very promising as an LLM-orchestrated **1/7 memory coprocessor**!
- **Current Bottleneck (`nolima` — Zero-Shot Non-Literal Needle)**: Only 41/75,582 training samples (`0.05%`) were `nolima`, and non-literal associative hops (zero lexical overlap between query and needle) are still under-trained at `step=370`.

---

## Quickstart

```bash
pip install -r requirements.txt
# Also install cupy-cuda11x (V100/CUDA 11.8) or cupy-cuda12x for fused IQ2/IQ3 kernels
```

### Minimal Inference Demo
Download the `step=590` weights-only checkpoint from [Releases](../../releases) and run:
```bash
python demo_infer.py \
  --model-gguf /path/to/qwen4-35b-a3b-iq2xxs-trunk40.gguf \
  --ple-gguf   /path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  --tokenizer  /path/to/Qwen4-35B-A3B-tokenizer \
  --ckpt       qwen4_compressor_v83_step590.pt \
  --context-file sample_context.txt \
  --question   "What is the recommended action?" \
  --keep-ratio 0.25
```

### Training (`train_v84_bp.py`)
```bash
python train_v84_bp.py \
  --model-gguf /path/to/qwen4-35b-a3b-iq2xxs-trunk40.gguf \
  --ple-gguf   /path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  --tokenizer  /path/to/Qwen4-35B-A3B-tokenizer \
  --train-jsonl /path/to/train.jsonl \
  --out-dir    ./checkpoints
```

---

## Next Frontiers (Ideas for H100 / Community Contributors)

1. **Longer Training + Non-Literal Hop Data**: Scale from `step=590` to `5,000+` steps and mix in more implicit/metaphorical/multi-hop needle data to close the `nolima` gap.
2. **Long-Context Stage (`max_ctx=2048–8192`)**: Current training runs at `max_ctx=768` for V100 memory/speed; fine-tuning on 2k–8k contexts will sharpen long-range salience allocation.
3. **Deeper Stage-2 Refiner**: Stack 2–3 `QueryAwareSlotBlock` layers while keeping Stage-1 Bank caching untouched.
4. **Sparse Top-128 Teacher Pre-Baking**: Pre-compute target-only Teacher logits (only ~400–560 MB for 10k samples) to remove Teacher forward passes and roughly double training throughput.
5. **Production `IQ3_XXS` Transfer Gate**: Verify `NLL(IQ3) <= NLL(IQ2) + 0.05` using the included fused `IQ3_XXS` CuPy kernel.

## License
MIT

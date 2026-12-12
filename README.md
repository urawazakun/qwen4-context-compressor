# Qwen4-35B-A3B Frozen Backprop Engine & Continuous Context Compressor (`v0.10.0-stage1` WIP)

**Tesla V100-16GB × 2 枚（SM70）** で凍結 **`Qwen4-35B-A3B (UD-IQ2_XXS)`** 越しに入力埋め込みまで逆伝播できる学習エンジン（`engine/` + Sparse Top-128 プリベイク）と、その上で検証中の連続コンテキスト圧縮器（**V9: 162.4M** / **V10: 165.3M**）のコード・チェックポイント一式です。

> **現在の到達点 (`v0.10.0-stage1`, WIP)**: V10（Custom Continuous PLE + 2段階層型 Dual-Bank）の Stage 1（600 steps, Pure Teacher-KL）を完走。現在、8ドメイン・78問の完全ブラインドセット上で **無圧縮 / 文脈なし / 切り捨て / 平均プーリング / 同トークン数 RAG / V9 / V10** の問題解決率ベースライン比較を実施中（圧縮器としての実用上の優位性は検証中）。

## 0. 現在のステータスと正直な位置づけ（`v0.10.0-stage1` WIP）

本リポジトリは大きく **2つの成果物** で構成されています。

1. **【実証済み・汎用】2× V100-16GB で凍結 `Qwen4-35B-A3B (IQ2_XXS)` 越しに逆伝播できる学習エンジン (`engine/` + `training/prebake_teacher_top128.py`)**
   - CuPy Fused `IQ2_XXS` デクオンタイザ＋2-GPU パイプライン＋Sparse Top-128 Teacher 事前計算により、コンシューマ／旧世代 GPU（V100 16GB×2）で 35B MoE の入力埋め込みまで勾配を通して `~8〜11秒/step` で学習できます。
   - コンテキスト圧縮に限らず、**ソフトプロンプト・アダプタ・外部メモリモジュール等の研究基盤**としてそのまま転用可能です。
2. **【研究・検証中 (WIP)】連続コンテキスト圧縮器 (`V9: 162.4M` / `V10: 165.3M`)**
   - 現在は **ベースライン比較（無圧縮 / 文脈なし / 単純切り捨て / 平均プーリング / 同トークン数 RAG / V9 / V10）** を 8ドメイン・78問の完全ブラインド評価セット上で **問題解決率（Problem Solved Rate）** により検証している段階であり、**圧縮器としての実用上の優位性はまだ立証されていません**。

### V9 と V10 の互換性の違い
- **`Full2048CompressorV9` (`162.40M`)**: 入力埋め込みのみを差し替えるため、**無改造 GGUF（`llama_batch.embd` 等）と構造上互換**です。
- **`Full2048CompressorV10` (`165.32M`)**: 圧縮スロットごとに 2048 次元の連続 PLE デルタを凍結 35B の Layer 1 (`ple_apply`) へ注入する実験アーキテクチャであり、**`engine/q4model.py` 側の PLE デルタ注入対応が必要（無改造 GGUF 互換は V9 まで）**です。

### `v10_s1b`（Stage 1, 600 steps, Pure Teacher-KL）学習ログ記録と注意点
- 開発用 25問 val での Teacher-KL 推移（参考値・情報保持量の直接証明ではありません）：
  - `@-80%` (5.0×): Step 0 `KL=1.756` → `1.342` (`v10_s1b_best_kl80.pt`)
  - `@-85%` (6.7×): Step 0 `KL=1.626` → `1.056` (`v10_s1b_best_kl85.pt`)
  - `@-90%` (10.0×): Step 0 `KL=1.634` → `1.101` (`v10_s1b_best_kl90.pt`)

### 既知の課題・未検証事項（重要）
- **KL だけでは情報保持を証明できない**: Step 0（未学習・ループゲート `0.0`）の時点で `-90%` (`KL=1.634`) が `-80%` (`KL=1.756`) より低い KL を示しており、KL 低下は必ずしも原文情報の保持増加を意味しません。現在は自由生成＋インジェクション対策セルフチェックによる **問題解決率 (`training/eval_v10_solve.py`)** へ評価軸を移行しています。
- **V10 のループ機構は Stage 1 ではほぼ未稼働**: `v10_s1b` 完走時点で `s2_loop_gate` は `0.0019` 程度に留まっており、Stage 1 の KL 改善はカスタム PLE ヘッドや既存重みの更新による可能性がありますが、PLE を無効化したアブレーション比較は未実施です。
- **評価サイズと選定バイアス**: 従来の 25問 val は信頼区間が広く（例：`4/25` の 95%CI は約 6〜35%）、チェックポイント選定と報告に同一セットを使っていました。現在は学習データから完全除外した **8ドメイン 78問ブラインドベンチ (`training/build_blind_diverse_eval.py`)** へ移行中です。
- **長文・実用面の壁**: 学習は最大 2K・評価は最大 1K〜2K であり、数万トークン級での優位性・質問依存圧縮による KV prefix cache 非再利用のトレードオフ・厳密な識別子（`ruler_jp`）復元はまだ未解決です。

### 次のステップ
- 8ドメイン・ブラインド評価セットで **無圧縮 / 文脈なし / 単純切り捨て / 平均プーリング / 同トークン数 RAG / V9 / V10** を同一トークン予算で直接比較し、圧縮器が単純ベースラインや RAG を明確に上回るかを検証します。

## 1. なぜ光学OCR圧縮ではなく、連続ベクトル直接圧縮なのか

テキストを画像化して ViT で圧縮する光学OCR手法（[DeepSeek-OCR](https://arxiv.org/abs/2510.18234), [Glyph](https://arxiv.org/abs/2510.17800)）が注目されていますが、2026年の独立検証（[UCSD COLM 2026](https://arxiv.org/abs/2512.03643), [LensVLM](https://arxiv.org/abs/2605.07019), [VLMs Read Aloud](https://arxiv.org/abs/2611.01517)）では以下の構造的限界が報告されています。

- **5倍（`-80%`）一様圧縮で下流QAが -31〜-41 pts 崩壊**（OCRできても推論で使えない *Read–Use Gap*）
- **日本語を含むCJKや識別子に弱い**（Glyph は中国語 Single-Doc QA で -25.9 pts 低下、RULER は **UUID/ID を除外評価**）
- **エンコーダ自体が重い**（380M〜600M）

本プロジェクトの `Full2048CompressorV9` は **162.4M（Qwen4-35B-A3B の 1トークンあたり活性 3B パラメータの約 1/18）** という軽量サイズで、テキスト埋め込みから **直接連続ベクトル空間へ Query-Aware 圧縮** を行います。推論時は Prefill の先頭で 1 回走るだけで、Decode 側の計算コストは一切増えません。

## 2. アーキテクチャ（学習エンジン & 圧縮器 V9 / V10）

### `compressor/compressor_v9.py` (`Full2048CompressorV9`, 162.40M params)
- **Bank-Separated Query-Aware Compression**: コンテキストをチャンク分割し、質問埋め込みに条件づけて圧縮スロットへ集約。
- **Pre-Blend Z-Score MaxSim + 1-Hop Associative Retrieval** (`maxsim_gate`, `hop1_gate`): ゼロ初期化ゲートにより Step-0 パリティを維持しつつ拡張可能。
- **Per-Slot Adaptive Kernel Width (`sigma_mlp`)**: スロットごとにガウシアンカーネル幅を適応制御し、重要な事実トークンは鋭く、背景文脈は広く集約。
- **ControlNet 方式 `slot_block_2`**: 出力射影をゼロ初期化し `slot2_gate=1.0` で直結することで、表現力を増やしつつ勾配を安定化。
- **無改造 GGUF / `llama.cpp` 互換設計**: 既存の `ple.image_token_id` を使って Layer-0 へ連続ベクトルを流し込むため、将来的に `mmproj` 感覚で無改造の GGUF にそのまま接続可能。

### `engine/` + `training/`（2× Tesla V100-SXM2-16GB での高速学習）
- **Fused CuPy `IQ2_XXS` Dequantizer** (`engine/q4gguf.py`): V100 SM70 上で凍結 35B MoE を省メモリかつ高速に実行。
- **Batched FP16 Tensor Core Gated DeltaNet** (`engine/gdn.py`) + **Batched QSA SDPA** + **対称 QSA チェックポインティング**
- **Offline Sparse Top-128 Teacher Logit + Final Hidden State Pre-bake** (`training/prebake_teacher_top128.py`): 学習中の Teacher フォワードを完全撤廃し、`~9〜11 秒/step`（`Beff=12`, 10 QA + 2 Cont の LPT パッキング）を実現。
- **Per-Sequence Task-Balanced Loss (`1/n_tgt`)**: 長尺 Continuation が QA 勾配を圧殺していた v9.1 のボトルネックを解消（QA 87% / Cont 13% に正常化）。

## 3. 過去の参考ログ（`v9.2` 開発用 25問 val・ベースライン未比較）

評価セット（25問、`nolima` は学習データから完全除外したゼロショット評価）：`nolima` (8問), `lme_hard` (6問), `ruler_jp` (6問), `scen_val` (5問)

### 3-1. マルチ圧縮率スイープ（`@-40%` 〜 `@-85%`）

| Checkpoint | `@-40%` (1.67×) | `@-50%` (2.0×) | `@-70%` (3.3×) | `@-80%` (5.0×) | `@-85%` (6.7×) | 推奨用途 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`v92_best_70.pt`** (`step=2900`, FP16) | **`7/25 (28%)` `ce=2.135`** ⭐ | **`5/25 (20%)` `ce=2.413`** ⭐ | `1/25` `ce=2.622` *(学習時FP32: `4/25` `2.526`)* | `1/25` `ce=3.282` | **`ce=3.293`** (`scen ce=0.73`) | **汎用・標準推奨（`-40%`〜`-70%`）** |
| **`v92_best_80.pt`** (`step=1150`, FP16) | `5/25 (20%)` `ce=2.178` | `2/25 (8%)` `ce=2.767` | `4/25 (16%)` `ce=2.876` | **`ce=2.994`** ⭐ *(学習時: `2.961`)* | `1/25` `ce=3.359` | **高圧縮ゼロショット（`-80%`）** |
| **`v92_final_s3000.pt`** (`step=3000`, FP32評価) | `4/25 (16%)` `ce=2.167` | `5/25 (20%)` `ce=2.444` | **`2/25 (8%)` `ce=2.576`** ⭐ | `0/25` `ce=3.287` | `0/25` `ce=3.297` | WSD 終端（`lme_hard` 安定） |

- **`v92_best_70.pt` の `@-40%` 内訳**: `nolima: 5/8 (ce=1.25, t1=62%, ta=75%)` / `scen_val: 2/5 (ce=0.90, ta=68%)` / `lme_hard: ce=2.83 (ta=32%)` / `ruler_jp: ce=3.66`
- **`v92_best_70.pt` の `@-50%` 内訳**: `nolima: 3/8 (ce=1.87, t1=38%, ta=56%)` / `scen_val: 2/5 (ce=1.13, ta=68%)` / `lme_hard: ce=3.01 (ta=29%)` / `ruler_jp: ce=3.61`
- **`v92_best_70.pt` の `@-85%` 内訳**: 6.7倍圧縮でも `scen_val` は `ce=0.73 (ta=61%)`、`ruler_jp` は `ce=2.98` と 3.0 未満を維持。
- **`v92_best_80.pt` の `@-80%` 内訳**: 5倍圧縮の完全ゼロショット `nolima` が `ce=4.04`（後半チェックポイント比で 1.0 nat 以上良好）。

### 3-2. 学習推移ハイライト（`step=0` 〜 `3000`）

| Step | `@-70%` (3.3×圧縮) | `@-80%` (5.0×圧縮) | 備考 |
| :--- | :--- | :--- | :--- |
| 0 (Warm-start) | `3/25 (12%)` `ce=2.652` | `1/25 (4%)` `ce=3.241` | `v9.0` 引き継ぎ・Step-0 パリティ確認 |
| 900 | `3/25 (12%)` `ce=2.561` | `1/25 (4%)` `ce=3.158` | 序盤の `@-70%` ベスト更新 |
| **1150 (`best_80`)** | `4/25 (16%)` `ce=2.850` | **`ce=2.961` ⭐** | **`@-80%` で CE 3.0 突破**（`nolima ce=3.99`） |
| 1550 | `3/25 (12%)` `ce=2.739` | `2/25 (8%)` `ce=3.225` | `@-80%` で `scen_val 2/5 (ce=0.69, ta=72%)` |
| 1850 | `3/25 (12%)` `ce=2.553` | `1/25 (4%)` `ce=3.320` | Decay 前の `@-70%` ベスト |
| 2400 (Decay中) | `3/25 (12%)` `ce=2.605` | `1/25 (4%)` `ce=3.249` | `@-80%` で `ruler_jp` が初の CE 3.0 割れ (`2.96`) |
| **2900 (`best_70`)** | **`4/25 (16%)` `ce=2.526` ⭐** | `0/25 (0%)` `ce=3.322` | **全体ベスト更新** (`nolima 2/8 ta=44%`, `lme_hard ce=2.38`, `scen_val 2/5 ta=68%`) |
| 3000 (完走) | `1/25 (4%)` `ce=2.586` | `0/25 (0%)` `ce=3.321` | WSD Cosine Decay 完走 (`lme_hard ce=2.38`) |

## 4. ディレクトリ構成

```text
qwen4-context-compressor/
├── engine/
│   ├── q4gguf.py              # GGUF ローダ & CuPy Fused IQ2_XXS デクオンタイザ
│   ├── q4model.py             # 凍結 Qwen4-35B-A3B 2-GPU パイプラインモデル
│   ├── gdn.py                 # FP16 Tensor Core 最適化 Chunked Gated DeltaNet (Apache-2.0)
│   └── tokenizer_compat.py    # Hugging Face AutoTokenizer アダプタ
├── compressor/
│   ├── compressor_v83.py      # V8.3 ベースライン圧縮器
│   ├── compressor_v9.py       # Full2048CompressorV9 (162.40M params)
│   └── compressor_v10.py      # Full2048CompressorV10 (165.32M params, PLE + Dual-Bank)
└── training/
    ├── prebake_teacher_top128.py  # Sparse Top-128 ロジット & 最終隠れ状態プリベイク
    ├── train_35b_v84_bp.py        # 評価ハーネス・データユーティリティ
    ├── train_35b_v9.py            # V9.2 学習スクリプト
    ├── train_v92_kl200.py         # V9.2 Pure Teacher-KL 学習ユーティリティ
    ├── train_v10_chainsaw.py      # V10 Pure-KL + Stage 1/2 (-98%) 学習スクリプト
    ├── eval_v10_solve.py          # 7系統ベースライン比較・問題解決率セルフチェック評価（長文切捨て除外対応）
    └── build_blind_diverse_eval.py # 8ドメイン公開ブラインドベンチ構築スクリプト
```

## 5. 再現・再学習手順（環境変数でパス指定可能）

```bash
python -m pip install -r requirements.txt

# 凍結 Qwen4-35B-A3B (IQ2_XXS) GGUF と学習データセットのパスを指定
export QWEN4_TRUNK_GGUF="/path/to/qwen4-35b-a3b-iq2xxs-trunk40.gguf"
export QWEN4_PLE_GGUF="/path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
export QWEN4_TOKENIZER_DIR="Qwen/Qwen4-35B-A3B"
export QWEN4_TRAIN_JSONL="/path/to/your_clean_train.jsonl"
export QWEN4_PREBAKE_DIR="./work/data/prebake_top128"

# 1. Teacher Sparse Top-128 ロジット & 隠れ状態の事前計算
python training/prebake_teacher_top128.py

# 2. V9.2 学習の実行
python training/train_35b_v9.py --run_name v92 --max_steps 3000
```

## 6. ライセンスと配布重みに関する重要な注意

- **本リポジトリ内のソースコード**: **[Apache License 2.0](LICENSE)** で公開しています（`engine/gdn.py` の帰属表示は [NOTICE](NOTICE) を参照）。
- **GitHub Releases に添付する学習済みチェックポイント（`v92_best_70.pt`, `v92_best_80.pt`, `v92_final_s3000.pt`, FP16 各 ~310 MB）**:
  - これらは **研究・検証用のテストチェックポイント** です。
  - 学習には **公開データセット（CC-BY-SA / ShareAlike や非商用条項を含むコーパスが混在）** と、凍結済み Teacher モデル（Qwen4-35B-A3B）からの蒸留データを使用しているため、配布する重みのまま商用利用したり、ライセンス条件を確認せずに再配布したりすることは推奨しません。
  - **クリーンなライセンスや商用利用可能な重みが必要な場合は、本リポジトリの Apache-2.0 コードを用いてご自身のクリーンなデータセットから再学習してください。**

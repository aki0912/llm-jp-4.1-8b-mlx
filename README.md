# llm-jp-4.1-8b-thinking Mobile Optimization (iPhone 12GB / MLX + Core ML ANE + Rust)

`llm-jp/llm-jp-4.1-8b-thinking`（8.59B Dense / `vocab_size=196,608` / OpenAI Harmony形式）を、**iPhone (12GB RAM)** で快適にローカル実行するためのハイブリッド魔改造プロジェクトです。

## アーキテクチャ

| レイヤー | 技術 | 役割 |
|---|---|---|
| **共通トークナイザー & Harmony パーサー** | **Rust** (`rust/llmjp-tokenizer` → `LlmjpTokenizerFFI.xcframework`) | `tokenizers` (`fancy-regex`, Pure Rust) による高速トークナイズ、Python公式 `Llmjp4Tokenizer` との 100% 一致、リアルタイム Harmony ストリーム分離（`analysis` / `final` / `commentary`） |
| **iOS 推論エンジン** | **Swift** (`ios/LLMJpMobileKit`) | `LLMBackend` で抽象化された **MLX (Metal GPU)** と **Core ML (ANE / iOS 18+ `MLState` / 4-bit LUT)** のデュアルバックエンド |
| **モデル魔改造・量子化・変換** | **Python (`uv`)** (`scripts/`) | 語彙プルーニング（196K→64K/48K）、MLX 混合ビット量子化（`mixed_3_6` 等）、簡潔Thinking LoRA、Core ML ANE エクスポート |

## 語彙プルーニング実測結果（Dry-Run）

`llm-jp-4.1-8b-thinking` は `tie_word_embeddings=false` のため、`embed_tokens` + `lm_head` だけで **1.611B（全体の約19%）** を占めます。ID `0..607`（特殊トークン・Harmonyトークン・256バイトフォールバック）を固定保持しつつ、不要言語トークンを削って **65,536 (64K)** に圧縮した実測結果：

- **パラメータ削減**: `1.611B → 0.537B`（**-1.074B 削減**、毎トークンの `lm_head` 計算量 **1/3**）
- **トークン数増加率**: 日本語STEM **+0.0%** / コード **+4.8%** / 日本語一般 **+9.8%** / 全体平均 **+5.8%**（`roundtrip_ok=True`）

## クイックスタート

### 1. テスト実行（Python ↔ Rust ↔ Swift 完全一致検証）
```bash
# Rust ユニット & Python ゴールデンベクタ一致テスト
cargo test --manifest-path rust/llmjp-tokenizer/Cargo.toml

# iOS / macOS 向け XCFramework 再ビルド
bash rust/build_xcframework.sh

# SwiftPM パッケージテスト（Swift → Rust XCFramework → Harmony ストリーム）
swift test --package-path ios/LLMJpMobileKit
```

### 2. 魔改造モデル生成（64K 語彙プルーニング + MLX `mixed_3_6` 約3.4GB）
```bash
# フルパイプライン（BF16 取得 → 64K 語彙削減 → MLX mixed_3_6 変換）
.venv/bin/python scripts/run_mobile_pipeline.py --target-vocab 65536 --mlx-recipe mixed_3_6
```

### 3. 簡潔Thinking LoRA（任意・体感速度 3〜5倍化）
```bash
# シードデータ作成
.venv/bin/python scripts/04_train_concise_lora.py --prepare-seed

# M3 Pro (36GB) 上で mlx-lm QLoRA 学習
.venv/bin/python scripts/04_train_concise_lora.py \
  --model artifacts/llm-jp-4.1-8b-thinking-v64k-mlx-mixed_3_6 \
  --iters 200
```

### 4. Core ML (ANE / `MLState` / 4-bit LUT) 変換
```bash
# Core ML 依存（torch + coremltools）を追加
uv sync --python 3.12 --extra coreml

# 64K 語彙削減済みモデルを ANE 最適化パッケージ群へ変換
.venv/bin/python scripts/05_convert_coreml.py \
  --model-dir models/llm-jp-4.1-8b-thinking-v64k \
  --out-dir artifacts/llm-jp-4.1-8b-thinking-v64k-coreml-ane \
  --max-seq-len 2048 \
  --num-chunks 4 \
  --lm-splits 4 \
  --nbits 4 \
  --lm-nbits 6
```

### 5. Xcode で自作 iOS アプリをビルドして iPhone Duo (12GB) で動かす
1. Xcode で新規 iOS App プロジェクトを作成し、`ios/App/LLMJpMobileApp.swift`・`ios/App/Info.plist`・`ios/App/LLMJpMobile.entitlements`（`com.apple.developer.kernel.increased-memory-limit` 有効化済み）を組み込みます。
2. ローカルパッケージとして `ios/LLMJpMobileKit` を追加します（MLX バックエンドを有効にする場合は `https://github.com/ml-explore/mlx-swift-lm` も追加、または `USE_MLX_SWIFT=1` で解決）。
3. iPhone 実機へインストール後、「ファイル」アプリ（または Finder ファイル共有）経由で生成済みモデルフォルダ（MLX または Core ML）を転送し、アプリ右上のフォルダアイコンから読み込んでチャット＆ベンチマークを開始できます。

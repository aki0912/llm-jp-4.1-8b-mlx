# llm-jp-4.1-8b-thinking Mobile Optimization (iPhone 12GB / macOS / MLX + Core ML ANE + Rust)

`llm-jp/llm-jp-4.1-8b-thinking`（8.59B Dense / `vocab_size=196,608` / OpenAI Harmony形式）を、**iPhone (12GB RAM) と macOS** で快適にローカル実行するためのオープンソースライブラリ＆モデル最適化パイプラインです（Apache License 2.0）。

## アーキテクチャ

| レイヤー | 技術 | 役割 |
|---|---|---|
| **共通トークナイザー & Harmony パーサー** | **Rust** (`rust/llmjp-tokenizer` → `LlmjpTokenizerFFI.xcframework`) | `tokenizers` (`fancy-regex`, Pure Rust) による高速トークナイズ、Python公式 `Llmjp4Tokenizer` との 100% 一致、リアルタイム Harmony ストリーム分離（`analysis` / `final` / `commentary`） |
| **iOS / macOS 共用 Swift ライブラリ** | **SwiftPM** (`ios/LLMJpMobileKit` / `LLMJpCore`) | `LLMJpClient` の `AsyncThrowingStream` API、**MLX (Metal GPU)** と **Core ML (ANE / iOS 18+ `MLState` / 4-bit)** のデュアルバックエンド |
| **モデル魔改造・量子化・変換** | **Python (`uv`)** (`scripts/`) | 語彙プルーニング（196K→64K/48K）、MLX 混合ビット量子化（`mixed_3_6` 等）、簡潔Thinking LoRA、Core ML ANE エクスポート |

## 実測結果（64K 語彙プルーニング + MLX `mixed_3_6`）

`llm-jp-4.1-8b-thinking` は `tie_word_embeddings=false` のため、`embed_tokens` + `lm_head` だけで **1.611B（全体の約19%）** を占めます。ID `0..607`（特殊トークン・Harmonyトークン・256バイトフォールバック）を固定保持したまま **65,536 (64K)** に圧縮し、`mixed_3_6`（実効 4.009 bpw）へ量子化した実測値：

- **パラメータ削減**: `1.611B → 0.537B`（**-1.074B 削減** / 毎トークン `lm_head` 計算量 **1/3**）
- **モデルサイズ**: **3.51 GB**（無改造 Q4_K_M 約 5.4 GB / MLX 4bit 約 4.8 GB から大幅ダイエット）
- **M3 Pro 実測**: ロード **0.37〜0.43 秒** / TTFT **394〜492 ms** / Decode **31.5〜34.5 tok/s** / Peak RAM **4.09 GB**

## Swift ライブラリとしての使い方（iOS / macOS 共通）

Xcode / SwiftPM で `ios/LLMJpMobileKit` の `LLMJpCore` を追加するだけで組み込めます：

```swift
import LLMJpCore

let client = LLMJpClient(backend: .mlx) // または .coreML
try await client.load(modelDirectory: modelURL)

for try await chunk in client.stream(prompt: "日本の四季を3行で教えて", reasoning: .low) {
    switch chunk {
    case .thinking(let t): print("[思考] \(t)", terminator: "")
    case .answer(let a):   print(a, terminator: "")
    case .toolCall(let c): print("[Tool] \(c)", terminator: "")
    case .completed(let m): print("\n(\(m.decodeTokensPerSecond) tok/s)")
    }
}
```

## ビルド・変換手順

### 1. Rust トークナイザー XCFramework & テスト
```bash
cargo test --manifest-path rust/llmjp-tokenizer/Cargo.toml
bash rust/build_xcframework.sh
swift test --package-path ios/LLMJpMobileKit
```

### 2. 魔改造モデル生成（64K 語彙プルーニング + MLX `mixed_3_6` 約 3.51 GB）
```bash
.venv/bin/python scripts/run_mobile_pipeline.py --target-vocab 65536 --mlx-recipe mixed_3_6
.venv/bin/python scripts/06_benchmark_mlx.py --model artifacts/llm-jp-4.1-8b-thinking-v64k-mlx-mixed_3_6
```

### 3. Core ML (ANE / `MLState` / int4 ブロック量子化) 変換
```bash
uv sync --python 3.12 --extra coreml
.venv/bin/python scripts/05_convert_coreml.py \
  --model-dir models/llm-jp-4.1-8b-thinking-v64k \
  --out-dir artifacts/llm-jp-4.1-8b-thinking-v64k-coreml-ane \
  --max-seq-len 2048 \
  --num-chunks 4 \
  --lm-splits 4 \
  --nbits 4 \
  --lm-nbits 6 \
  --method linear_int4
```

### 4. Xcode で Mac / iPhone Duo (12GB) へビルド＆実機実行
1. `ios/LLMJpMobile.xcodeproj` を Xcode で開きます（`LLMJpMobileKit` と `mlx-swift-lm`、`increased-memory-limit` entitlement が事前設定済み）。
2. Signing Team を設定して **My Mac** または **iPhone Duo (12GB)** へ Run します。
3. iPhone 側では「ファイル」アプリ（または Finder ファイル共有）で生成済みモデルフォルダをアプリ内 Documents へ転送し、右上のフォルダボタンから読み込んでチャット＆ベンチマークを開始できます。

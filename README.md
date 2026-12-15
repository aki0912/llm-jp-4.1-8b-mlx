# llm-jp-4.1-8b-mlx (iPhone 12GB / macOS / MLX + EAGLE-3 + Rust)

`llm-jp/llm-jp-4.1-8b-thinking`（8.59B Dense / `vocab_size=196,608` / OpenAI Harmony 形式）を、**精度劣化ゼロ（12/12 = 100%）のまま iPhone（12GB RAM）と macOS で超高速ローカル実行**するためのオープンソース Swift/Rust ライブラリ＆モデル最適化パイプラインです（Apache License 2.0）。

## ハイライト（最終採用スタック・Mac M3 Pro 実測）

| 指標 | 無削減 196K 4-bit（基準） | **採用版（48K-e3 `4bit-g128` + 8-bit KV + 4-bit EAGLE-3）** |
|---|---:|---:|
| **12タスク自動採点精度** | 12/12 (100.0%) | **12/12 (100.0%)**（精度劣化ゼロ・正常終了率 100%） |
| **モデル総容量** | 4.513 GB | **3.913 GB**（本体 3.656 GB + EAGLE-3 ドラフト 263.2 MB） |
| **Peak RAM** | 5.379 GB | **4.50 GB**（Swift 実測） / **4.69 GB**（Python 実測） |
| **デコード速度（Python MLX・12タスク平均）** | 27.2 tok/s | **85.4 tok/s（3.14×）**（Python コード最大 **115.2 tok/s**） |
| **デコード速度（Swift `LLMJpCore` Release）** | 28.2 tok/s（単体 KV8） | **90.2 tok/s（3.20×）** Greedy / **83.2 tok/s（2.95×）** Stochastic `T=0.6` |
| **1タスク平均応答時間（Wall）** | 3.80 s | **1.57 s（2.42×）** |

全実験（採用・不採用それぞれの精度・BPB・速度・RAM・原因分析）の詳細は [experiments/REPORT.md](experiments/REPORT.md) をご覧ください。

次の [推論効率の改善計画（Exp 6〜11）](experiments/PLAN.md) では、現行の重みを維持しながら、回答の表示開始と完了までの時間を短縮する方法を検証します。

## アーキテクチャ

| レイヤー | 技術 | 役割 |
|---|---|---|
| **共通トークナイザー & Harmony パーサー** | **Rust** (`rust/llmjp-tokenizer` → `LlmjpTokenizerFFI.xcframework`) | `tokenizers` (`fancy-regex`, Pure Rust) による高速トークナイズ、Python 公式 `Llmjp4Tokenizer` と 100% 一致、リアルタイム Harmony ストリーム分離（`analysis` / `final` / `commentary`） |
| **iOS / macOS 共用 Swift ライブラリ** | **SwiftPM** (`ios/LLMJpMobileKit` / `LLMJpCore`) | `LLMJpClient` の `AsyncThrowingStream` API、**MLX Swift (`mlx-swift-lm 3.33.0`) ネイティブ EAGLE-3 投機的デコード + 8-bit KV キャッシュ**、Core ML（ANE）バックエンド |
| **モデル最適化・評価パイプライン** | **Python (`uv`)** (`scripts/`) | 公式 EAGLE-3 `t2d` 誘導 48K 語彙プルーニング（`-1.208B` パラメータ）、4-bit `g128` 量子化、EAGLE-3 ドラフト 4-bit バンドル化、12タスク自動評価スイート |

### 採用した 4 つの最適化
1. **EAGLE-3 `t2d` 誘導 48K 語彙削減（49,152 語）**: `tie_word_embeddings=false` による `embed_tokens` + `lm_head`（1.611B）を、公式 EAGLE-3 の実生成 48,000 語を欠落 0 で包含しつつ **-1.208B パラメータ削減**。
2. **Uniform 4-bit `group_size=128` 量子化（3.656 GB）**: 12/12 精度維持群で最小サイズ・最良 BPB（`0.6036`）・単体最速（`30.2 tok/s`）。
3. **8-bit KV キャッシュ量子化（`group_size=64`）**: 精度劣化ゼロで KV メモリ消費を 50% 削減（`Eagle3Speculative.swift` 内に `-Float.infinity` 因果マスク対応の独自 `eagleAttentionWithCacheUpdate` を実装）。
4. **公式 4-bit EAGLE-3 投機的デコード（`eagle3/`, 263.2 MB, `K=6`, `aux_after=[2, 16, 29]`）**: Greedy / Stochastic（無損失リジェクションサンプリング）両対応で平均 3.9〜5.1 tok/step を一括生成。

## Swift ライブラリとしての使い方（iOS / macOS 共通）

Xcode / SwiftPM で `ios/LLMJpMobileKit` の `LLMJpCore` を追加するだけで組み込めます（モデルフォルダ内に `eagle3/` があれば自動で EAGLE-3 投機的デコードが有効化されます）：

```swift
import LLMJpCore

let client = LLMJpClient(backend: .mlx) // または .coreML
try await client.load(modelDirectory: modelURL)

for try await chunk in client.stream(prompt: "日本の四季を3行で教えて", reasoning: .low) {
    switch chunk {
    case .thinking(let t): print("[思考] \(t)", terminator: "")
    case .answer(let a):   print(a, terminator: "")
    case .toolCall(let c): print("[Tool] \(c)", terminator: "")
    case .completed(let m):
        print("\n(\(String(format: "%.1f", m.decodeTokensPerSecond)) tok/s, \(String(format: "%.2f", m.eagle3TokensPerStep)) tok/step)")
    }
}
```

## ビルド・モデル生成手順

### 1. Rust トークナイザー XCFramework & テスト
```bash
cargo test --manifest-path rust/llmjp-tokenizer/Cargo.toml
bash rust/build_xcframework.sh
```

### 2. 最終採用モデル生成（48K-e3 `4bit-g128` + 4-bit EAGLE-3 バンドル 計 3.91 GB）
```bash
uv sync --python 3.12

# 1) EAGLE-3 t2d 誘導 48K 語彙プルーニング
uv run python scripts/02_prune_vocab.py \
  --src models/llm-jp-4.1-8b-thinking-bf16 \
  --dst models/llm-jp-4.1-8b-thinking-v48k-e3 \
  --target-vocab 49152 \
  --eagle3-t2d models/llm-jp-4.1-8b-thinking-eagle3/model.safetensors

# 2) MLX 4-bit (group_size=128) 量子化
uv run python -m mlx_lm convert \
  --hf-path models/llm-jp-4.1-8b-thinking-v48k-e3 \
  --mlx-path artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128 \
  -q --q-bits 4 --q-group-size 128

# 3) 4-bit EAGLE-3 モバイルバンドルを <model>/eagle3/ に出力
uv run python scripts/export_eagle3_mlx.py \
  --target-mlx artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128 \
  --bits 4 --group-size 64

# 4) 12タスク精度 + 速度ベンチマーク実行
uv run python scripts/eval_eagle3_combined.py \
  --model artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128 \
  --k 6 --kv-bits 8
```

### 3. Xcode で Mac / iPhone へビルド＆実機実行
1. `ios/LLMJpMobile.xcodeproj` を Xcode で開きます（`LLMJpMobileKit` と `mlx-swift-lm 3.33.0`、`increased-memory-limit` entitlement が事前設定済み）。
2. Signing Team を設定して **My Mac** または **iPhone** へ Run します。
3. iPhone 側では「ファイル」アプリ（または `xcrun devicectl device copy to`）で生成済みモデルフォルダ（`eagle3/` ごと）をアプリ内 `Documents/` へ転送すると、自動検出されて **`MLX + EAGLE-3`** で推論できます。

## ライセンス

[Apache License 2.0](LICENSE)

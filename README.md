# llm-jp-4.1-8b-mlx (iPhone 12GB / macOS / MLX + EAGLE-3 + Rust)

`llm-jp/llm-jp-4.1-8b-thinking`（8.59B Dense / `vocab_size=196,608` / OpenAI Harmony 形式）を、**精度劣化ゼロ（12/12 = 100%）のまま iPhone（12GB RAM）と macOS で超高速ローカル実行**するためのオープンソース Swift/Rust ライブラリ＆モデル最適化パイプラインです（Apache License 2.0）。

FT-LLM 2027向けに、ColabでBF16の出力と生成速度を比較する[ノートブック](ft27/speed.ipynb)と、公開課題をHarborで採点する[手順](ft27/README.md)を用意しています。

## ハイライト（最終採用スタック・iPhone Duo & Mac M3 Pro 実測）

### iPhone Duo（12 GB / `iPhone19,4`）実機実測（Swift `LLMJpCore` Release・3.91 GB モデル）

| シナリオ | TTFT | Decode 速度 | 単体比 (26.5 t/s) | Peak RAM（Jetsam 残） | Mac 出力一致 |
|---|---:|---:|---:|---:|---|
| 単体基準（EAGLE-3 なし・KV8） | 187.8 ms | 26.5 tok/s | 1.00× | 4,290 MB（残 1,854 MB） | — |
| **Python コード（Greedy / Stochastic `T=0.6`）** | 104.6 ms | **103.3 tok/s** / **98.4 tok/s** | **3.90× / 3.71×** | 4,437 MB（残 1,707 MB） | ✅ 完全一致 |
| **チャット Turn-1（Pre-warm 済）** | **64.7 ms**（冷起動比 **4.24×**） | **92.1 tok/s** | **3.48×** | 4,409 MB（残 1,735 MB） | ✅ 完全一致 |
| **数学推論（Greedy / Stochastic `T=0.6`）** | **63.8 ms** | **83.1 tok/s** / **74.2 tok/s** | **3.14× / 2.80×** | 4,436 MB（残 1,709 MB） | ✅ 完全一致 |
| **長文 722 tok（Turn-1 → Turn-2 Prefix 再利用）** | 1,346 ms → **125.7 ms（10.7×）** | **58.8 tok/s** / 49.6 tok/s | **2.22×** | 4,491 MB（残 1,654 MB） | ✅ 完全一致 |
| **長文 1,976 tok（Chunked Prefill 512）** | **2,487 ms** | **42.0 tok/s** | **1.58×** | **4,676 MB（残 1,471 MB）** | ✅ 完全一致 |

### Mac M3 Pro（36 GB）実測比較

| 指標 | 無削減 196K 4-bit（基準） | **採用版（48K-e3 `4bit-g128` + 4-bit EAGLE-3 + Exp 6〜16 最適化）** |
|---|---:|---:|
| **12タスク自動採点精度** | 12/12 (100.0%) | **12/12 (100.0%)**（精度劣化ゼロ・正常終了率 100%） |
| **モデル総容量** | 4.513 GB | **3.913 GB**（本体 3.656 GB + EAGLE-3 ドラフト 263.2 MB） |
| **Peak RAM** | 5.379 GB | **4.50 GB**（短〜中プロンプト） / **4.69 GB**（3.4K 入力・Chunked Prefill） |
| **デコード速度（Swift `LLMJpCore` Release）** | 28.2 tok/s（単体 KV8） | **133.4 tok/s**（コード最大 **4.7×**） / **115.6 tok/s**（チャット） / **107.1 tok/s**（数学） / **108.3 tok/s**（Stochastic `T=0.6`） |
| **長文デコード（722 / 1,976 / 3,406 tok）** | 25.8 / 22.3 / — tok/s | **75.3 / 53.9 / 39.2 tok/s**（3.4K で Chunked Prefill により +60.7%・`-121 MB`） |
| **長文複数ターン TTFT（754〜792 tok）** | 2,098〜2,185 ms | **186 ms（11.3〜11.8× 短縮）**（本体＋ドラフト Prefix KV 再利用） |
| **初回 Turn-1 TTFT（Pre-warm 済）** | 267.5 ms | **94.8 ms（2.82× 短縮）** |
| **デコード速度（Python MLX・12タスク平均）** | 27.2 tok/s | **85.4 tok/s（3.14×）**（Python コード最大 **115.2 tok/s**） |

各フェーズの詳細レポート（採用・不採用の精度・BPB・速度・RAM・原因分析）はこちらをご覧ください：
- **Exp 0〜5（語彙削減・量子化・EAGLE-3）**: [experiments/REPORT.md](experiments/REPORT.md)
- **Exp 6〜11（Swift 推論エンジン最適化・計画 [PLAN.md](experiments/PLAN.md) の全 5 項目を採用）**: [experiments/REPORT_EXP6_11.md](experiments/REPORT_EXP6_11.md)
- **Exp 12〜17（重み結合・Hybrid Tree Attention・Pre-warm・Chunked Prefill・Thinking Budget・AWQ 検証＋iPhone Duo 実測）**: [experiments/REPORT_EXP12_17.md](experiments/REPORT_EXP12_17.md)

## 公式ベンチマーク比較（JHumanEval・全 164 問）

`kogi-jwu/jhumaneval`（`swallow-evaluation-instruct` 準拠）での実測結果（[eval_jhumaneval.py](scripts/eval_jhumaneval.py)）：

| モデル / 条件 | Pass@1（全 164 問） | 正常完了タスク内 Pass@1 | 平均 Decode 速度 | Peak RAM | 結果 JSON |
|---|---:|---:|---:|---:|---|
| 公式 `llm-jp-4.1-8b-thinking` (BF16・196K・`high`) | **89.0%**（公式値） | — | — | — | — |
| **採用版 3.91 GB 4-bit (`high`, `T=0.6, top_p=0.9, max=8092`)** | 71.34% (117/164)<sup>*</sup> | **90.00% (117/130)** | 50.2 tok/s | 4.96 GB | [jhumaneval_official_high_results.json](experiments/jhumaneval_official_high_results.json) |
| **採用版 3.91 GB 4-bit (`low`, `T=0.0, max=2048`)** | **75.61% (124/164)** | 77.50% (124/160) | 69.8 tok/s | 4.57 GB | [jhumaneval_results.json](experiments/jhumaneval_results.json) |

<sup>*</sup> `high` 条件での未達 47 件のうち 34 件は `max_tokens=8092` 制限による思考（`analysis`）途中の打ち切りです。回答まで到達した 130 件では **90.00%（SyntaxError 0 件）** と、公式 BF16（89.0%）と同等のコード生成精度を維持しています。

## アーキテクチャ

| レイヤー | 技術 | 役割 |
|---|---|---|
| **共通トークナイザー & Harmony パーサー** | **Rust** (`rust/llmjp-tokenizer` → `LlmjpTokenizerFFI.xcframework`) | `tokenizers` (`fancy-regex`, Pure Rust) による高速トークナイズ、Python 公式 `Llmjp4Tokenizer` と 100% 一致、リアルタイム Harmony ストリーム分離（`analysis` / `final` / `commentary`） |
| **iOS / macOS 共用 Swift ライブラリ** | **SwiftPM** (`ios/LLMJpMobileKit` / `LLMJpCore`) | `LLMJpClient` の `AsyncThrowingStream` API、**MLX Swift (`mlx-swift-lm 3.33.0`) ネイティブ GPU 常駐 EAGLE-3 + Hybrid Tree Attention (`HYB_T8_3211`) + ロード時重み結合 + 適応 KV16/KV8 + Prefix KV 再利用 + Chunked Prefill + Thinking Budget**、Core ML（ANE）バックエンド |
| **モデル最適化・評価パイプライン** | **Python (`uv`)** (`scripts/`) | 公式 EAGLE-3 `t2d` 誘導 48K 語彙プルーニング（`-1.208B` パラメータ）、4-bit `g128` 量子化、EAGLE-3 ドラフト 4-bit バンドル化、12タスク自動評価＆JHumanEval 164問評価 |

### 採用した最適化

#### モデル側（Exp 0〜5）
1. **EAGLE-3 `t2d` 誘導 48K 語彙削減（49,152 語）**: `tie_word_embeddings=false` による `embed_tokens` + `lm_head`（1.611B）を、公式 EAGLE-3 の実生成 48,000 語を欠落 0 で包含しつつ **-1.208B パラメータ削減**。
2. **Uniform 4-bit `group_size=128` 量子化（3.656 GB）**: 12/12 精度維持群で最小サイズ・最良 BPB（`0.6036`）・単体最速（`30.2 tok/s`）。
3. **公式 4-bit EAGLE-3 投機的デコード（`eagle3/`, 263.2 MB, `aux_after=[2, 16, 29]`）**: Greedy / Stochastic（無損失リジェクションサンプリング）両対応で平均 3.9〜5.1 tok/step を一括生成。

#### Swift 推論エンジン側（Exp 6〜16・重み変更なし＆精度劣化ゼロ）
4. **末尾 1 位置のみの `lm_head` 計算（Exp 6）**: Prefill と Draft Sync 時に最終位置のみ `RMSNorm + lm_head` を実行し、2K プロンプトで **-374 MB RAM**・Decode **+27.8%**。
5. **GPU 常駐 EAGLE-3 ドラフトループ（Exp 7）**: `draft_to_target` テーブルを GPU 常駐させ、ドラフト生成〜検証間の CPU-GPU 同期を **7 回 → 1 回/step** に削減。
6. **動的候補数 `ADAPT47`（`K ∈ [4, 7]`, Exp 8）＋ Hybrid Tree Attention (`HYB_T8_3211`, Exp 14)**: `K=8 (M=9)` の Metal タイル崖を回避しつつ、日本語自由文では M=8 ツリー（`1+3+2+1+1`）・コード/数学では線形 `K=7` に自動切替（4 問合計検証ステップ **-7.3%**、iPhone 実機でも両勝ち）。
7. **ロード時 QKV / Gate+Up 量子化重み結合（Exp 12）**: モデルファイル無変更・RAM 増分 0 MB で 32 層×3 = **96 回の Metal matmul ディスパッチ/step を削減**（+1.5〜3.7%）。
8. **適応 KV16 / KV8 自動切替＋iOS Jetsam 防御（Exp 9 / Exp 15）**: `prompt < 2,048 tok` かつメモリ余裕あり時は FP16 Fused Flash Attention（KV16）で高速化し、長文時または iOS `os_proc_available_memory() < 1,200 MB` で自動的に 8-bit KV へフォールバック。
9. **Prefix KV キャッシュ再利用＋起動時 Pre-warm＋512 tok チャンク分割 Prefill（Exp 10 / Exp 15）**: 本体とドラフト両方の KV を厳密同期再利用し、複数ターン TTFT を **11.3〜11.8× 短縮**（iPhone でも **10.7×**）。ロード直後の Pre-warm で初回 Turn-1 TTFT も **4.24× 短縮（iPhone 64.7 ms）**、3.4K 長文の 512 チャンク分割で **-121 MB RAM / Decode +60.7%**。
10. **Thinking Budget（`maxThinkingTokens`, Exp 16）**: `analysis` が指定トークン上限に達した際、KV キャッシュと Harmony パーサーを同期維持したまま `<|channel|>final<|message|>` へ強制遷移可能（オプトイン・デフォルト `nil`）。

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
  --model-dir models/llm-jp-4.1-8b-thinking-bf16 \
  --out-dir models/llm-jp-4.1-8b-thinking-v48k-e3 \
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

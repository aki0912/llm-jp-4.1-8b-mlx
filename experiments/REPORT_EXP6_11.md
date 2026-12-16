# Exp 6〜11 推論効率化・待ち時間短縮 実験レポート

- **実施日時**: 2026-12-16 09:18 〜 09:40 JST
- **対象計画**: [PLAN.md](PLAN.md)
- **検証環境**: Apple M3 Pro (36 GB), Swift Release (`LLMJpMobileKit` / `mlx-swift-lm 3.33.0` / `mlx-swift 0.33.1`), モデル `artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128`（重み変更なし・精度劣化ゼロ）
- **検証テスト**: [EfficiencyBenchmarkTests.swift](../ios/LLMJpMobileKit/Tests/LLMJpCoreTests/EfficiencyBenchmarkTests.swift)

---

## 1. サマリー（全 5 項目すべて採用）

重み（48K-e3 `4bit-g128` + 4-bit EAGLE-3）を一切変えずに Swift 推論エンジンの待ち時間・GPU 同期・KV 管理を最適化した結果、**計画目標の 100〜120 tok/s を突破（コード生成 124.5〜127.2 tok/s、チャット 111.1 tok/s、Stochastic `T=0.6` 104.4 tok/s）**し、複数ターン会話の **2〜3 ターン目 TTFT を 11 倍以上短縮（2.1 秒 → 0.185 秒）**しました。

### Before（`fe13f84`・KV8・固定 K=6）→ After（Exp 6〜10 全統合版）

| シナリオ | 基準 TTFT | 統合版 TTFT | 基準 Wall | 統合版 Wall | 基準 Decode | 統合版 Decode | 基準 RAM | 統合版 RAM | Greedy 出力一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `code_py_bsearch` (132→116) | 459.0 ms | **183.9 ms (2.5×)** | 1,570.5 ms | **1,117.3 ms (-29%)** | 104.5 t/s | **124.5 t/s (+19%)** | 4,489 MB | 4,497 MB | ✅ 完全一致 |
| `short_math_greedy` (108→162/218) | 372.6 ms | **98.0 ms (3.8×)** | 2,187.5 ms | 2,339.6 ms (218 tok) | 89.3 t/s | **97.3 t/s (+9%)** | 4,501 MB | 4,495 MB | ✅ 正解一致 (`3, 4`) |
| `short_math_stoch` (`T=0.6`) | 371.3 ms | **97.2 ms (3.8×)** | — | — | 89.8 t/s | **104.4 t/s (+16%)** | 4,509 MB | 4,726 MB | ✅ 正解一致 (`3, 4`) |
| `short_jp_3lines` (118→59) | 373.3 ms | **184.0 ms (2.0×)** | 1,935.6 ms | **1,565.0 ms (-19%)** | 37.8 t/s | **42.8 t/s (+13%)** | 4,484 MB | 4,496 MB | ✅ 完全一致 |
| `long_722tok` (722→23) | 2,144.9 ms | **1,838.5 ms** | 2,695.6 ms | **2,265.8 ms (-16%)** | 42.0 t/s | **54.2 t/s (+29%)** | 4,662 MB | **4,569 MB (-93 MB)** | ✅ 完全一致 |
| `long_2048tok` (1976→23) | 6,191.4 ms | **5,554 ms** (Cold) / **3,626 ms** (再利用) | 7,224.4 ms | **6,265 ms** (Cold) / **4,244 ms** | 22.3 t/s | **32.5 / 37.4 t/s** | 5,041 MB | **4,667 MB** (KV8) / **4,799 MB** (KV16) | ✅ 完全一致 |
| `chat_turn1` (96→46) | 516.4 ms | **59.2 ms (8.7×)** | 1,075.1 ms | **474.4 ms (2.3×)** | 82.5 t/s | **111.1 t/s (+35%)** | 4,471 MB | 4,720 MB | ✅ 完全一致 |
| `chat_turn2` (128→99) | 368.1 ms | **97.2 ms (3.8×)** | 3,067.1 ms | **2,349.8 ms (-23%)** | 36.7 t/s | **44.0 t/s (+20%)** | 4,441 MB | 4,723 MB | ✅ 完全一致 |
| **長文会話 Turn 2** (754 tok, 713 再利用) | 2,098.4 ms | **185.1 ms (11.34×)** | 2,886.0 ms | **855.6 ms (3.37×)** | 49.7 t/s | **58.3 t/s** | 4,599 MB | **4,567 MB (-32 MB)** | ✅ 完全一致 |
| **長文会話 Turn 3** (792 tok, 754 再利用) | 2,185.2 ms | **185.5 ms (11.78×)** | 3,616.2 ms | **1,573.1 ms (2.30×)** | 38.5 t/s | **39.7 t/s** | 4,598 MB | **4,561 MB (-37 MB)** | ✅ 完全一致 |

---

## 2. 各実験の単独評価と採否

### Exp 6: Prefill & Draft Sync の末尾 1 位置のみ `lm_head` 計算【✅ 採用】
- **変更**: [Eagle3Speculative.swift](../ios/LLMJpMobileKit/Sources/LLMJpCore/Eagle3Speculative.swift) の `forward`, `forwardWithAux`, `draft.step` に `lastOnly: Bool` を追加し、Prefill と Draft Sync 時に末尾 1 位置のみ `RMSNorm + lm_head` を実行（`auxConcat` は全位置維持）。
- **単独効果（KV8・固定 K=6）**:
  - `long_2048tok`: Peak RAM **5,041 → 4,667 MB（-374 MB）**、TTFT **6,191 → 6,044 ms**、Decode **22.3 → 28.5 tok/s（+27.8%）**
  - `long_722tok`: Peak RAM **4,662 → 4,530 MB（-132 MB）**、Wall **2,696 → 2,591 ms**
  - `short_math_greedy`: **89.3 → 93.3 tok/s**、全 Greedy ハッシュ 100% 一致。

### Exp 7: EAGLE-3 候補生成ループの GPU 常駐化【✅ 採用】
- **変更**: `draft_to_target` テーブルを GPU 上に常駐（`VocabTable.gpu`）させ、`k - 1` 回の候補生成〜`verifyArr` 構築〜ターゲット検証まで `eval()` / `.item()` を一切挟まず **1 ステップ 7 回 → 1 回の GPU 同期**へ削減（Greedy・Stochastic 両対応）。
- **単独効果（Exp 6 からの上乗せ、KV8・固定 K=6）**:
  - `short_math_greedy`: 1 ステップ合計 `53.8 → 52.8 ms`、Decode **93.3 → 95.8 tok/s**、Wall **2,097 → 2,053 ms**
  - `chat_turn1`: **96.2 → 99.6 tok/s**、Wall **758 → 740 ms**
  - 全 Greedy ハッシュ 100% 一致。CPU-GPU 投入遅延が大きい iPhone 実機ではさらに効果が期待できる。

### Exp 8: 候補数固定 K=2〜8 vs 動的 K（`ADAPT47`）【✅ 採用】
4 種類の多様なタスク（`jp_3lines`, `math_quad`, `code_bsearch`, 未調整の `unseen_keigo_explain`、計 597 tok、KV16）で全パターンを同一条件測定：

| モード | `jp_3lines` (t/s) | `math_quad` (t/s) | `code_bsearch` (t/s) | `unseen_keigo` (t/s) | 4 問合計 Wall | 実効 t/s | ハッシュ一致 |
|---|---:|---:|---:|---:|---:|---:|---|
| 固定 `K=2` | 47.2 | 69.2 | 72.1 | 51.2 | 11,516 ms | 51.8 | ✅ |
| 固定 `K=3` | 45.7 | 80.2 | 86.1 | 49.6 | 10,985 ms | 54.3 | ✅ |
| 固定 `K=4` | **47.9** | 89.1 | 103.4 | **52.4** | 10,200 ms | 58.5 | ✅ |
| 固定 `K=5` | 40.9 | 99.6 | 112.8 | 49.4 | 10,304 ms | 57.9 | ✅ |
| 固定 `K=6` | 40.3 | 102.4 | 106.0 | 47.2 | 10,532 ms | 56.7 | ✅ |
| 固定 `K=7` (`M=8`) | 40.1 | **107.4** | 125.0 | 46.0 | 10,384 ms | 57.5 | ✅ |
| 固定 `K=8` (`M=9`) | 26.6 ❌ | 80.5 ❌ | 99.2 ❌ | 34.9 ❌ | 13,473 ms ❌ | 44.3 ❌ | ✅ |
| **動的 `ADAPT47` [4, 7]** | 43.9 | 101.0 | **127.2** | 50.5 | **9,970 ms 🏆** | **59.9 🏆** | ✅ |

- **重要発見**: **`K=7`（`M = K+1 = 8`）と `K=8`（`M = 9`）の間に Metal タイル境界の急峻な減速崖（-29%）が存在**。上限を 7・下限を 4 に抑えた `ADAPT47`（直近採択数の EMA と全採択ブーストで 4/5/7 を自動切替）が、全固定 K（2〜8）を総合 Wall 時間で上回ったためデフォルト採用（`adaptiveDraftK = true`）。

### Exp 9: 入力長・メモリに応じた KV16 / KV8 自動切替【✅ 採用】
- **実測比較（Exp 6+7 適用済み）**:
  - `code_py_bsearch`: KV8 `107.5` → KV16 **`112.5 t/s`**（RAM **+3 MB**）
  - `short_math_stoch (T=0.6)`: KV8 `88.3` → KV16 **`102.3 t/s`（+15.9%）**（RAM +44 MB）
  - `long_722tok`: KV8 `46.4` → KV16 **`49.9 t/s`**、TTFT `2,087 → 2,016 ms`（RAM **+30 MB**）
  - `long_2048tok`: KV8 `29.4` → KV16 **`32.5 t/s`**、TTFT `6,046 → 5,554 ms (-492 ms)`（RAM +109 MB）
- **判断**: 8-head GQA モデル（FP16 KV = 128 KB/tok）のため、**`prompt < 2,048 tok` かつ `RAM < 5,400 MB` は KV16（Metal Fused Flash Attention）、それ以上は自動で KV8 へ切替**する `kvBits = nil`（自動モード）をデフォルト採用。明示的に `kvBits = 8` を渡せば常に KV8 を強制可能。

### Exp 10: 複数ターン会話のプレフィックス KV キャッシュ再利用（本体＋ドラフト）【✅ 採用】
- **設計**: `MLXBackend` 内に `PrefixCacheState`（`targetTokenIDs`, `kvBits`, `targetCaches`, `draftCache`）を保持。新プロンプトとの最長共通接頭辞長 `common` を求め、**1 トークン重複トリム（`R = min(common - 1, avail)`）**により追加メモリゼロで本体とドラフトの KV 状態を厳密に同期再利用。
- **効果**:
  - 長文会話（713 → 754 → 792 tok）で **Turn 2 TTFT 2,098 → 185 ms（11.34×）**、**Turn 3 TTFT 2,185 → 186 ms（11.78×）**、出力ハッシュ **T1/T2/T3 全一致**。
  - 単発の別質問でも Harmony システムプロンプト（先頭 80〜81 tok）を自動再利用し、TTFT が **364 → 97 ms（3.75×）** に短縮。
- **エッジケース検証**: 履歴編集、思考量切替（`low → off`）、KV 形式切替（`FP16 → KV8`）、`resetPrefixCache()`（`clearChat()` 連動）、キャンセル・エラー時自動破棄のすべてで正常動作を確認。

---

## 3. ビルド・検証状況（Exp 11）

- `EfficiencyBenchmarkTests`（`runEfficiencyBenchmarkSuite` + `exp8DraftKSweep` + `exp10PrefixCacheTests`）: **ALL PASSED**
- `LLMJpMobile` iOS Release arm64 ビルド: **BUILD SUCCEEDED**

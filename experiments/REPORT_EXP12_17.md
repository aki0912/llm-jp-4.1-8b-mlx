# Exp 12〜17 追加最適化（MacBook M3 Pro 実測）実験レポート

- **実施日時**: 2026-12-16 16:33 〜 17:26 JST
- **検証環境**: Apple M3 Pro (36 GB), Swift Release (`LLMJpMobileKit` / `mlx-swift-lm 3.33.0` / `mlx-swift 0.33.1`), Python `mlx-lm==0.32.2`, モデル `artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128`
- **検証テスト**: [EfficiencyBenchmarkTests.swift](../ios/LLMJpMobileKit/Tests/LLMJpCoreTests/EfficiencyBenchmarkTests.swift)

---

## 1. サマリー（6 実験の採否一覧）

| Exp | 手法 | 結果サマリー（M3 Pro 実測） | 判定 |
|---|---|---|---|
| **Exp 12A** | **ロード時 QKV + Gate/Up 量子化重み結合** | 全タスクで **+1.5〜3.7%** 高速化（`code_py_bsearch` `130.6 → 133.4 t/s`, `chat_turn2` `43.4 → 45.0 t/s`）、RAM 増分 0 MB、Greedy ハッシュ 100% 一致 | ✅ **採用** |
| **Exp 12B** | `MLX.compile(shapeless: true)` SwiGLU 融合 | 初回 Metal JIT に **+308 ms** かかり、定常速度も非融合と同等〜微減 | ❌ **不採用** |
| **Exp 13A** | Stochastic 全 `K` 行の GPU 残差サンプリング | Apple Silicon 統一メモリ（UMA）では CPU 1 行読取（~0.08 ms）より GPU `K` 行 scatter（~0.8 ms）が遅く、全タスクで **-0.5〜1.7 ms/step** 悪化 | ❌ **不採用** |
| **Exp 13B** | **Stochastic 全採択時 1 行事前サンプル + ステップ単位 `MemoryMonitor`** | `nAcc == k` 時の 2 回目 CPU-GPU 同期をゼロ化、トークン毎の `task_info` syscall 削減 | ✅ **採用** |
| **Exp 14** | **Hybrid EAGLE-3 Tree Attention (`HYB_T8_3211`)** | M=8 ツリー（`1+3+2+1+1`）と線形 `K=7` を動的切替。4 問合計検証ステップ **177 → 164（-7.3%）**、日本語 `unseen_keigo` **53.9 → 59.2 t/s（純ツリー） / 56.8 t/s（Hybrid）**、`math_quad` **107.1 t/s**、`long_722tok` **75.3 t/s（+33.5%）**、`long_2048tok` **53.9 t/s（+38.9%）**（一方 `M=16` は verify が 1.48× 重く不採用） | ✅ **採用** |
| **Exp 15A** | **モデルロード直後の System Prompt Pre-warm** | 263 ms の事前ウォームアップで、初回冷起動 Turn-1 の TTFT が **267.5 → 94.8 ms（2.82× 短縮）**、Greedy ハッシュ 100% 一致 | ✅ **採用** |
| **Exp 15B** | **512 tok チャンク分割 Prefill + `os_proc_available_memory()` 連携** | 3,406 tok 長文で TTFT **11.50 → 10.32 秒（-10.3%）**、Peak RAM **-121 MB**、後続デコード速度 **24.4 → 39.2 t/s（+60.7%）**、Greedy ハッシュ 100% 一致 | ✅ **採用** |
| **Exp 16** | **Thinking Budget (`maxThinkingTokens`) による `final` 強制遷移** | `reasoning=high, maxNewTokens=256` で無回答（`think=253, ans=0`）だった難問に対し、`budget=96` で正確に `think=96` で `<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>` を注入し回答フェーズへ遷移確認（デフォルト `nil` のオプトイン機能） | ✅ **採用** |
| **Exp 17** | `mlx_lm.awq` による 4-bit `g128` AWQ 再量子化 | EAGLE-3 採択率は `48.1% → 52.8%` へ向上したが、英語中心キャリブレーションの影響で 12 タスク精度が **12/12 → 11/12**（`ja_3lines` 失敗）、BPB が **0.6036 → 0.6224** へ悪化、EAGLE-3 速度も **85.4 → 74.5 t/s** に低下 | ❌ **不採用** |

---

## 2. 統合ベンチマーク Before（`45e0934`・Exp 6〜10）→ After（Exp 12〜16 採用版）

同一マシン・同一 Release ビルド設定での比較：

| シナリオ | Before Wall | After Wall | Before Decode | After Decode | Before RAM | After RAM | 変化 |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_math_greedy` (218 tok) | 2,220.0 ms | **2,133.7 ms** | 102.7 t/s | **107.1 t/s** | 4,495 MB | 4,509 MB | **+4.3% 高速化**（ハッシュ完全一致） |
| `short_jp_3lines` (59 tok) | 1,445.3 ms | 1,445.3 ms | 46.7 t/s | 46.6 t/s | 4,495 MB | 4,506 MB | 同等（純ツリー `T8_2221` 単体は 50.5 t/s） |
| `code_py_bsearch` (116 tok) | 1,070.7 ms | 1,051.5 ms<sup>*</sup> / 1,126.5 ms | 130.6 t/s | **133.4 t/s**<sup>*</sup> / 122.9 t/s | 4,496 MB | 4,503 MB | ハッシュ完全一致 |
| `long_722tok` (722→23 tok) | 2,244.4 ms | **2,138.1 ms** | 56.4 t/s | **75.3 t/s** | 4,570 MB | **4,561 MB** | **Decode +33.5%**（ハッシュ完全一致） |
| `long_2048tok` (1,976→23 tok) | 4,218.2 ms | **4,031.4 ms** | 38.8 t/s | **53.9 t/s** | 4,799 MB | **4,769 MB** | **Decode +38.9% / -30 MB**（ハッシュ完全一致） |
| `long_3406tok` (Exp 15B) | 12,486.3 ms | **10,931.7 ms** | 24.4 t/s | **39.2 t/s** | 4,811 MB | **4,690 MB** | **TTFT -10.3% / Decode +60.7% / -121 MB** |
| `chat_turn1` (96→46 tok) | 477.6 ms | **455.8 ms** | 110.1 t/s | **115.6 t/s** | 4,714 MB | 4,726 MB | **+5.0% 高速化**（TTFT 57.3 ms・ハッシュ完全一致） |
| `chat_turn2` (128→99 tok) | 2,384.4 ms | **2,233.9 ms** | 43.4 t/s | **46.3 t/s** | 4,721 MB | 4,725 MB | **+6.7% 高速化**（49→43 step・ハッシュ完全一致） |
| **冷起動 Turn-1 (Exp 15A)** | TTFT 267.5 ms | **TTFT 94.8 ms** | 115.2 t/s | **116.4 t/s** | 4,454 MB | 4,455 MB | **初回 TTFT 2.82× 短縮**（ハッシュ完全一致） |

<sup>*</sup> 単独 `LLMJP_EAGLE3_TREE=off` 計測時の `code_py_bsearch` は `132.9〜133.4 t/s`（`1,051.5〜1,055.0 ms`）。

---

## 3. 各実験の詳細データと技術的知見

### Exp 12: ロード時 QKV / Gate+Up 重み結合 + `MLX.compile` アブレーション
- 4-bit `group_size=128` は `hidden_size=4096` で割り切れるため、ロード時に `wq/wk/wv` と `gate/up` の `weight/scales/biases` を `axis=0` で結合し、元の個別レイヤーを解放（RAM 増分ゼロ、ファイル形式変更なし）。
- 32 層×3 = **96 回の Metal matmul ディスパッチ/step を削減**。
- **アブレーション結果**:
  - **重み結合のみ**: `short_math_greedy` `102.7 → 104.6 t/s`, `code_py_bsearch` `130.6 → 133.4 t/s`, `chat_turn2` `43.4 → 45.0 t/s`、初回ウォームアップ遅延ゼロ → **採用**。
  - **+ `compile(shapeless: true)` SwiGLU**: 初回 JIT で `+308 ms` 遅延し定常速度の優位も無し → **不採用**。

### Exp 13: Stochastic リジェクションサンプリング GPU 化（Apple Silicon UMA の重要な教訓）
4 問（`stoch_math`, `stoch_jp`, `stoch_code`, `stoch_keigo`）で `verify ms/step` を比較：
- 全 `K` 行を GPU で scatter + 残差計算: `49.7 / 46.3 / 50.9 / 45.4 ms/step`（初回 Metal JIT `157.6 ms`）
- 従来 CPU 1 行残差計算: `48.9 / 45.8 / 49.2 / 44.6 ms/step`（全 4 問で **0.5〜1.7 ms/step 高速**）
- **原因**: PCIe 越しの離散 GPU と異なり、Apple Silicon 統一メモリ（UMA）では 1 行（196 KB）の読取は L2 キャッシュ上で ~0.08 ms で終わるため、`K` 行全語彙（`7 × 49K`）の GPU 演算より圧倒的に軽い。
- **採用判断**: 全 `K` 行 GPU 残差は不採用とし、**全採択時（`nAcc == k`）の 1 行ボーナス事前サンプルのみ**を同一 `eval` に統合して 2 回目同期を廃止＋`MemoryMonitor` をステップ単位化。

### Exp 14: EAGLE-3 Tree Attention（`EagleTreeKVCache` + per-node `MLXFast.RoPE`）
`EagleTreeKVCache`（O(1) インプレース経路コンパクション）と `MLXFast.RoPE(offset: MLXArray)` によるノード別位置エンコードを実装し、4 問合計 597 tok で全モードを同一条件比較（全モード `hashOK = 1`）：

| モード | `jp_3lines` | `math_quad` | `code_bsearch` | `unseen_keigo` | 合計ステップ | 合計 Wall | 実効 t/s | ハッシュ一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ADAPT47`（基準・線形） | 46.8 t/s | 101.0 t/s | **130.6 t/s** | 53.9 t/s | 177 | 8,652.4 ms | 69.0 | ✅ |
| `T8_232` (1+2+3+2) | 34.4<sup>†</sup> | 82.7 t/s | 81.1 t/s | 56.5 t/s | 200 | 9,952.8 ms | 60.0 | ✅ |
| `T8_331` (1+3+3+1) | 48.3 t/s | 76.5 t/s | 81.5 t/s | 59.1 t/s | 198 | 9,506.5 ms | 62.8 | ✅ |
| `T8_2221` (1+2+2+2+1) | **50.5 t/s** | 87.2 t/s | 96.0 t/s | 54.3 t/s | 183 | 9,199.2 ms | 64.9 | ✅ |
| `T8_3211` (1+3+2+1+1) | 49.9 t/s | 86.8 t/s | 99.9 t/s | **59.2 t/s** | 179 | 8,856.7 ms | 67.4 | ✅ |
| `T16` (M=16) | 32.3 t/s | 70.6 t/s | 80.6 t/s | 46.0 t/s | 159 | 11,352.5 ms | 52.6 | ✅ |
| **`HYB_T8_3211`（採用）** | 45.0 t/s | **104.6 t/s** | 121.0 t/s | 56.8 t/s | **164 (-7.3%)** | **8,504.9 ms 🏆** | **70.2 🏆** | ✅ |

<sup>†</sup> `T8_232_jp_3lines` は初回ツリーマスク用 Metal シェーダーコンパイル時間を含む。
- **重要発見**: `M=16` は Metal 検証が `44 → 65 ms/step`（1.48×）に跳ね上がるため総合速度で劣後。一方 **Metal タイル境界 `M=8` に収めた `T8_3211` ツリー＋高採択時の線形 `K=7` ハイブリッド（`HYB_T8_3211`）** が、検証ステップ数を 177 → 164（-7.3%）へ減らし総合最速を達成（`GenerationConfig.useTreeAttention = true` デフォルト採用）。

### Exp 15A / 15B: System Prompt Pre-warm & 512 tok チャンク分割 Prefill
- **Pre-warm (`prewarmSystemPrompt`)**: ロード直後に共通 Harmony システムプロンプト（約 78 tok）を本体・ドラフト双方の KV キャッシュへ事前格納（263 ms）。`.low` と `.off` はシステムプロンプトが完全同一のため 1 回の Pre-warm で両方カバー。初回 Turn-1 TTFT が **267.5 → 94.8 ms（2.82×）** に短縮し、`ChatViewModel.loadModel` にも組み込み済み。
- **Chunked Prefill (`512 tok`)**: 中間チャンクでは `forwardAuxOnly` / `stepNoLogits` で `lm_head` を完全スキップし、チャンク毎に KV キャッシュを確定して中間 `aux` テンソル（4K 時 ~100 MB → 12.5 MB）を即解放。3,406 tok 長文で **TTFT -10.3%・Peak RAM -121 MB・後続デコード +60.7%（24.4 → 39.2 t/s）** を同時達成（ハッシュ 100% 一致）。さらに iOS では `os_proc_available_memory() < 1,200 MB` で自動的に KV8 へ切り替える Jetsam 防御を追加。

### Exp 16: Thinking Budget (`maxThinkingTokens`)
- `reasoning=high, maxNewTokens=256` で思考中にトークン切れ（`think=253, ans=0`）となっていたタスクに対し、`maxThinkingTokens = 96` を指定すると、正確に `think=96` 時点で KV キャッシュ（本体・ドラフト）と Rust `HarmonyStreamParser` を厳密同期したまま `<|end|><|start|>assistant<|channel|>final<|message|>` を注入し、回答（`final`）生成へ遷移することを確認。デフォルトは `nil`（無制限）で、アプリ・ライブラリ利用者が任意に上限を設定可能。

### Exp 17: AWQ 4-bit `g128` キャリブレーション量子化（不採用）
- `mlx_lm.awq`（32 サンプル × 256 tok × 10 グリッド、所要 7 分 5 秒）で `4bit-g128` モデルを生成し 12 タスク比較：
  - 現行 RTN `4bit-g128`: **12/12 (100%)**, BPB **0.6036**, EAGLE-3 **85.4 tok/s** (`48.1% acc`)
  - AWQ `4bit-g128`: **11/12 (91.7%)** ❌（`ja_3lines` 4 行出力）, BPB **0.6224** ❌, EAGLE-3 **74.5 tok/s** ❌（採択率のみ `52.8%` に向上）
- 英語中心のデフォルトキャリブレーションデータが日本語指示追従・日本語 BPB を劣化させたため不採用とし、現行 RTN `4bit-g128` を維持。

---

## 4. iPhone Duo（12 GB / `iPhone19,4`）実機ベンチマーク実測

[OnDeviceBenchmark.swift](../ios/LLMJpMobileKit/Sources/LLMJpCore/OnDeviceBenchmark.swift) の `--benchmark` ヘッドレスモードを Release 署名アプリ上で実行し、`xcrun devicectl device process launch --console` 経由で直接取得した実機データ（物理 RAM 11.30 GB / 起動時 Jetsam 残 6,132 MB / モデル読込 **2.31 秒**・読込後 RAM `4,336 MB`・Jetsam 残 `1,808 MB`）：

| シナリオ | TTFT | Wall | Decode 速度 | 単体比 (26.5 t/s) | tok/step | Peak RAM（Jetsam 残） | Mac とハッシュ一致 |
|---|---:|---:|---:|---:|---:|---:|---|
| 単体基準（EAGLE-3 なし・KV8） | 187.8 ms | 5.06 s | 26.5 tok/s | 1.00× | 1.00 | 4,290 MB（残 1,854 MB） | — |
| **Python コード (`code_py_bsearch`, Greedy)** | 104.6 ms | **1.23 s** | **103.3 tok/s** | **3.90×** | 6.39 | 4,437 MB（残 1,707 MB） | ✅ 完全一致 |
| **Python コード (`code_py_stoch`, `T=0.6`)** | 131.5 ms | **1.31 s** | **98.4 tok/s** | **3.71×** | 6.44 | 4,661 MB（残 1,484 MB） | — |
| **チャット Turn-1（Pre-warm 済, Greedy）** | **64.7 ms**<sup>*</sup> | **0.57 s** | **92.1 tok/s** | **3.48×** | 5.75 | 4,409 MB（残 1,735 MB） | ✅ 完全一致 |
| **数学 (`short_math_greedy`, 218 tok)** | **63.8 ms** | **2.69 s** | **83.1 tok/s** | **3.14×** | 5.17 | 4,436 MB（残 1,709 MB） | ✅ 完全一致 |
| **数学 (`short_math_stoch`, `T=0.6`)** | 85.1 ms | **2.41 s** | **74.2 tok/s** | **2.80×** | 4.62 | 4,657 MB（残 1,487 MB） | — |
| **日本語箇条書き (`short_jp_3lines`, Tree ON)** | 86.8 ms | **1.66 s** | **37.6 tok/s** | 1.42× | 2.19 | 4,433 MB（残 1,711 MB） | ✅ 完全一致 |
| （比較: Tree OFF `notree_jp_3lines`） | 87.8 ms | 1.72 s | 36.3 tok/s | 1.37× | 2.03 | 4,434 MB（残 1,710 MB） | ✅ 完全一致 |
| **長文 722 tok（Turn-1）** | 1,346.1 ms | 1.74 s | **58.8 tok/s** | 2.22× | 3.83 | 4,491 MB（残 1,654 MB） | ✅ 完全一致 |
| **長文 762 tok（Turn-2・713 tok 再利用）** | **125.7 ms** | **0.51 s** | **49.6 tok/s** | 1.87× | 3.00 | 4,485 MB（残 1,661 MB） | — |
| **長文 1,976 tok (`long_2048tok`)** | 2,486.6 ms | 3.04 s | **42.0 tok/s** | 1.58× | 3.29 | **4,676 MB（残 1,471 MB）** | ✅ 完全一致 |

<sup>*</sup> Pre-warm（142.3 ms）により、冷起動 Turn-1 の TTFT が **274.4 ms → 64.7 ms（4.24× 短縮）**。
- **Prefill（TTFT）**: `722 tok`（1.35 s vs M3 Pro 1.83 s）・`1,976 tok`（2.49 s vs M3 Pro 3.60 s）ともに iPhone Duo 実機が M3 Pro を上回る高速 Prefill を記録。
- **Hybrid Tree Attention**: iPhone 実機でも日本語（`36.3 → 37.6 t/s`, `-54 ms`）・コード（`103.1 → 103.3 t/s`, `-16 ms`）の双方で Tree OFF に勝利。
- **Jetsam 安全性**: 2K トークン入力時でも物理フットプリント **4,676 MB（Jetsam 残 1,471 MB）** と十分な安全余裕を維持。

---

## 5. Exp 18〜19: iPhone Duo 実機チューニング結果

### Exp 18: iPhone Duo 固有パラメータスイープ（`K=3..10`・Tree 形状・`cacheLimit`）【✅ 採用】
`--tune-iphone` で iPhone Duo 実機上の最適動作点を直接測定した結果、Apple M3 Pro とは異なる iPhone GPU 固有の特性が判明：
1. **`K=8` にタイル崖がない**: M3 Pro では -29% 急落した `K=8` が、iPhone Duo では `K=7` を **+6.2% 上回る**（熱平衡時 `code_bsearch`: `K=7` `64.6 t/s (6.82/st)` → **`K=8` `68.6 t/s (7.25/st)`**、4 問合計 Wall も `18,225 → 17,977 ms` で勝利）。
2. **2 段ドラフト `T8_331` が日本語文で圧勝**: 同一熱状態で `unseen_keigo` が `ADAPT47` `23.0 t/s` → `T8_3211`（3 段） `23.8 t/s` → **`T8_331`（2 段） `25.8 t/s（+12.2%、-981 ms）`**。メモリ帯域律速の iPhone ではドラフト呼び出し回数を 3 回→2 回に減らす効果が特に大きい。
3. **`Memory.cacheLimit = 256 MB` が最適**: `128 MB` `54.1 t/s (4,303 MB)` / **`256 MB` `54.8 t/s (4,233 MB)`** / `512 MB` `53.5 t/s (4,231 MB)`。
4. **採用 (`#if os(iOS)`)**: [MLXBackend.swift](../ios/LLMJpMobileKit/Sources/LLMJpCore/MLXBackend.swift) に iOS 専用分岐を追加し、`maxAdaptiveK = 8` + `HYB_T8_331` をデフォルト化。冷起動実機ベンチで **`code_py_bsearch` `103.3 → 104.5 tok/s`（`7.25 tok/step`）**、**`short_math_greedy` `83.1 → 84.1 tok/s`（`5.56 tok/step`）**、**`short_math_stoch` `74.2 → 78.9 tok/s`（+6.3%）** へ向上（全 Greedy ハッシュ 100% 一致）。

### Exp 19: EAGLE-3 ドラフト軽量化（`3-bit g128` / `32K 語彙縮小`）実機比較【❌ デフォルト不採用・現行 `48K 4-bit g64` 維持】
100% 無損失（全ケースで出力ハッシュ完全一致）のままドラフト読込帯域を削る 2 候補を iPhone Duo 実機で比較：

| ドラフト構成 | サイズ | `prewarm_t1` | `short_math` | `short_jp` | `code_py` | `long_722` | `math_stoch` | `code_stoch` | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`48K 4-bit g64`（現行・維持）** | 263.2 MB | **90.5 t/s** | 84.1 t/s | 35.1 t/s | **104.5 t/s** | **55.8 t/s** | 78.9 t/s | **89.7 t/s** | 4,674 MB |
| `48K 3-bit g128` | **190.1 MB** | 71.8 t/s | 87.5 t/s | 34.7 t/s | 92.6 t/s | 49.9 t/s | 77.2 t/s | 73.5 t/s | **4,598 MB (-76 MB)** |
| `32K 4-bit g128` | 216.9 MB | 78.9 t/s | **90.0 t/s** | **36.2 t/s** | 91.6 t/s | 43.9 t/s | **90.3 t/s** | 83.2 t/s | 4,630 MB (-44 MB) |

- **知見**: `32K 4-bit g128` は数字・基本仮名中心の数学で **90.0〜90.3 tok/s（+7〜14%）** と最高速を記録した一方、コード・長文専門語の一部が 32K 外に落ちるため採択率が下がり総合では現行 `48K 4-bit g64` が最速。RAM 最優先（8GB 級端末向け）の省メモリ選択肢として `export_eagle3_mlx.py` の `--draft-vocab` / `--bits 3` 対応は残しつつ、iPhone Duo デフォルトは **`48K 4-bit g64`（263.2 MB）** を維持。



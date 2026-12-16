import Foundation
import Testing
@testable import LLMJpCore

/// TerminalBench 2.1 (FT-LLM 2027) multi-turn Mac benchmark suite.
/// Gated by `LLMJP_RUN_TB21_BENCH=1` and `LLMJP_TEST_MODEL_DIR`.
@Suite(.serialized)
struct MacTerminalBenchTests {
    private static func fnv1a64(_ text: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for b in text.utf8 {
            hash ^= UInt64(b)
            hash = hash &* 0x100000001b3
        }
        return String(format: "%016llx", hash)
    }

    private static let agentSystemPrompt = """
    You are a helpful software engineering assistant solving Terminal-Bench 2.1 tasks inside a Linux container.
    You have access to a bash tool (`bash(command: str)`).
    Inspect the filesystem, implement clean fixes, write and run tests, and verify all requirements before finishing.
    Always explain your reasoning concisely, then output the exact bash command or Python implementation needed for the current step.
    Guidelines:
    - Check Python version, installed packages, and directory contents under `/app`.
    - Handle edge cases such as `KeyboardInterrupt`, `asyncio.CancelledError`, empty inputs, and malformed log lines.
    - Keep commands deterministic and non-interactive.
    - Verify outputs with assertions before reporting completion.
    """

    private static func makeLogDump(day: String, source: String, lines: Int) -> String {
        let templates = [
            "\(day) 08:14:22.103 [INFO] \(source): request_id=req_90412 latency_ms=14 status=200 path=/v1/orders",
            "\(day) 08:14:23.418 [WARNING] \(source): pool_usage=84% active=42 max=50 retry_queue=3",
            "\(day) 08:14:25.881 [ERROR] \(source): timeout waiting for upstream shard-02 after 3000ms (attempt=2)",
            "\(day) 08:14:26.012 [INFO] \(source): circuit_breaker state=half_open recovered_shards=3/4",
            "\(day) 08:14:29.774 [WARNING] \(source): slow_query duration_ms=612 table=events_archive rows=18420",
        ]
        var out = "=== /app/logs/\(day)_\(source).log ===\n"
        out.reserveCapacity(lines * 96)
        for i in 0..<lines {
            out += "\(i + 1): \(templates[i % templates.count])\n"
        }
        return out
    }

    private static func makeAsyncTraceback(repeatCount: Int) -> String {
        let block = """
        FAILED tests/test_run.py::test_keyboard_interrupt_cleanup - AssertionError: cleanup_called expected 5, got 2
        Traceback (most recent call last):
          File "/app/tests/test_run.py", line 84, in test_keyboard_interrupt_cleanup
            asyncio.run(run_tasks(tasks, max_concurrent=3))
          File "/app/run.py", line 41, in run_tasks
            await asyncio.gather(*running)
          File "/usr/lib/python3.12/asyncio/tasks.py", line 860, in gather
            return await fut
        asyncio.exceptions.CancelledError
        Captured stdout:
        task_0 started -> acquiring semaphore (slots=3)
        task_1 started -> acquiring semaphore (slots=2)
        task_2 started -> acquiring semaphore (slots=1)
        SIGINT received during task_1; task_3 and task_4 never entered finally cleanup
        """
        return (0..<repeatCount).map { "Run #\($0 + 1):\n" + block }.joined(separator: "\n")
    }

    private func runTurn(
        label: String,
        backend: MLXBackend,
        messages: [ChatMessagePayload],
        config: GenerationConfig
    ) async throws -> (metrics: InferenceMetrics, wallMs: Double, hash: String, answer: String, thinking: String) {
        let collector = TB21Collector()
        let t0 = CFAbsoluteTimeGetCurrent()
        let m = try await backend.generate(messages: messages, config: config) { event, _ in
            if case .delta(let ch, let text) = event {
                collector.append(ch: ch, text: text)
            }
        }
        let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let snap = collector.snapshot()
        let hash = Self.fnv1a64(snap.thinking + "\n---\n" + snap.answer)
        let pad = label.padding(toLength: 20, withPad: " ", startingAt: 0)
        fputs(String(
            format: "[TB21] %@ | KV%2d | pTok=%5d (re=%5d) gen=%3d | TTFT=%7.1f ms | Wall=%7.1f ms | %5.1f t/s | acc=%4.1f%% (%.2f/st) | RAM=%5.0f MB | hash=%@\n",
            pad, m.effectiveKVWidth, m.promptTokens, m.reusedPromptTokens, m.generatedTokens,
            m.ttftMs, wallMs, m.decodeTokensPerSecond,
            m.eagle3AcceptRate * 100.0, m.eagle3TokensPerStep,
            m.memoryFootprintMB, hash
        ), stderr)
        return (m, wallMs, hash, snap.answer, snap.thinking)
    }

    @Test
    func runTerminalBench21MacSuite() async throws {
        guard ProcessInfo.processInfo.environment["LLMJP_RUN_TB21_BENCH"] == "1" else { return }
        guard let modelPath = ProcessInfo.processInfo.environment["LLMJP_TEST_MODEL_DIR"], !modelPath.isEmpty else {
            return
        }
        let env = ProcessInfo.processInfo.environment
        let kvModeEnv = env["LLMJP_BENCH_KV"] ?? "auto"
        let kvBits: Int? = (kvModeEnv == "auto") ? nil : (kvModeEnv == "16" ? nil : Int(kvModeEnv))
        let forceKV16 = (kvModeEnv == "16")
        let runMode = env["LLMJP_TB21_MODE"] ?? "all" // all | greedy | stoch | kv_sweep

        let backend = MLXBackend()
        try await backend.load(modelDirectory: URL(fileURLWithPath: modelPath, isDirectory: true))
        if let cacheMB = env["LLMJP_CACHE_LIMIT_MB"].flatMap({ Int($0) }) {
            await backend.setMetalCacheLimitMB(cacheMB)
        }

        // Warmup Metal pipelines
        _ = try await runTurn(
            label: "warmup",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "pwd")],
            config: GenerationConfig(maxNewTokens: 16, temperature: 0.0, topP: 1.0, reasoningEffort: .off)
        )

        func makeCfg(maxTok: Int, temp: Float, topP: Float, effort: ReasoningEffort) -> GenerationConfig {
            var c = GenerationConfig(
                maxNewTokens: maxTok,
                temperature: temp,
                topP: topP,
                reasoningEffort: effort,
                kvBits: kvBits,
                useEagle3: true,
                adaptiveDraftK: true,
                reusePrefixCache: true
            )
            if forceKV16 {
                // Force FP16 KV via explicit nil? Note: resolveEffectiveKVBits only skips auto when kvBits != nil.
                // Setting kvBits = 16 isn't supported directly; handled via LLMJP_BENCH_KV=8 vs auto.
                c.kvBits = nil
            }
            return c
        }

        // ============================================================
        // Suite 1: Task A (cancel-async-tasks) — 5-turn agent loop
        // Prompt grows ~700 -> ~1,600 -> ~2,700 -> ~4,400 -> ~6,500 tok
        // ============================================================
        if runMode == "all" || runMode == "greedy" {
            fputs("\n=== TB21 Task A: cancel-async-tasks (5-turn Greedy, medium) ===\n", stderr)
            await backend.resetPrefixCache()
            let cfgA = makeCfg(maxTok: 256, temp: 0.0, topP: 1.0, effort: .medium)

            let taskAInstruction = """
            Python 関数 `async run_tasks(tasks: list[Callable[[], Awaitable[None]]], max_concurrent: int) -> None` を作成してください。
            各タスクは実行すべき非同期ジョブで、`max_concurrent` は同時に実行できるタスクの最大数です。
            関数は `/app/run.py` というファイルに配置し、`from run import run_tasks` でインポートできるようにしてください。
            システム Python を使用して実装してください。必要に応じてパッケージをインストールして構いません。
            実行中にキーボード割り込みでキャンセルすることがありますが、その場合でもタスクのクリーンアップコードが必ず実行されるようにしてください。
            まず `/app` を確認して最初の実装方針と `/app/run.py` のコード案を出力してください。
            """

            var msgsA: [ChatMessagePayload] = [
                ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
                ChatMessagePayload(role: "user", content: taskAInstruction),
            ]
            var totalWallA = 0.0
            var totalTTFTA = 0.0
            var totalGenA = 0
            var hashesA: [String] = []

            let r1 = try await runTurn(label: "A_t1_init", backend: backend, messages: msgsA, config: cfgA)
            totalWallA += r1.wallMs; totalTTFTA += r1.metrics.ttftMs; totalGenA += r1.metrics.generatedTokens; hashesA.append(r1.hash)
            msgsA.append(ChatMessagePayload(role: "assistant", content: r1.answer))

            let obs2 = """
            [bash output]
            $ ls -la /app && python3 --version
            total 16
            drwxr-xr-x 2 root root 4096 Aug 12 09:00 .
            -rw-r--r-- 1 root root  412 Aug 12 09:00 README.txt
            Python 3.12.3
            $ cat /app/README.txt
            Place async def run_tasks(tasks, max_concurrent) in /app/run.py.
            Requirements:
            1. Never run more than max_concurrent tasks concurrently.
            2. When SIGINT / KeyboardInterrupt interrupts execution, cancel running tasks and await all their finally/cleanup blocks before propagating KeyboardInterrupt or returning cleanly.
            3. Do not start queued tasks after cancellation begins.
            4. Preserve deterministic completion when no interrupt occurs.
            """ + "\n" + Self.makeAsyncTraceback(repeatCount: 4) + "\nエラーを確認し、`/app/run.py` の修正コードを出力してください。"
            msgsA.append(ChatMessagePayload(role: "user", content: obs2))

            let r2 = try await runTurn(label: "A_t2_1.6k", backend: backend, messages: msgsA, config: cfgA)
            totalWallA += r2.wallMs; totalTTFTA += r2.metrics.ttftMs; totalGenA += r2.metrics.generatedTokens; hashesA.append(r2.hash)
            msgsA.append(ChatMessagePayload(role: "assistant", content: r2.answer))

            let obs3 = """
            [bash output]
            $ pytest -vv tests/test_run.py
            """ + "\n" + Self.makeAsyncTraceback(repeatCount: 7) + "\n2,048トークンを超えた履歴です。セマフォ解放と `asyncio.shield` / `CancelledError` 処理を見直して `/app/run.py` を修正してください。"
            msgsA.append(ChatMessagePayload(role: "user", content: obs3))

            let r3 = try await runTurn(label: "A_t3_2.7k", backend: backend, messages: msgsA, config: cfgA)
            totalWallA += r3.wallMs; totalTTFTA += r3.metrics.ttftMs; totalGenA += r3.metrics.generatedTokens; hashesA.append(r3.hash)
            msgsA.append(ChatMessagePayload(role: "assistant", content: r3.answer))

            let obs4 = """
            [bash output]
            $ pytest -vv tests/test_run.py --count=5
            """ + "\n" + Self.makeAsyncTraceback(repeatCount: 9) + "\nエッジケース（空リスト、`max_concurrent=1`、複数タスク同時キャンセル）をすべて満たす最終版 `/app/run.py` を書いてください。"
            msgsA.append(ChatMessagePayload(role: "user", content: obs4))

            let r4 = try await runTurn(label: "A_t4_4.4k", backend: backend, messages: msgsA, config: cfgA)
            totalWallA += r4.wallMs; totalTTFTA += r4.metrics.ttftMs; totalGenA += r4.metrics.generatedTokens; hashesA.append(r4.hash)
            msgsA.append(ChatMessagePayload(role: "assistant", content: r4.answer))

            let obs5 = """
            [bash output]
            $ pytest -vv tests/test_run.py --count=10
            """ + "\n" + Self.makeLogDump(day: "2025-08-12", source: "pytest_async", lines: 60) + "\n全テスト通過を確認しました。最終確認コマンドと結果の要約を1段落で出力してください。"
            msgsA.append(ChatMessagePayload(role: "user", content: obs5))

            let r5 = try await runTurn(label: "A_t5_6.5k", backend: backend, messages: msgsA, config: cfgA)
            totalWallA += r5.wallMs; totalTTFTA += r5.metrics.ttftMs; totalGenA += r5.metrics.generatedTokens; hashesA.append(r5.hash)

            fputs(String(
                format: "[TB21 SUMMARY A] 5-turn Wall=%7.1f ms | sumTTFT=%7.1f ms | sumGen=%d | eff=%5.1f t/s | hashes=%@\n",
                totalWallA, totalTTFTA, totalGenA, Double(totalGenA) / (totalWallA / 1000.0), hashesA.joined(separator: ",")
            ), stderr)

            // ============================================================
            // Suite 2: Task B (log-summary-date-ranges) — 4-turn long-context loop
            // Prompt grows ~1,200 -> ~3,600 -> ~7,200 -> ~10,800 tok
            // ============================================================
            fputs("\n=== TB21 Task B: log-summary-date-ranges (4-turn Long Context up to ~11K, Greedy, medium) ===\n", stderr)
            await backend.resetPrefixCache()
            let cfgB = makeCfg(maxTok: 256, temp: 0.0, topP: 1.0, effort: .medium)

            let taskBInstruction = """
            /app/logs に複数のログファイルがあります。各ログファイル名は `YYYY-MM-DD_<source>.log` というパターンに従います（例: `2025-08-10_db.log`）。
            すべてのログを解析し、以下の日付範囲ごとに各重大度（`ERROR`、`WARNING`、`INFO`）が出現した回数をカウントし、`/app/summary.csv` を作成してください。
            - today (2025-08-12)
            - last_7_days (2025-08-06..2025-08-12)
            - last_30_days (2025-07-14..2025-08-12)
            - month_to_date (2025-08-01..2025-08-12)
            - total
            現在の日付は `2025-08-12` です。
            """ + "\n" + Self.makeLogDump(day: "2025-08-12", source: "db", lines: 25) + "\nまずログ形式を解析し、集計スクリプト案を出力してください。"

            var msgsB: [ChatMessagePayload] = [
                ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
                ChatMessagePayload(role: "user", content: taskBInstruction),
            ]
            var totalWallB = 0.0
            var totalTTFTB = 0.0
            var totalGenB = 0
            var hashesB: [String] = []

            let b1 = try await runTurn(label: "B_t1_1.2k", backend: backend, messages: msgsB, config: cfgB)
            totalWallB += b1.wallMs; totalTTFTB += b1.metrics.ttftMs; totalGenB += b1.metrics.generatedTokens; hashesB.append(b1.hash)
            msgsB.append(ChatMessagePayload(role: "assistant", content: b1.answer))

            let bObs2 = "[bash output]\n" + Self.makeLogDump(day: "2025-08-10", source: "api", lines: 70) + "\n境界日付（7日前・30日前・月初）の判定を確認してスクリプトを更新してください。"
            msgsB.append(ChatMessagePayload(role: "user", content: bObs2))
            let b2 = try await runTurn(label: "B_t2_3.6k", backend: backend, messages: msgsB, config: cfgB)
            totalWallB += b2.wallMs; totalTTFTB += b2.metrics.ttftMs; totalGenB += b2.metrics.generatedTokens; hashesB.append(b2.hash)
            msgsB.append(ChatMessagePayload(role: "assistant", content: b2.answer))

            let bObs3 = "[bash output]\n" + Self.makeLogDump(day: "2025-07-20", source: "worker", lines: 105) + "\n不正行や複数ファイル結合を含めた完全版 Python スクリプトを出力してください。"
            msgsB.append(ChatMessagePayload(role: "user", content: bObs3))
            let b3 = try await runTurn(label: "B_t3_7.2k", backend: backend, messages: msgsB, config: cfgB)
            totalWallB += b3.wallMs; totalTTFTB += b3.metrics.ttftMs; totalGenB += b3.metrics.generatedTokens; hashesB.append(b3.hash)
            msgsB.append(ChatMessagePayload(role: "assistant", content: b3.answer))

            let bObs4 = "[bash output]\n" + Self.makeLogDump(day: "2025-06-15", source: "batch", lines: 105) + "\n`/app/summary.csv` の検証コマンドと想定出力フォーマットを出力してください。"
            msgsB.append(ChatMessagePayload(role: "user", content: bObs4))
            let b4 = try await runTurn(label: "B_t4_10.8k", backend: backend, messages: msgsB, config: cfgB)
            totalWallB += b4.wallMs; totalTTFTB += b4.metrics.ttftMs; totalGenB += b4.metrics.generatedTokens; hashesB.append(b4.hash)

            fputs(String(
                format: "[TB21 SUMMARY B] 4-turn Wall=%7.1f ms | sumTTFT=%7.1f ms | sumGen=%d | eff=%5.1f t/s | hashes=%@\n",
                totalWallB, totalTTFTB, totalGenB, Double(totalGenB) / (totalWallB / 1000.0), hashesB.joined(separator: ",")
            ), stderr)
        }

        // ============================================================
        // Suite 3: Stochastic (T=0.6, top_p=0.95, medium) 3-turn agent loop
        // ============================================================
        if runMode == "all" || runMode == "stoch" {
            fputs("\n=== TB21 Task C: Stochastic T=0.6 top_p=0.95 (3-turn, medium) ===\n", stderr)
            await backend.resetPrefixCache()
            let cfgC = makeCfg(maxTok: 256, temp: 0.6, topP: 0.95, effort: .medium)

            var msgsC: [ChatMessagePayload] = [
                ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
                ChatMessagePayload(role: "user", content: """
                Python 関数 `async run_tasks(tasks, max_concurrent)` を `/app/run.py` に実装し、`KeyboardInterrupt` 時もクリーンアップを保証してください。
                まず最小構成の実装コードを出力してください。
                """),
            ]
            var totalWallC = 0.0
            var totalGenC = 0

            let c1 = try await runTurn(label: "C_t1_stoch", backend: backend, messages: msgsC, config: cfgC)
            totalWallC += c1.wallMs; totalGenC += c1.metrics.generatedTokens
            msgsC.append(ChatMessagePayload(role: "assistant", content: c1.answer))

            msgsC.append(ChatMessagePayload(role: "user", content: "[bash output]\n" + Self.makeAsyncTraceback(repeatCount: 8) + "\n上記トレースバックの原因を修正した `/app/run.py` を出力してください。"))
            let c2 = try await runTurn(label: "C_t2_stoch_2.6k", backend: backend, messages: msgsC, config: cfgC)
            totalWallC += c2.wallMs; totalGenC += c2.metrics.generatedTokens
            msgsC.append(ChatMessagePayload(role: "assistant", content: c2.answer))

            msgsC.append(ChatMessagePayload(role: "user", content: "[bash output]\n" + Self.makeLogDump(day: "2025-08-12", source: "pytest", lines: 80) + "\n最終的なテストスクリプト `tests/test_run.py` を出力してください。"))
            let c3 = try await runTurn(label: "C_t3_stoch_5.2k", backend: backend, messages: msgsC, config: cfgC)
            totalWallC += c3.wallMs; totalGenC += c3.metrics.generatedTokens

            fputs(String(
                format: "[TB21 SUMMARY C] 3-turn Wall=%7.1f ms | sumGen=%d | eff=%5.1f t/s\n",
                totalWallC, totalGenC, Double(totalGenC) / (totalWallC / 1000.0)
            ), stderr)
        }

        await backend.unload()
    }

    @Test
    func sweepMacTerminalBenchKnobs() async throws {
        guard ProcessInfo.processInfo.environment["LLMJP_RUN_TB21_SWEEP"] == "1" else { return }
        guard let modelPath = ProcessInfo.processInfo.environment["LLMJP_TEST_MODEL_DIR"], !modelPath.isEmpty else {
            return
        }
        let backend = MLXBackend()
        try await backend.load(modelDirectory: URL(fileURLWithPath: modelPath, isDirectory: true))
        setenv("LLMJP_KV16_MAX_TOKENS", "32768", 1)

        // Warmup
        _ = try await runTurn(
            label: "warmup",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "pwd")],
            config: GenerationConfig(maxNewTokens: 16, temperature: 0.0, topP: 1.0, reasoningEffort: .off)
        )

        // ============================================================
        // Part 1: Prefill Chunk Size & Metal Cache Limit Sweep (Cold ~3.5K & Delta ~4K on ~4K cached)
        // ============================================================
        fputs("\n=== SWEEP 1: Prefill Chunk & Metal CacheLimit (FP16 KV) ===\n", stderr)
        let pBase = [
            ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
            ChatMessagePayload(role: "user", content: Self.makeLogDump(day: "2025-08-12", source: "db", lines: 100) + "\nログを解析してください。"),
        ]
        var pDelta = pBase
        pDelta.append(ChatMessagePayload(role: "assistant", content: "確認しました。次のログを貼ってください。"))
        pDelta.append(ChatMessagePayload(role: "user", content: Self.makeLogDump(day: "2025-08-11", source: "api", lines: 110) + "\n続けて解析してください。"))

        for cacheMB in [256, 1024, 2048, 4096] {
            await backend.setMetalCacheLimitMB(cacheMB)
            for chunk in [256, 512, 1024, 2048, 4096, 0] {
                if cacheMB != 2048 && chunk != 512 && chunk != 2048 { continue }
                await backend.resetPrefixCache()
                var cfg = GenerationConfig(maxNewTokens: 8, temperature: 0.0, topP: 1.0, reasoningEffort: .off, useTreeAttention: false)
                cfg.tuning.chunk = chunk
                let r1 = try await runTurn(label: "pf_c\(cacheMB)_ch\(chunk)_cold", backend: backend, messages: pBase, config: cfg)
                let r2 = try await runTurn(label: "pf_c\(cacheMB)_ch\(chunk)_dlt", backend: backend, messages: pDelta, config: cfg)
                fputs(String(
                    format: "[SWEEP1] cache=%4dMB chunk=%4d | cold(%d tok)=%6.1f ms | delta(%d new on %d)=%6.1f ms | sum=%7.1f ms | RAM=%5.0f MB\n",
                    cacheMB, chunk, r1.metrics.promptTokens, r1.metrics.ttftMs,
                    r2.metrics.promptTokens - r2.metrics.reusedPromptTokens, r2.metrics.reusedPromptTokens,
                    r2.metrics.ttftMs, r1.metrics.ttftMs + r2.metrics.ttftMs, r2.metrics.memoryFootprintMB
                ), stderr)
            }
        }

        // ============================================================
        // Part 2: EAGLE-3 K / Adaptive / Tree Sweep across Short (410), Mid (4.5K), Long (10K)
        // ============================================================
        fputs("\n=== SWEEP 2: EAGLE-3 K & Tree Policy (Greedy, FP16 KV) ===\n", stderr)
        await backend.setMetalCacheLimitMB(2048)

        let shortMsgs = [
            ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
            ChatMessagePayload(role: "user", content: "Python 関数 `async run_tasks(tasks, max_concurrent)` を `/app/run.py` に実装し、`KeyboardInterrupt` 時もクリーンアップが必ず実行されるコードを書いてください。"),
        ]
        let midMsgs = [
            ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
            ChatMessagePayload(role: "user", content: Self.makeAsyncTraceback(repeatCount: 16) + "\n上のトレースバックの原因を特定し、修正版 `/app/run.py` を実装してください。"),
        ]
        let longMsgs = [
            ChatMessagePayload(role: "system", content: Self.agentSystemPrompt),
            ChatMessagePayload(role: "user", content: Self.makeLogDump(day: "2025-08-12", source: "db", lines: 150) + "\n" + Self.makeLogDump(day: "2025-08-11", source: "api", lines: 150) + "\n日付範囲別に ERROR/WARNING/INFO を集計して `/app/summary.csv` を出力する Python スクリプトを書いてください。"),
        ]

        struct PolicySpec {
            let name: String
            let fixedK: Int?
            let adaptive: Bool
            let treeEnv: String
            let draftMode: DuoTuning.Draft
        }
        let policies: [PolicySpec] = [
            PolicySpec(name: "HYB_T8_3211", fixedK: nil, adaptive: true, treeEnv: "hybrid_t8_3211", draftMode: .baseline),
            PolicySpec(name: "HYB_T8_331", fixedK: nil, adaptive: true, treeEnv: "hybrid_t8_331", draftMode: .baseline),
            PolicySpec(name: "ADAPT47_lin", fixedK: nil, adaptive: true, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K2", fixedK: 2, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K3", fixedK: 3, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K4", fixedK: 4, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K5", fixedK: 5, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K6", fixedK: 6, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K7", fixedK: 7, adaptive: false, treeEnv: "off", draftMode: .baseline),
        ]

        // Pre-warm each context length ONCE by passing identical prefix? Better: run each context length across all policies reusing its exact prompt prefix!
        let contexts: [(String, [ChatMessagePayload])] = [
            ("short", shortMsgs),
            ("mid4k", midMsgs),
            ("long10k", longMsgs),
        ]
        for (ctxName, msgs) in contexts {
            fputs("\n--- Context: \(ctxName) (Greedy, medium, 256 tok) ---\n", stderr)
            // Prime prefix cache for this context so all policies test pure decode speed quickly!
            await backend.resetPrefixCache()
            var primeCfg = GenerationConfig(maxNewTokens: 4, temperature: 0.0, topP: 1.0, reasoningEffort: .medium, useTreeAttention: false)
            primeCfg.tuning.chunk = 2048
            _ = try await runTurn(label: "\(ctxName)_prime", backend: backend, messages: msgs, config: primeCfg)

            var refHash: String? = nil
            for pol in policies {
                setenv("LLMJP_EAGLE3_TREE", pol.treeEnv, 1)
                var cfg = GenerationConfig(
                    maxNewTokens: 256,
                    temperature: 0.0,
                    topP: 1.0,
                    reasoningEffort: .medium,
                    useEagle3: true,
                    draftTokens: pol.fixedK,
                    adaptiveDraftK: pol.adaptive,
                    useTreeAttention: pol.treeEnv != "off",
                    reusePrefixCache: true
                )
                cfg.tuning.chunk = 2048
                cfg.tuning.draft = pol.draftMode
                let r = try await runTurn(label: "\(ctxName)_\(pol.name)", backend: backend, messages: msgs, config: cfg)
                if refHash == nil { refHash = r.hash }
                let match = (r.hash == refHash) ? "OK" : "DIFF"
                fputs(String(
                    format: "[SWEEP2] ctx=%-7s pol=%-12s | dec=%5.1f t/s | acc=%4.1f%% (%.2f/st) | TTFT=%6.1f ms | hash=%s\n",
                    (ctxName as NSString).utf8String!, (pol.name as NSString).utf8String!,
                    r.metrics.decodeTokensPerSecond, r.metrics.eagle3AcceptRate * 100.0,
                    r.metrics.eagle3TokensPerStep, r.metrics.ttftMs, (match as NSString).utf8String!
                ), stderr)
            }
        }

        // ============================================================
        // Part 3: Stochastic T=0.6 top_p=0.95 Sweep on Mid (4K) & Long (10K)
        // ============================================================
        fputs("\n=== SWEEP 3: EAGLE-3 Policy (Stochastic T=0.6, top_p=0.95, medium, 256 tok) ===\n", stderr)
        setenv("LLMJP_EAGLE3_TREE", "off", 1)
        let stochPolicies: [PolicySpec] = [
            PolicySpec(name: "ADAPT47", fixedK: nil, adaptive: true, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "SHORT_2_7", fixedK: nil, adaptive: true, treeEnv: "off", draftMode: .short),
            PolicySpec(name: "SINGLE_1_7", fixedK: nil, adaptive: true, treeEnv: "off", draftMode: .single),
            PolicySpec(name: "TIMED_1_7", fixedK: nil, adaptive: true, treeEnv: "off", draftMode: .timed),
            PolicySpec(name: "FIXED_K3", fixedK: 3, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K5", fixedK: 5, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K6", fixedK: 6, adaptive: false, treeEnv: "off", draftMode: .baseline),
            PolicySpec(name: "FIXED_K7", fixedK: 7, adaptive: false, treeEnv: "off", draftMode: .baseline),
        ]
        for (ctxName, msgs) in [("mid4k", midMsgs), ("long10k", longMsgs)] {
            fputs("\n--- Context: \(ctxName) (T=0.6, top_p=0.95, medium, 256 tok) ---\n", stderr)
            await backend.resetPrefixCache()
            var primeCfg = GenerationConfig(maxNewTokens: 4, temperature: 0.0, topP: 1.0, reasoningEffort: .medium, useTreeAttention: false)
            primeCfg.tuning.chunk = 2048
            _ = try await runTurn(label: "\(ctxName)_sprime", backend: backend, messages: msgs, config: primeCfg)

            for pol in stochPolicies {
                var cfg = GenerationConfig(
                    maxNewTokens: 256,
                    temperature: 0.6,
                    topP: 0.95,
                    reasoningEffort: .medium,
                    useEagle3: true,
                    draftTokens: pol.fixedK,
                    adaptiveDraftK: pol.adaptive,
                    useTreeAttention: false,
                    reusePrefixCache: true
                )
                cfg.tuning.chunk = 2048
                cfg.tuning.draft = pol.draftMode
                let r = try await runTurn(label: "s_\(ctxName)_\(pol.name)", backend: backend, messages: msgs, config: cfg)
                fputs(String(
                    format: "[SWEEP3] ctx=%-7s pol=%-12s | dec=%5.1f t/s | acc=%4.1f%% (%.2f/st)\n",
                    (ctxName as NSString).utf8String!, (pol.name as NSString).utf8String!,
                    r.metrics.decodeTokensPerSecond, r.metrics.eagle3AcceptRate * 100.0,
                    r.metrics.eagle3TokensPerStep
                ), stderr)
            }
        }

        unsetenv("LLMJP_EAGLE3_TREE")
        unsetenv("LLMJP_KV16_MAX_TOKENS")
        await backend.unload()
    }
}

private final class TB21Collector: @unchecked Sendable {
    private let lock = NSLock()
    private var thinking = ""
    private var answer = ""

    func append(ch: StreamChannelKind, text: String) {
        lock.lock()
        defer { lock.unlock() }
        if ch == .analysis { thinking.append(text) }
        else { answer.append(text) }
    }

    func snapshot() -> (thinking: String, answer: String) {
        lock.lock()
        defer { lock.unlock() }
        return (thinking, answer)
    }
}

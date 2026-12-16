import Foundation
import Testing
@testable import LLMJpCore

/// Standardized Swift Release benchmark suite for PLAN.md Experiments 6–11.
/// Skips automatically unless `LLMJP_RUN_BENCH=1` and `LLMJP_TEST_MODEL_DIR` are set.
struct EfficiencyBenchmarkTests {
    private static func fnv1a64(_ text: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for b in text.utf8 {
            hash ^= UInt64(b)
            hash = hash &* 0x100000001b3
        }
        return String(format: "%016llx", hash)
    }

    private func runCase(
        label: String,
        backend: MLXBackend,
        messages: [ChatMessagePayload],
        config: GenerationConfig
    ) async throws -> (metrics: InferenceMetrics, wallMs: Double, hash: String, answer: String) {
        let collector = BenchCollector()
        let t0 = CFAbsoluteTimeGetCurrent()
        let m = try await backend.generate(messages: messages, config: config) { event, _ in
            if case .delta(let ch, let text) = event {
                collector.append(ch: ch, text: text)
            }
        }
        let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let snap = collector.snapshot()
        let combined = snap.thinking + "\n---\n" + snap.answer
        let hash = Self.fnv1a64(combined)
        let padLabel = label.padding(toLength: 22, withPad: " ", startingAt: 0)
        fputs(String(
            format: "[BENCH] %@ | pTok=%4d (re=%4d) gen=%3d | TTFT=%6.1f ms | Wall=%6.1f ms | %5.1f t/s | acc=%4.1f%% (%.2f/st) | RAM=%5.0f MB | hash=%@\n",
            padLabel,
            m.promptTokens, m.reusedPromptTokens, m.generatedTokens, m.ttftMs, wallMs,
            m.decodeTokensPerSecond, m.eagle3AcceptRate * 100.0, m.eagle3TokensPerStep,
            m.memoryFootprintMB, hash
        ), stderr)
        return (m, wallMs, hash, snap.answer)
    }

    @Test
    func runEfficiencyBenchmarkSuite() async throws {
        guard ProcessInfo.processInfo.environment["LLMJP_RUN_BENCH"] == "1" else { return }
        guard let modelPath = ProcessInfo.processInfo.environment["LLMJP_TEST_MODEL_DIR"], !modelPath.isEmpty else {
            return
        }
        let modelDir = URL(fileURLWithPath: modelPath, isDirectory: true)
        let kvModeEnv = ProcessInfo.processInfo.environment["LLMJP_BENCH_KV"] ?? "auto"
        let kvBits: Int? = (kvModeEnv == "auto" || kvModeEnv == "16" || kvModeEnv == "nil") ? nil : Int(kvModeEnv)

        let backend = MLXBackend()
        try await backend.load(modelDirectory: modelDir)
        let hasE3 = await backend.hasEagle3Loaded
        #expect(hasE3 == true)

        let greedyLow = GenerationConfig(
            maxNewTokens: 256, temperature: 0.0, topP: 1.0,
            reasoningEffort: .low, kvBits: kvBits, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: true
        )
        let greedyOff = GenerationConfig(
            maxNewTokens: 128, temperature: 0.0, topP: 1.0,
            reasoningEffort: .off, kvBits: kvBits, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: true
        )
        let stochLow = GenerationConfig(
            maxNewTokens: 256, temperature: 0.6, topP: 0.95,
            reasoningEffort: .low, kvBits: kvBits, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: true
        )

        // Warmup (excluded from metrics)
        _ = try await runCase(
            label: "warmup",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "こんにちは")],
            config: GenerationConfig(maxNewTokens: 24, temperature: 0.0, topP: 1.0, reasoningEffort: .off, kvBits: kvBits, useEagle3: true)
        )

        // 1. Short Math (Greedy, low)
        let rMath = try await runCase(
            label: "short_math_greedy",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
            config: greedyLow
        )
        #expect(rMath.answer.contains("3") && rMath.answer.contains("4"))

        // 2. Short JP Prose (Greedy, off — low acceptance case)
        let rJP = try await runCase(
            label: "short_jp_3lines",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。")],
            config: greedyOff
        )
        #expect(rJP.answer.contains("春"))

        // 3. Python Code (Greedy, low — high acceptance case)
        let rCode = try await runCase(
            label: "code_py_bsearch",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。")],
            config: greedyLow
        )
        #expect(rCode.answer.contains("def binary_search"))

        // 4. Long Context ~722 tokens (Greedy, off)
        let filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
        let long722 = String(repeating: filler, count: 28) + "\n上の文章の主題を1文で要約してください。"
        _ = try await runCase(
            label: "long_722tok",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: long722)],
            config: greedyOff
        )

        // 5. Long Context ~2048 tokens (Greedy, off)
        let long2048 = String(repeating: filler, count: 85) + "\n上の文章の主題を1文で要約してください。"
        _ = try await runCase(
            label: "long_2048tok",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: long2048)],
            config: greedyOff
        )

        // 6. Multi-turn 3-turn Chat (Greedy, low — measures Exp 10 prefix cache reuse!)
        let q1 = "日本の首都はどこですか？1文で簡潔に答えてください。"
        let t1 = try await runCase(
            label: "chat_turn1",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: q1)],
            config: greedyLow
        )
        let q2 = "その都市の代表的な観光地を3つ挙げて、各1行で説明してください。"
        let t2 = try await runCase(
            label: "chat_turn2",
            backend: backend,
            messages: [
                ChatMessagePayload(role: "user", content: q1),
                ChatMessagePayload(role: "assistant", content: t1.answer),
                ChatMessagePayload(role: "user", content: q2),
            ],
            config: greedyLow
        )
        let q3 = "その中から半日で回れるおすすめの順番を1つ提案してください。"
        _ = try await runCase(
            label: "chat_turn3",
            backend: backend,
            messages: [
                ChatMessagePayload(role: "user", content: q1),
                ChatMessagePayload(role: "assistant", content: t1.answer),
                ChatMessagePayload(role: "user", content: q2),
                ChatMessagePayload(role: "assistant", content: t2.answer),
                ChatMessagePayload(role: "user", content: q3),
            ],
            config: greedyLow
        )

        // 7. Stochastic Math (T=0.6, topP=0.95)
        let rStoch = try await runCase(
            label: "short_math_stoch",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
            config: stochLow
        )
        #expect(rStoch.answer.contains("3") && rStoch.answer.contains("4"))

        await backend.unload()
    }

    @Test
    func exp8DraftKSweep() async throws {
        guard ProcessInfo.processInfo.environment["LLMJP_RUN_EXP8"] == "1" else { return }
        guard let modelPath = ProcessInfo.processInfo.environment["LLMJP_TEST_MODEL_DIR"], !modelPath.isEmpty else {
            return
        }
        let backend = MLXBackend()
        try await backend.load(modelDirectory: URL(fileURLWithPath: modelPath, isDirectory: true))

        // Warmup
        _ = try await runCase(
            label: "warmup",
            backend: backend,
            messages: [ChatMessagePayload(role: "user", content: "こんにちは")],
            config: GenerationConfig(maxNewTokens: 24, temperature: 0.0, topP: 1.0, reasoningEffort: .off, kvBits: nil, useEagle3: true)
        )

        let cases: [(String, ReasoningEffort, Int, String)] = [
            ("jp_3lines", .off, 128, "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。"),
            ("math_quad", .low, 256, "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。"),
            ("code_bsearch", .low, 256, "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。"),
            ("unseen_keigo_explain", .low, 256, "「お疲れ様です」と「ご苦労様です」の違いを、ビジネスメールでの使い分け例を2つ交えて簡潔に説明してください。"),
        ]

        let onlyAdaptive = ProcessInfo.processInfo.environment["LLMJP_EXP8_ADAPTIVE_ONLY"] == "1"
        let modes: [(String, Int?, Bool)] = onlyAdaptive
            ? [("K=4", 4, false), ("K=7", 7, false), ("ADAPT47", nil, true)]
            : [
                ("K=2", 2, false),
                ("K=3", 3, false),
                ("K=4", 4, false),
                ("K=5", 5, false),
                ("K=6", 6, false),
                ("K=7", 7, false),
                ("K=8", 8, false),
                ("ADAPT47", nil, true),
            ]

        for (modeName, kVal, isAdaptive) in modes {
            var totalWall = 0.0
            var totalTok = 0
            fputs("\n--- Exp 8 Mode: \(modeName) ---\n", stderr)
            for (cname, eff, maxT, prompt) in cases {
                let cfg = GenerationConfig(
                    maxNewTokens: maxT, temperature: 0.0, topP: 1.0,
                    reasoningEffort: eff, kvBits: nil, useEagle3: true,
                    draftTokens: kVal, adaptiveDraftK: isAdaptive
                )
                let r = try await runCase(
                    label: "\(modeName)_\(cname)",
                    backend: backend,
                    messages: [ChatMessagePayload(role: "user", content: prompt)],
                    config: cfg
                )
                totalWall += r.wallMs
                totalTok += r.metrics.generatedTokens
            }
            let padMode = modeName.padding(toLength: 10, withPad: " ", startingAt: 0)
            fputs(String(format: "[EXP8 SUMMARY] %@ | totalWall=%7.1f ms | totalTok=%d | eff=%.1f t/s\n",
                         padMode, totalWall, totalTok, Double(totalTok) / (totalWall / 1000.0)), stderr)
        }

        await backend.unload()
    }

    @Test
    func exp10PrefixCacheTests() async throws {
        guard ProcessInfo.processInfo.environment["LLMJP_RUN_EXP10"] == "1" else { return }
        guard let modelPath = ProcessInfo.processInfo.environment["LLMJP_TEST_MODEL_DIR"], !modelPath.isEmpty else {
            return
        }
        let backend = MLXBackend()
        try await backend.load(modelDirectory: URL(fileURLWithPath: modelPath, isDirectory: true))

        let filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
        let docContext = String(repeating: filler, count: 28)
        let q1 = docContext + "\n上の文章の主題を1文で要約してください。"
        let q2 = "その要約を英語に翻訳してください。"
        let q3 = "その内容を中学生向けに1文で言い換えてください。"

        let cfgNoReuse = GenerationConfig(
            maxNewTokens: 128, temperature: 0.0, topP: 1.0,
            reasoningEffort: .low, kvBits: nil, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: false
        )
        let cfgReuse = GenerationConfig(
            maxNewTokens: 128, temperature: 0.0, topP: 1.0,
            reasoningEffort: .low, kvBits: nil, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: true
        )

        // Warmup
        _ = try await runCase(label: "warmup", backend: backend, messages: [ChatMessagePayload(role: "user", content: "こんにちは")], config: cfgNoReuse)

        fputs("\n=== Exp 10: WITHOUT Prefix Cache Reuse ===\n", stderr)
        let n1 = try await runCase(label: "no_reuse_turn1", backend: backend, messages: [ChatMessagePayload(role: "user", content: q1)], config: cfgNoReuse)
        let msgs2 = [
            ChatMessagePayload(role: "user", content: q1),
            ChatMessagePayload(role: "assistant", content: n1.answer),
            ChatMessagePayload(role: "user", content: q2),
        ]
        let n2 = try await runCase(label: "no_reuse_turn2", backend: backend, messages: msgs2, config: cfgNoReuse)
        let msgs3 = msgs2 + [
            ChatMessagePayload(role: "assistant", content: n2.answer),
            ChatMessagePayload(role: "user", content: q3),
        ]
        let n3 = try await runCase(label: "no_reuse_turn3", backend: backend, messages: msgs3, config: cfgNoReuse)

        fputs("\n=== Exp 10: WITH Prefix Cache Reuse ===\n", stderr)
        await backend.resetPrefixCache()
        let c1 = try await runCase(label: "reuse_turn1", backend: backend, messages: [ChatMessagePayload(role: "user", content: q1)], config: cfgReuse)
        let c2 = try await runCase(label: "reuse_turn2", backend: backend, messages: msgs2, config: cfgReuse)
        let c3 = try await runCase(label: "reuse_turn3", backend: backend, messages: msgs3, config: cfgReuse)

        #expect(c1.metrics.reusedPromptTokens == 0)
        #expect(c2.metrics.reusedPromptTokens > 650)
        #expect(c3.metrics.reusedPromptTokens > c2.metrics.reusedPromptTokens)
        #expect(c2.metrics.ttftMs < n2.metrics.ttftMs * 0.5)
        #expect(c3.metrics.ttftMs < n3.metrics.ttftMs * 0.5)

        // Edge Case 1: History edit invalidates diverged suffix cleanly
        fputs("\n=== Exp 10: Edge Cases ===\n", stderr)
        let editedQ1 = "17 × 23 の答えを数字だけで教えてください。"
        let eEdit = try await runCase(label: "edge_history_edit", backend: backend, messages: [ChatMessagePayload(role: "user", content: editedQ1)], config: cfgReuse)
        #expect(eEdit.answer.contains("391"))

        // Edge Case 2: Reasoning effort change (low -> off)
        let cfgOffReuse = GenerationConfig(
            maxNewTokens: 64, temperature: 0.0, topP: 1.0,
            reasoningEffort: .off, kvBits: nil, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: true
        )
        let eEffort = try await runCase(label: "edge_effort_off", backend: backend, messages: [ChatMessagePayload(role: "user", content: "日本の首都は？")], config: cfgOffReuse)
        #expect(eEffort.answer.contains("東京"))

        // Edge Case 3: KV mode switch (FP16 -> KV8) discards incompatible cache safely
        let cfgKV8Reuse = GenerationConfig(
            maxNewTokens: 64, temperature: 0.0, topP: 1.0,
            reasoningEffort: .off, kvBits: 8, useEagle3: true,
            adaptiveDraftK: true, reusePrefixCache: true
        )
        let eKV = try await runCase(label: "edge_kv_switch", backend: backend, messages: [ChatMessagePayload(role: "user", content: "日本の首都は？")], config: cfgKV8Reuse)
        #expect(eKV.metrics.reusedPromptTokens == 0)
        #expect(eKV.answer.contains("東京"))

        // Edge Case 4: resetPrefixCache clears cache
        await backend.resetPrefixCache()
        let eReset = try await runCase(label: "edge_after_reset", backend: backend, messages: [ChatMessagePayload(role: "user", content: "日本の首都は？")], config: cfgKV8Reuse)
        #expect(eReset.metrics.reusedPromptTokens == 0)
        #expect(eReset.answer.contains("東京"))

        fputs(String(
            format: "\n[EXP10 SUMMARY] Turn2 TTFT: %.1f ms -> %.1f ms (%.2fx faster, reused %d/%d tok) | Turn3 TTFT: %.1f ms -> %.1f ms (%.2fx faster, reused %d/%d tok) | hashMatch T1=%d T2=%d T3=%d\n",
            n2.metrics.ttftMs, c2.metrics.ttftMs, n2.metrics.ttftMs / max(1.0, c2.metrics.ttftMs), c2.metrics.reusedPromptTokens, c2.metrics.promptTokens,
            n3.metrics.ttftMs, c3.metrics.ttftMs, n3.metrics.ttftMs / max(1.0, c3.metrics.ttftMs), c3.metrics.reusedPromptTokens, c3.metrics.promptTokens,
            n1.hash == c1.hash ? 1 : 0, n2.hash == c2.hash ? 1 : 0, n3.hash == c3.hash ? 1 : 0
        ), stderr)

        await backend.unload()
    }
}

private final class BenchCollector: @unchecked Sendable {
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

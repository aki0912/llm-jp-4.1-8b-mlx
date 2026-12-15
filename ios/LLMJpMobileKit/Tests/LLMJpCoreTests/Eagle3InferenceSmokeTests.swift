import Foundation
import Testing
@testable import LLMJpCore

struct Eagle3InferenceSmokeTests {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // LLMJpCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // LLMJpMobileKit
            .deletingLastPathComponent() // ios
            .deletingLastPathComponent() // repo root
    }

    @Test
    func swiftMLXBackendEagle3EndToEnd() async throws {
        let modelDir: URL
        if let envPath = ProcessInfo.processInfo.environment["LLMJP_TEST_MODEL_DIR"], !envPath.isEmpty {
            modelDir = URL(fileURLWithPath: envPath, isDirectory: true)
        } else {
            modelDir = Self.repoRoot.appendingPathComponent(
                "artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128",
                isDirectory: true
            )
        }
        guard FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("eagle3/eagle3_config.json").path) else {
            return // Skip cleanly when local weights are not downloaded (e.g., OSS CI)
        }

        let backend = MLXBackend()
        fputs("[TEST] Loading model from \(modelDir.path)...\n", stderr)
        try await backend.load(modelDirectory: modelDir) { msg in
            fputs("[TEST load] \(msg)\n", stderr)
        }
        let hasEagle3 = await backend.hasEagle3Loaded
        fputs("[TEST] Loaded! hasEagle3=\(hasEagle3)\n", stderr)
        #expect(hasEagle3 == true)

        // 1. Greedy (temp=0) with EAGLE-3 + 8-bit KV (warmup + exact 391 check)
        fputs("[TEST] Running Greedy EAGLE-3 (warmup)...\n", stderr)
        let greedyCfg = GenerationConfig(
            maxNewTokens: 256,
            temperature: 0.0,
            topP: 1.0,
            reasoningEffort: .low,
            kvBits: 8,
            useEagle3: true
        )
        let collector1 = TokenCollector()
        let mGreedy = try await backend.generate(
            messages: [ChatMessagePayload(role: "user", content: "17 × 23 を計算して、最終的な数値のみ答えてください。")],
            config: greedyCfg,
            onProgress: { msg in fputs("[TEST greedy] \(msg)\n", stderr) }
        ) { event, _ in
            if case .delta(let ch, let text) = event {
                collector1.append(channel: ch, text: text)
            }
        }
        let res1 = collector1.snapshot()
        fputs(String(
            format: "[Swift EAGLE-3 Greedy (cold)] %.1f tok/s | TTFT %.0f ms | gen=%d | think=%d | RAM %.0f MB | ans=%@\n",
            mGreedy.decodeTokensPerSecond, mGreedy.ttftMs, mGreedy.generatedTokens,
            mGreedy.thinkingTokens, mGreedy.memoryFootprintMB, res1.answer
        ), stderr)
        #expect(res1.answer.contains("391"))

        // 1b. Warmed-up Greedy EAGLE-3 on quadratic equation (apples-to-apples vs Standard KV8)
        let collector1b = TokenCollector()
        let mGreedyWarm = try await backend.generate(
            messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
            config: greedyCfg
        ) { event, _ in
            if case .delta(let ch, let text) = event {
                collector1b.append(channel: ch, text: text)
            }
        }
        let res1b = collector1b.snapshot()
        fputs(String(
            format: "[Swift EAGLE-3 Greedy KV8 (warm)] %.1f tok/s | TTFT %.0f ms | gen=%d | acc=%.1f%% (%.2f/step) | RAM %.0f MB\n",
            mGreedyWarm.decodeTokensPerSecond, mGreedyWarm.ttftMs, mGreedyWarm.generatedTokens,
            mGreedyWarm.eagle3AcceptRate * 100.0, mGreedyWarm.eagle3TokensPerStep, mGreedyWarm.memoryFootprintMB
        ), stderr)
        #expect(res1b.answer.contains("3") && res1b.answer.contains("4"))

        // 1c. Warmed-up Greedy EAGLE-3 with FP16 KV (MLXFast Flash Attention)
        let greedyKV16Cfg = GenerationConfig(
            maxNewTokens: 256,
            temperature: 0.0,
            topP: 1.0,
            reasoningEffort: .low,
            kvBits: nil,
            useEagle3: true
        )
        let collector1c = TokenCollector()
        let mGreedyKV16 = try await backend.generate(
            messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
            config: greedyKV16Cfg
        ) { event, _ in
            if case .delta(let ch, let text) = event {
                collector1c.append(channel: ch, text: text)
            }
        }
        let res1c = collector1c.snapshot()
        fputs(String(
            format: "[Swift EAGLE-3 Greedy KV16 (warm)] %.1f tok/s | TTFT %.0f ms | gen=%d | acc=%.1f%% (%.2f/step) | RAM %.0f MB\n",
            mGreedyKV16.decodeTokensPerSecond, mGreedyKV16.ttftMs, mGreedyKV16.generatedTokens,
            mGreedyKV16.eagle3AcceptRate * 100.0, mGreedyKV16.eagle3TokensPerStep, mGreedyKV16.memoryFootprintMB
        ), stderr)
        #expect(res1c.answer.contains("3") && res1c.answer.contains("4"))

        // 2. Stochastic (temp=0.6, topP=0.95) lossless rejection sampling with EAGLE-3 + 8-bit KV
        fputs("[TEST] Running Stochastic EAGLE-3...\n", stderr)
        let stochCfg = GenerationConfig(
            maxNewTokens: 320,
            temperature: 0.6,
            topP: 0.95,
            reasoningEffort: .low,
            kvBits: 8,
            useEagle3: true
        )
        let collector2 = TokenCollector()
        let mStoch = try await backend.generate(
            messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
            config: stochCfg,
            onProgress: { msg in fputs("[TEST stoch] \(msg)\n", stderr) }
        ) { event, _ in
            if case .delta(let ch, let text) = event {
                collector2.append(channel: ch, text: text)
            }
        }
        let res2 = collector2.snapshot()
        fputs(String(
            format: "[Swift EAGLE-3 Stochastic] %.1f tok/s | TTFT %.0f ms | gen=%d | think=%d | RAM %.0f MB | ans=%@\n",
            mStoch.decodeTokensPerSecond, mStoch.ttftMs, mStoch.generatedTokens,
            mStoch.thinkingTokens, mStoch.memoryFootprintMB, res2.answer.prefix(120).description
        ), stderr)
        #expect(res2.answer.contains("3") && res2.answer.contains("4"))

        // 3. Baseline comparison (useEagle3 = false, 8-bit KV)
        fputs("[TEST] Running Standard KV8 baseline...\n", stderr)
        let baseCfg = GenerationConfig(
            maxNewTokens: 256,
            temperature: 0.0,
            topP: 1.0,
            reasoningEffort: .low,
            kvBits: 8,
            useEagle3: false
        )
        let collector3 = TokenCollector()
        let mBase = try await backend.generate(
            messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
            config: baseCfg,
            onProgress: { msg in fputs("[TEST base] \(msg)\n", stderr) }
        ) { event, _ in
            if case .delta(let ch, let text) = event {
                collector3.append(channel: ch, text: text)
            }
        }
        let res3 = collector3.snapshot()
        fputs(String(
            format: "[Swift Standard KV8] %.1f tok/s | TTFT %.0f ms | gen=%d | RAM %.0f MB\n",
            mBase.decodeTokensPerSecond, mBase.ttftMs, mBase.generatedTokens, mBase.memoryFootprintMB
        ), stderr)
        #expect(res3.answer.contains("3") && res3.answer.contains("4"))

        await backend.unload()
    }
}

private final class TokenCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var thinking = ""
    private var answer = ""

    func append(channel: StreamChannelKind, text: String) {
        lock.lock()
        defer { lock.unlock() }
        if channel == .analysis {
            thinking.append(text)
        } else {
            answer.append(text)
        }
    }

    func snapshot() -> (thinking: String, answer: String) {
        lock.lock()
        defer { lock.unlock() }
        return (thinking, answer)
    }
}

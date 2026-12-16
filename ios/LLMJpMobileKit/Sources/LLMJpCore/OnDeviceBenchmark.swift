import Foundation

/// Standardized on-device benchmark runner for iOS & macOS (`--benchmark` CLI mode).
public enum OnDeviceBenchmarkRunner {
    private static func fnv1a64(_ text: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for b in text.utf8 {
            hash ^= UInt64(b)
            hash = hash &* 0x100000001b3
        }
        return String(format: "%016llx", hash)
    }

    private final class Collector: @unchecked Sendable {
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

    private static func log(_ line: String, into buffer: inout String) {
        buffer.append(line)
        buffer.append("\n")
        fputs(line + "\n", stdout)
        fflush(stdout)
    }

    private static func runCase(
        label: String,
        backend: MLXBackend,
        messages: [ChatMessagePayload],
        config: GenerationConfig,
        logBuf: inout String
    ) async throws -> (metrics: InferenceMetrics, wallMs: Double, hash: String, answer: String) {
        let collector = Collector()
        let t0 = CFAbsoluteTimeGetCurrent()
        let m = try await backend.generate(messages: messages, config: config) { event, _ in
            if case .delta(let ch, let text) = event {
                collector.append(ch: ch, text: text)
            }
        }
        let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let snap = collector.snapshot()
        let hash = fnv1a64(snap.thinking + "\n---\n" + snap.answer)
        let padLabel = label.padding(toLength: max(22, label.count), withPad: " ", startingAt: 0)
        let availStr = MemoryMonitor.availableMemoryMB().map { String(format: "%.0f", $0) } ?? "n/a"
        let line = String(
            format: "[IPHONE_BENCH] %@ | pTok=%4d (re=%4d) gen=%3d | TTFT=%6.1f ms | Wall=%6.1f ms | %5.1f t/s | acc=%4.1f%% (%.2f/st) | RAM=%5.0f MB (avail=%@ MB) | hash=%@",
            padLabel,
            m.promptTokens, m.reusedPromptTokens, m.generatedTokens, m.ttftMs, wallMs,
            m.decodeTokensPerSecond, m.eagle3AcceptRate * 100.0, m.eagle3TokensPerStep,
            m.memoryFootprintMB, availStr, hash
        )
        log(line, into: &logBuf)
        return (m, wallMs, hash, snap.answer)
    }

    /// Discovers the best MLX+EAGLE-3 model in `Documents/` and runs the full standardized benchmark suite.
    public static func runInDocuments() async {
        var out = ""
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            log("[IPHONE_BENCH] ERROR: Documents directory not found", into: &out)
            return
        }

        let fm = FileManager.default
        let entries = (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? []
        let modelURL = entries.first {
            fm.fileExists(atPath: $0.appendingPathComponent("eagle3/eagle3_config.json").path)
        } ?? entries.first {
            fm.fileExists(atPath: $0.appendingPathComponent("config.json").path)
        }

        guard let modelURL else {
            log("[IPHONE_BENCH] ERROR: No MLX model directory found in \(docs.path)", into: &out)
            return
        }

        let physGB = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
        let availStart = MemoryMonitor.availableMemoryMB().map { String(format: "%.0f MB", $0) } ?? "n/a"
        log("[IPHONE_BENCH] === START === model=\(modelURL.lastPathComponent) | physicalRAM=\(String(format: "%.2f", physGB)) GB | availStart=\(availStart)", into: &out)

        let backend = MLXBackend()
        do {
            let tLoad0 = CFAbsoluteTimeGetCurrent()
            try await backend.load(modelDirectory: modelURL)
            let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
            let hasE3 = await backend.hasEagle3Loaded
            let ramAfterLoad = MemoryMonitor.currentFootprintMB()
            let availAfterLoad = MemoryMonitor.availableMemoryMB().map { String(format: "%.0f MB", $0) } ?? "n/a"
            log(String(
                format: "[IPHONE_BENCH] LOADED | time=%.0f ms | eagle3=%@ | RAM=%.0f MB | avail=%@",
                loadMs, hasE3 ? "YES" : "NO", ramAfterLoad, availAfterLoad
            ), into: &out)

            // Warmup Metal shaders
            _ = try await runCase(
                label: "warmup",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "こんにちは")],
                config: GenerationConfig(maxNewTokens: 16, temperature: 0.0, topP: 1.0, reasoningEffort: .off),
                logBuf: &out
            )

            // 0. Baseline without EAGLE-3 (standard single-token KV8)
            await backend.resetPrefixCache()
            _ = try await runCase(
                label: "baseline_no_e3_kv8",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
                config: GenerationConfig(maxNewTokens: 128, temperature: 0.0, topP: 1.0, reasoningEffort: .low, kvBits: 8, useEagle3: false),
                logBuf: &out
            )

            // 1. Cold Turn-1 vs Pre-warmed Turn-1
            let qTurn1 = "日本の首都はどこですか？1文で簡潔に答えてください。"
            let greedyLow = GenerationConfig(maxNewTokens: 256, temperature: 0.0, topP: 1.0, reasoningEffort: .low)
            let greedyOff = GenerationConfig(maxNewTokens: 128, temperature: 0.0, topP: 1.0, reasoningEffort: .off)
            let stochLow = GenerationConfig(maxNewTokens: 256, temperature: 0.6, topP: 0.95, reasoningEffort: .low)

            await backend.resetPrefixCache()
            let coldT1 = try await runCase(
                label: "cold_turn1",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: qTurn1)],
                config: greedyLow,
                logBuf: &out
            )
            await backend.resetPrefixCache()
            let pw0 = CFAbsoluteTimeGetCurrent()
            try await backend.prewarmSystemPrompt(reasoning: .low)
            let pwMs = (CFAbsoluteTimeGetCurrent() - pw0) * 1000.0
            let warmT1 = try await runCase(
                label: "prewarm_turn1",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: qTurn1)],
                config: greedyLow,
                logBuf: &out
            )
            log(String(
                format: "[IPHONE_BENCH] PREWARM | prewarm=%.1f ms | TTFT %.1f -> %.1f ms (%.2fx) | hashMatch=%d",
                pwMs, coldT1.metrics.ttftMs, warmT1.metrics.ttftMs,
                coldT1.metrics.ttftMs / max(1.0, warmT1.metrics.ttftMs),
                coldT1.hash == warmT1.hash ? 1 : 0
            ), into: &out)

            // 2. Core suite (Exp 6-16 adopted stack)
            _ = try await runCase(
                label: "short_math_greedy",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
                config: greedyLow,
                logBuf: &out
            )
            _ = try await runCase(
                label: "short_jp_3lines",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。")],
                config: greedyOff,
                logBuf: &out
            )
            _ = try await runCase(
                label: "code_py_bsearch",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。")],
                config: greedyLow,
                logBuf: &out
            )

            // 3. Linear-only comparison (Tree off) on JP prose & Python code
            let greedyOffNoTree = GenerationConfig(maxNewTokens: 128, temperature: 0.0, topP: 1.0, reasoningEffort: .off, useTreeAttention: false)
            let greedyLowNoTree = GenerationConfig(maxNewTokens: 256, temperature: 0.0, topP: 1.0, reasoningEffort: .low, useTreeAttention: false)
            _ = try await runCase(
                label: "notree_jp_3lines",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。")],
                config: greedyOffNoTree,
                logBuf: &out
            )
            _ = try await runCase(
                label: "notree_code_py",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。")],
                config: greedyLowNoTree,
                logBuf: &out
            )

            // 4. Long context (~722 tok & ~2048 tok) + multi-turn prefix reuse
            let filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
            let doc722 = String(repeating: filler, count: 28) + "\n上の文章の主題を1文で要約してください。"
            let l1 = try await runCase(
                label: "long_722tok_t1",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: doc722)],
                config: greedyOff,
                logBuf: &out
            )
            _ = try await runCase(
                label: "long_722tok_t2_reuse",
                backend: backend,
                messages: [
                    ChatMessagePayload(role: "user", content: doc722),
                    ChatMessagePayload(role: "assistant", content: l1.answer),
                    ChatMessagePayload(role: "user", content: "その要約を英語に翻訳してください。"),
                ],
                config: greedyOff,
                logBuf: &out
            )
            let long2048 = String(repeating: filler, count: 85) + "\n上の文章の主題を1文で要約してください。"
            _ = try await runCase(
                label: "long_2048tok",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: long2048)],
                config: greedyOff,
                logBuf: &out
            )

            // 5. Stochastic default chat mode (T=0.6, topP=0.95)
            _ = try await runCase(
                label: "short_math_stoch",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。")],
                config: stochLow,
                logBuf: &out
            )
            _ = try await runCase(
                label: "code_py_stoch",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。")],
                config: stochLow,
                logBuf: &out
            )

            await backend.unload()
            log("[IPHONE_BENCH] === DONE ===", into: &out)
        } catch {
            log("[IPHONE_BENCH] ERROR: \(error.localizedDescription)", into: &out)
        }

        let logURL = docs.appendingPathComponent("iphone_benchmark_latest.txt")
        try? out.write(to: logURL, atomically: true, encoding: .utf8)
    }

    /// Exp 18: Sweeps iPhone-specific K (3..10), Tree topologies (T8 / T16 / Hybrid), and Metal cacheLimit.
    public static func runIphoneTuneSweep() async {
        var out = ""
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            log("[IPHONE_TUNE] ERROR: Documents directory not found", into: &out)
            return
        }
        let fm = FileManager.default
        let entries = (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? []
        guard let modelURL = entries.first(where: { fm.fileExists(atPath: $0.appendingPathComponent("eagle3/eagle3_config.json").path) }) else {
            log("[IPHONE_TUNE] ERROR: No EAGLE-3 model found in \(docs.path)", into: &out)
            return
        }

        log("[IPHONE_TUNE] === START === model=\(modelURL.lastPathComponent)", into: &out)
        let backend = MLXBackend()
        do {
            try await backend.load(modelDirectory: modelURL)
            // Warmup
            unsetenv("LLMJP_EAGLE3_TREE")
            unsetenv("LLMJP_EAGLE3_K")
            _ = try await runCase(
                label: "warmup",
                backend: backend,
                messages: [ChatMessagePayload(role: "user", content: "こんにちは")],
                config: GenerationConfig(maxNewTokens: 16, temperature: 0.0, topP: 1.0, reasoningEffort: .off),
                logBuf: &out
            )

            let cases: [(String, ReasoningEffort, Int, String)] = [
                ("jp_3lines", .off, 128, "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。"),
                ("math_quad", .low, 256, "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。"),
                ("code_bsearch", .low, 256, "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。"),
                ("unseen_keigo", .low, 256, "「お疲れ様です」と「ご苦労様です」の違いを、ビジネスメールでの使い分け例を2つ交えて簡潔に説明してください。"),
            ]

            // Part A: Linear K sweep (K = 3..10) to locate iPhone GPU tile boundary
            log("\n[IPHONE_TUNE] --- Part A: Linear K Sweep (K=3..10) ---", into: &out)
            setenv("LLMJP_EAGLE3_TREE", "off", 1)
            for k in [3, 4, 5, 6, 7, 8, 9, 10] {
                var totalWall = 0.0
                var totalTok = 0
                for (cname, eff, maxT, prompt) in cases {
                    let cfg = GenerationConfig(
                        maxNewTokens: maxT, temperature: 0.0, topP: 1.0,
                        reasoningEffort: eff, kvBits: nil, useEagle3: true,
                        draftTokens: k, adaptiveDraftK: false, useTreeAttention: false,
                        reusePrefixCache: true
                    )
                    let r = try await runCase(
                        label: "K\(k)_\(cname)",
                        backend: backend,
                        messages: [ChatMessagePayload(role: "user", content: prompt)],
                        config: cfg,
                        logBuf: &out
                    )
                    totalWall += r.wallMs
                    totalTok += r.metrics.generatedTokens
                }
                log(String(
                    format: "[TUNE_SUMMARY] Linear K=%2d | totalWall=%7.1f ms | tok=%d | eff=%5.1f t/s",
                    k, totalWall, totalTok, Double(totalTok) / (totalWall / 1000.0)
                ), into: &out)
            }

            // Part B: Tree & Hybrid sweep on iPhone GPU
            log("\n[IPHONE_TUNE] --- Part B: Tree & Hybrid Sweep ---", into: &out)
            let treeModes: [(String, String?)] = [
                ("ADAPT47", "off"),
                ("T8_331", "t8_331"),
                ("T8_3211", "t8_3211"),
                ("T16", "t16"),
                ("HYB_T8_3211", "hybrid_t8_3211"),
                ("HYB_T8_331", "hybrid_t8_331"),
                ("HYB_T16", "hybrid_t16"),
            ]
            for (mName, envVal) in treeModes {
                if let envVal { setenv("LLMJP_EAGLE3_TREE", envVal, 1) } else { unsetenv("LLMJP_EAGLE3_TREE") }
                var totalWall = 0.0
                var totalTok = 0
                for (cname, eff, maxT, prompt) in cases {
                    let cfg = GenerationConfig(
                        maxNewTokens: maxT, temperature: 0.0, topP: 1.0,
                        reasoningEffort: eff, kvBits: nil, useEagle3: true,
                        adaptiveDraftK: true, useTreeAttention: envVal != "off",
                        reusePrefixCache: true
                    )
                    let r = try await runCase(
                        label: "\(mName)_\(cname)",
                        backend: backend,
                        messages: [ChatMessagePayload(role: "user", content: prompt)],
                        config: cfg,
                        logBuf: &out
                    )
                    totalWall += r.wallMs
                    totalTok += r.metrics.generatedTokens
                }
                let padM = mName.padding(toLength: 11, withPad: " ", startingAt: 0)
                log(String(
                    format: "[TUNE_SUMMARY] Mode %@ | totalWall=%7.1f ms | tok=%d | eff=%5.1f t/s",
                    padM, totalWall, totalTok, Double(totalTok) / (totalWall / 1000.0)
                ), into: &out)
            }
            unsetenv("LLMJP_EAGLE3_TREE")

            // Part C: Metal cacheLimit sweep (128 / 256 / 512 MB)
            log("\n[IPHONE_TUNE] --- Part C: Metal cacheLimit Sweep ---", into: &out)
            for limitMB in [128, 256, 512] {
                await backend.setMetalCacheLimitMB(limitMB)
                let cfg = GenerationConfig(maxNewTokens: 256, temperature: 0.0, topP: 1.0, reasoningEffort: .low)
                _ = try await runCase(
                    label: "cache\(limitMB)_code",
                    backend: backend,
                    messages: [ChatMessagePayload(role: "user", content: cases[2].3)],
                    config: cfg,
                    logBuf: &out
                )
            }
            await backend.setMetalCacheLimitMB(256)

            await backend.unload()
            log("[IPHONE_TUNE] === DONE ===", into: &out)
        } catch {
            log("[IPHONE_TUNE] ERROR: \(error.localizedDescription)", into: &out)
        }
        let logURL = docs.appendingPathComponent("iphone_tune_latest.txt")
        try? out.write(to: logURL, atomically: true, encoding: .utf8)
    }
}

extension OnDeviceBenchmarkRunner {
    /// --duo=20,21,22,23,quality. Each run uses the installed target and isolated draft bundles.
    public static func runDuo(_ selection: String) async {
        let fm = FileManager.default
        let model = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128")
        let drafts = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("duo-exp21-3172")
        let backend = MLXBackend()
        var out = ""
        let suites = selection.split(separator: ",").map(String.init)
        do {
            try await backend.load(modelDirectory: model)
            guard await backend.hasEagle3Loaded else { throw MLXBackendError.modelNotLoaded }
            try await backend.prewarmSystemPrompt()
            _ = try await runCase(label: "warm", backend: backend,
                messages: [.init(role: "user", content: "こんにちは")],
                config: .init(maxNewTokens: 16, temperature: 0, reasoningEffort: .off), logBuf: &out)
            let short = DuoAccuracy.cases.filter { ["ja_3lines", "math_quad", "code_py_bsearch"].contains($0.id) }
            for suite in suites {
                log("[DUO] start \(suite)", into: &out)
                switch suite {
                case "20", "21":
                    let modes = suite == "20" ? ["baseline", "short", "single", "timed"] : ["base", "a", "b", "c", "d"]
                    for round in 0..<2 {
                        for mode in (round == 0 ? modes : Array(modes.reversed())) {
                            if suite == "21" {
                                let dir = mode == "base" ? model.appendingPathComponent("eagle3") : drafts.appendingPathComponent(mode)
                                try await backend.loadBenchmarkDraft(dir)
                            }
                            await backend.resetPrefixCache()
                            try await backend.prewarmSystemPrompt()
                            var settings = DuoTuning.baseline
                            if let policy = DuoTuning.Draft(rawValue: mode) { settings.draft = policy }
                            for task in short {
                                try await duoCase(backend, "\(suite)-\(round)-\(mode)", task, settings,
                                    stochastic: suite == "20", logBuf: &out)
                            }
                        }
                    }
                case "qa", "chat":
                    try await duoQA(backend, suite: suite, logBuf: &out)
                case "22", "23", "confirm", "prefill":
                    try await duoLong(backend, suite: suite, logBuf: &out)
                case "quality", "final", "a", "b", "c", "d":
                    let alt = ["a","b","c","d"].contains(suite)
                    if alt { try await backend.loadBenchmarkDraft(drafts.appendingPathComponent(suite)) }
                    await backend.resetPrefixCache()
                    try await backend.prewarmSystemPrompt()
                    for task in DuoAccuracy.cases {
                        try await duoCase(backend, suite, task, suite == "final" ? .production : .baseline,
                                          stochastic: false, logBuf: &out)
                    }
                    if alt { try await backend.loadBenchmarkDraft(model.appendingPathComponent("eagle3")) }
                default: throw CocoaError(.fileReadUnknown)
                }
                log("[DUO] done \(suite)", into: &out)
            }
        } catch {
            log("[DUO] error \(error)", into: &out)
        }
        await backend.unload()
    }

    private static func duoCase(_ backend: MLXBackend, _ variant: String, _ task: DuoAccuracy.Case,
                                _ tuning: DuoTuning, stochastic: Bool, logBuf: inout String) async throws {
        var cfg = GenerationConfig(maxNewTokens: task.limit, temperature: stochastic ? 0.6 : 0,
                                   topP: stochastic ? 0.95 : 1, reasoningEffort: task.effort)
        cfg.tuning = tuning
        let r = try await runCase(label: task.id, backend: backend,
            messages: [.init(role: "user", content: task.prompt)], config: cfg, logBuf: &logBuf)
        let ok = DuoAccuracy.passes(task.id, answer: r.answer) && r.metrics.generatedTokens < task.limit
        log("[DUO] \(variant) \(task.id) ok=\(ok ? 1 : 0) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)", into: &logBuf)
        if task.id.hasPrefix("code_") || !ok {
            log("[DUO_ANSWER] " + Data(r.answer.utf8).base64EncodedString(), into: &logBuf)
        }
    }

    private static func duoLong(_ backend: MLXBackend, suite: String, logBuf: inout String) async throws {
        let filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
        let chunks = suite == "23" || suite == "prefill"
        let modes: [String]
        switch suite {
        case "23": modes = ["512", "256", "384", "768", "1024"]
        case "22": modes = ["base", "3072", "4096", "convert"]
        case "prefill": modes = ["512", "768"]
        default: modes = ["base", "production"]
        }
        for round in 0..<2 {
            for mode in (round == 0 ? modes : Array(modes.reversed())) {
                var cfg = GenerationConfig(maxNewTokens: 64, temperature: 0, topP: 1, reasoningEffort: .off)
                cfg.tuning = mode == "production" ? .production : .baseline
                if chunks, let size = Int(mode) { cfg.tuning.chunk = size }
                else if let limit = Int(mode) { cfg.tuning.kvLimit = limit }
                if mode == "convert" { cfg.tuning.convertPrefix = true }
                let label = "\(suite)-\(round)-\(mode)"
                if chunks {
                    for n in [28, 85, 150] {
                        await backend.resetPrefixCache()
                        let prompt = String(repeating: filler, count: n) + "\n上の文章の主題を1文で要約してください。"
                        _ = try await runCase(label: "\(label)-\(n)", backend: backend,
                            messages: [.init(role: "user", content: prompt)], config: cfg, logBuf: &logBuf)
                        log("[DUO] thermal=\(ProcessInfo.processInfo.thermalState.rawValue)", into: &logBuf)
                    }
                } else {
                    await backend.resetPrefixCache()
                    let prompt = "受付番号は7319です。\n" + String(repeating: filler, count: 83)
                        + "\n受付番号を数字だけで答えてください。"
                    var messages = [ChatMessagePayload(role: "user", content: prompt)]
                    let turns = suite == "confirm" ? [0, 8, 45, 45] : [0, 8, 45]
                    for (index, n) in turns.enumerated() {
                        if index > 0 {
                            messages.append(.init(role: "user", content: String(repeating: filler, count: n)
                                + "\n最初に示した受付番号を数字だけで答えてください。"))
                        }
                        let r = try await runCase(label: "\(label)-\(index)", backend: backend,
                            messages: messages, config: cfg, logBuf: &logBuf)
                        let ok = r.answer.trimmingCharacters(in: .whitespacesAndNewlines) == "7319"
                        log("[DUO] recall=\(ok ? 1 : 0) kv=\(r.metrics.effectiveKVWidth) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)", into: &logBuf)
                        messages.append(.init(role: "assistant", content: r.answer))
                    }
                }
            }
        }
    }

    /// Distinct facts near the front, middle and end of a longer, multi-turn prompt.
    private static func duoQA(_ backend: MLXBackend, suite: String, logBuf: inout String) async throws {
        let filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
        let block = String(repeating: filler, count: 40)
        let document = "北館の受付番号は3158です。\n" + block + "\n南館の受付番号は6274です。\n"
            + block + "\n西館の受付番号は2496です。\n西館の受付番号を数字だけで答えてください。"
        let follow = String(repeating: filler, count: 12)
        let turns = [(document, "2496"), (follow + "\n北館の受付番号を数字だけで答えてください。", "3158"),
                     ("南館の受付番号を数字だけで答えてください。", "6274"),
                     ("各館の受付番号を北館、南館、西館の順に半角カンマ区切りで、数字とカンマだけで出力してください。", "3158,6274,2496")]
        let chat = suite == "chat"
        for mode in (chat ? ["base", "production"] : ["base", "production", "fresh"]) {
            await backend.resetPrefixCache()
            var messages: [ChatMessagePayload] = []
            var cfg = chat ? GenerationConfig() :
                GenerationConfig(maxNewTokens: 1024, temperature: 0, topP: 1,
                                 reasoningEffort: .off, reusePrefixCache: mode != "fresh")
            cfg.tuning = mode == "production" ? .production : .baseline
            for (i, turn) in turns.enumerated() {
                messages.append(.init(role: "user", content: turn.0))
                let result = try await runCase(label: "\(suite)-0-\(mode)-\(i)", backend: backend,
                    messages: messages, config: cfg, logBuf: &logBuf)
                let answer = result.answer.filter { !$0.isWhitespace }
                log("[DUO] recall=\(answer == turn.1 ? 1 : 0) kv=\(result.metrics.effectiveKVWidth) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)", into: &logBuf)
                // Chat uses the app's answer-only history. Greedy QA keeps follow-up prompts fixed.
                messages.append(.init(role: "assistant", content: chat ? result.answer : turn.1))
            }
        }
    }
}

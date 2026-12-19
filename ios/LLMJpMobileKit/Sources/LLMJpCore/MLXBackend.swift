import Foundation

#if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
#endif

public enum MLXBackendError: Error, LocalizedError {
    case mlxNotLinked
    case modelNotLoaded

    public var errorDescription: String? {
        switch self {
        case .mlxNotLinked:
            return "MLX Swift is not linked in this build. Enable ml-explore/mlx-swift-lm in Package.swift."
        case .modelNotLoaded:
            return "MLX model is not loaded."
        }
    }
}

/// MLX (Metal GPU) inference backend.
///
/// Supports:
/// 1. Custom `EagleLlamaTargetModel` with 8-bit quantized KV cache (`QuantizedKVCache`) and
///    bundled lossless 4-bit **EAGLE-3 speculative decoding** (`eagle3/eagle3_config.json` +
///    `eagle3/weights.safetensors`) for ~2.5–3.0× decode speedup at zero accuracy loss.
/// 2. Automatic fallback to standard single-token Llama decoding (still with 8-bit KV cache)
///    when `eagle3/` is absent or `config.useEagle3 == false`.
/// 3. Generic `LLMTypeRegistry` fallback for non-Llama architectures.
/// 4. 100% Rust `LlmjpTokenizer` + `HarmonyStreamParser` driving prompt formatting & streaming.
public actor MLXBackend: LLMBackend {
    public nonisolated let kind: InferenceBackendKind = .mlx

    private var tokenizer: LlmjpTokenizer?
    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
    private struct PrefixCacheState {
        var targetTokenIDs: [UInt32]
        var kvBits: Int?
        var targetCaches: [KVCache]
        var draftCache: KVCacheSimple?
    }

    private var eagleTarget: EagleLlamaTargetModel?
    private var eagleDraft: Eagle3DraftModel?
    private var fallbackModel: (any LanguageModel)?
    private var prefixCache: PrefixCacheState?
    #endif

    public init() {}

    public var isLoaded: Bool {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        return tokenizer != nil && (eagleTarget != nil || fallbackModel != nil)
        #else
        return false
        #endif
    }

    public var hasEagle3Loaded: Bool {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        return eagleDraft != nil
        #else
        return false
        #endif
    }

    public func load(
        modelDirectory: URL,
        onProgress: (@Sendable (String) -> Void)?
    ) async throws {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        onProgress?("MLX モデル読込中...")
        // Limit Metal cache to prevent Jetsam pressure on 12GB iPhone; scale to system RAM on macOS.
        #if os(macOS)
        let defaultCacheLimitMB = MacTuning.current.metalCacheLimitMB
        #else
        let defaultCacheLimitMB = 256
        #endif
        let cacheLimitMB = ProcessInfo.processInfo.environment["LLMJP_CACHE_LIMIT_MB"].flatMap { Int($0) } ?? defaultCacheLimitMB
        Memory.cacheLimit = max(32, cacheLimitMB) * 1024 * 1024

        let tokURL = modelDirectory.appendingPathComponent("tokenizer.json")
        let tokenizer = try LlmjpTokenizer(tokenizerJSONURL: tokURL)

        let configURL = modelDirectory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)

        if baseConfig.modelType == "llama" {
            let llamaCfg = try JSONDecoder().decode(EagleLlamaConfig.self, from: configData)
            let target = EagleLlamaTargetModel(llamaCfg)
            try target.loadTopLevelWeights(
                modelDirectory: modelDirectory,
                perLayerQuantization: baseConfig.perLayerQuantization
            )

            var loadedDraft: Eagle3DraftModel? = nil
            let eagleDir = modelDirectory.appendingPathComponent("eagle3", isDirectory: true)
            let eagleCfgPath = eagleDir.appendingPathComponent("eagle3_config.json").path
            if FileManager.default.fileExists(atPath: eagleCfgPath) {
                onProgress?("EAGLE-3 ドラフト読込中...")
                loadedDraft = try Eagle3DraftModel(bundleDirectory: eagleDir)
            }

            self.tokenizer = tokenizer
            self.eagleTarget = target
            self.eagleDraft = loadedDraft
            self.fallbackModel = nil
            self.prefixCache = nil
        } else {
            let loadedModel = try await LLMTypeRegistry.shared.createModel(
                configuration: configData,
                modelType: baseConfig.modelType
            )
            try await loadWeights(
                modelDirectory: modelDirectory,
                model: loadedModel,
                perLayerQuantization: baseConfig.perLayerQuantization
            )
            self.tokenizer = tokenizer
            self.eagleTarget = nil
            self.eagleDraft = nil
            self.fallbackModel = loadedModel
            self.prefixCache = nil
        }
        #else
        throw MLXBackendError.mlxNotLinked
        #endif
    }

    // Load only the alternate draft. Never write to the installed model.
    func loadBenchmarkDraft(_ url: URL) throws {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        guard let target = eagleTarget else { throw MLXBackendError.modelNotLoaded }
        prefixCache = nil
        eagleDraft = nil
        Memory.clearCache()
        let draft = try Eagle3DraftModel(bundleDirectory: url)
        guard draft.config.targetVocabSize == target.config.vocabSize,
              draft.config.hiddenSize == target.config.hiddenSize,
              draft.draftToTarget.count == draft.config.draftVocabSize,
              draft.draftToTarget.allSatisfy({ Int($0) < target.config.vocabSize }) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        eagleDraft = draft
        #else
        throw MLXBackendError.mlxNotLinked
        #endif
    }

    public func unload() async {
        tokenizer = nil
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        eagleTarget = nil
        eagleDraft = nil
        fallbackModel = nil
        prefixCache = nil
        Memory.clearCache()
        #endif
    }

    /// Updates Metal allocator cache limit at runtime (for device tuning experiments).
    public func setMetalCacheLimitMB(_ megabytes: Int) {
        #if canImport(MLX)
        Memory.cacheLimit = max(32, megabytes) * 1024 * 1024
        Memory.clearCache()
        #endif
    }

    /// Clears the multi-turn conversation prefix KV cache (e.g., when starting a new chat).
    public func resetPrefixCache() async {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        prefixCache = nil
        Memory.clearCache()
        #endif
    }

    /// Pre-warms the Harmony system (+ optional developer) prompt into the prefix KV cache
    /// so even Turn 1 achieves sub-100 ms TTFT. Covers both `.low` and `.off` reasoning modes.
    public func prewarmSystemPrompt(
        reasoning: ReasoningEffort = .low,
        systemPrompt: String? = nil,
        kvBits: Int? = nil,
        tools: [ToolDefinitionPayload] = []
    ) async throws {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        guard let tokenizer, let target = eagleTarget else { return }
        var msgs: [ChatMessagePayload] = []
        if let systemPrompt, !systemPrompt.isEmpty {
            msgs.append(ChatMessagePayload(role: "system", content: systemPrompt))
        }
        let opts = ChatFormatOptionsPayload(reasoningEffort: reasoning, addGenerationPrompt: false, tools: tools)
        let prefixText = try tokenizer.formatChat(messages: msgs, options: opts)
        let prefixIDs = tokenizer.encode(prefixText, addSpecialTokens: false)
        guard prefixIDs.count >= 4 else { return }

        let effectiveKVBits = resolveEffectiveKVBits(requested: kvBits, promptLength: prefixIDs.count)
        let targetCaches = target.makeCaches(kvBits: effectiveKVBits)
        let arr = MLXArray(prefixIDs.map { Int32($0) }).reshaped([1, prefixIDs.count])

        if let draft = eagleDraft {
            let aux = target.forwardAuxOnly(arr, cache: targetCaches, auxAfterLayers: draft.auxLayerSet)
            let draftCache = KVCacheSimple()
            // Draft ingests prefixIDs[1...] paired with aux[0..<(P-1)] so offset == P - 1
            let draftInIDs = Array(prefixIDs[1...])
            let draftArr = MLXArray(draftInIDs.map { Int32($0) }).reshaped([1, draftInIDs.count])
            let draftEmbeds = target.embed(draftArr)
            let projAux = draft.projectAux(aux[0..., 0..<(prefixIDs.count - 1), 0...])
            draft.stepNoLogits(inputsEmbeds: draftEmbeds, hiddenStates: projAux, cache: draftCache)
            var evalList: [MLXArray] = []
            for c in targetCaches { evalList.append(contentsOf: c.innerState()) }
            evalList.append(contentsOf: draftCache.innerState())
            eval(evalList)
            self.prefixCache = PrefixCacheState(
                targetTokenIDs: prefixIDs,
                kvBits: effectiveKVBits,
                targetCaches: targetCaches,
                draftCache: draftCache
            )
        } else {
            _ = target.forward(arr, cache: targetCaches, lastOnly: true)
            var evalList: [MLXArray] = []
            for c in targetCaches { evalList.append(contentsOf: c.innerState()) }
            eval(evalList)
            self.prefixCache = PrefixCacheState(
                targetTokenIDs: prefixIDs,
                kvBits: effectiveKVBits,
                targetCaches: targetCaches,
                draftCache: nil
            )
        }
        #endif
    }

    public func generate(
        messages: [ChatMessagePayload],
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)?,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) async throws -> InferenceMetrics {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        guard let tokenizer else {
            throw MLXBackendError.modelNotLoaded
        }
        let formatOpts = ChatFormatOptionsPayload(reasoningEffort: config.reasoningEffort, tools: config.tools)
        let prompt = try tokenizer.formatChat(messages: messages, options: formatOpts)
        return try await generate(
            formattedPrompt: prompt,
            config: config,
            onProgress: onProgress,
            onEvent: onEvent
        )
        #else
        throw MLXBackendError.mlxNotLinked
        #endif
    }

    /// Generates from a pre-formatted Harmony prompt string (e.g. `reasoning_history="toolloop"`
    /// rendered for `llm-jp-4.1-8b-thinking-interleaved-sft`), preserving full MLX + EAGLE-3 +
    /// MacTuning + Prefix KV Cache Reuse support.
    public func generate(
        formattedPrompt: String,
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)? = nil,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) async throws -> InferenceMetrics {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        guard let tokenizer else {
            throw MLXBackendError.modelNotLoaded
        }
        guard eagleTarget != nil || fallbackModel != nil else {
            throw MLXBackendError.modelNotLoaded
        }

        let promptIDs = tokenizer.encode(formattedPrompt, addSpecialTokens: false)
        guard !promptIDs.isEmpty else { return InferenceMetrics() }

        let initialChannel: StreamChannelKind? = (config.reasoningEffort == .off && config.tools.isEmpty) ? .final : nil
        let parser = tokenizer.makeStreamParser(initialChannel: initialChannel)

        if let target = eagleTarget {
            if let draft = eagleDraft, config.useEagle3 {
                return try generateWithEagle3(
                    target: target,
                    draft: draft,
                    tokenizer: tokenizer,
                    parser: parser,
                    promptIDs: promptIDs,
                    config: config,
                    onProgress: onProgress,
                    onEvent: onEvent
                )
            } else {
                return try generateStandardLlama(
                    target: target,
                    tokenizer: tokenizer,
                    parser: parser,
                    promptIDs: promptIDs,
                    config: config,
                    onProgress: onProgress,
                    onEvent: onEvent
                )
            }
        } else if let model = fallbackModel {
            return try generateFallback(
                model: model,
                tokenizer: tokenizer,
                parser: parser,
                promptIDs: promptIDs,
                config: config,
                onProgress: onProgress,
                onEvent: onEvent
            )
        } else {
            throw MLXBackendError.modelNotLoaded
        }
        #else
        throw MLXBackendError.mlxNotLinked
        #endif
    }

    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)

    // MARK: - Adaptive KV Selection (Exp 9) & Prefix Matching (Exp 10)

    private func resolveEffectiveKVBits(requested: Int?, promptLength: Int) -> Int? {
        if let explicit = requested {
            return explicit >= 16 ? nil : explicit
        }
        #if os(macOS)
        let mac = MacTuning.current
        let maxFP16Tokens = ProcessInfo.processInfo.environment["LLMJP_KV16_MAX_TOKENS"].flatMap { Int($0) }
            ?? mac.fp16KVMaxTokens
        if promptLength >= maxFP16Tokens || MemoryMonitor.currentFootprintMB() > mac.fp16KVFootprintLimitMB {
            return 8
        }
        return nil
        #else
        // Exp 9 + Exp 15: FP16 (Fused Flash Attention) is ~10-16% faster with <110 MB overhead up to 2,048 tokens;
        // switch automatically to 8-bit KV on longer contexts or under Jetsam / memory pressure.
        if let availMB = MemoryMonitor.availableMemoryMB(), availMB < 1200.0 {
            return 8
        }
        if promptLength >= 2048 || MemoryMonitor.currentFootprintMB() > 5400.0 {
            return 8
        }
        return nil
        #endif
    }

    private func commonPrefixLength(_ a: [UInt32], _ b: [UInt32]) -> Int {
        let limit = min(a.count, b.count)
        var i = 0
        while i < limit && a[i] == b[i] {
            i += 1
        }
        return i
    }

    // MARK: - Path A: EAGLE-3 Speculative Decoding + Adaptive KV + Prefix Cache Reuse

    private func generateWithEagle3(
        target: EagleLlamaTargetModel,
        draft: Eagle3DraftModel,
        tokenizer: LlmjpTokenizer,
        parser: HarmonyStreamParser,
        promptIDs: [UInt32],
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)?,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) throws -> InferenceMetrics {
        var effectiveKVBits = resolveEffectiveKVBits(requested: config.kvBits, promptLength: promptIDs.count)
        let model = target.config
        let supportsExtendedKV = model.numHiddenLayers == 32 && model.numKeyValueHeads == 8
            && model.resolvedHeadDim == 128 && model.hiddenSize == 4096 && model.vocabSize == 49152
        let tuning = config.tuning
        if supportsExtendedKV, config.kvBits == nil, config.reusePrefixCache, effectiveKVBits == 8,
           let cached = prefixCache, cached.kvBits == nil, let draftCache = cached.draftCache,
           promptIDs.count >= 2048, promptIDs.count < tuning.kvLimit {
            let reuse = min(commonPrefixLength(cached.targetTokenIDs, promptIDs) - 1,
                            draftCache.offset, cached.targetCaches.first?.offset ?? 0)
            if tuning.canExtend(prompt: promptIDs.count, reuse: reuse, budget: config.maxNewTokens,
                                available: MemoryMonitor.availableMemoryMB(),
                                footprint: MemoryMonitor.currentFootprintMB()) {
                effectiveKVBits = nil
            }
        }
        let kvLabel = effectiveKVBits.map { "KV\($0)" } ?? "KV16"
        onProgress?("MLX + EAGLE-3 (\(kvLabel)) Prefill 中...")

        var metrics = InferenceMetrics()
        metrics.effectiveKVWidth = effectiveKVBits ?? 16
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?
        var decodeStart = startTime

        // Take ownership of any cached prefix state (discards automatically on error/cancellation).
        var previousState = self.prefixCache
        self.prefixCache = nil
        #if os(macOS)
        if config.reusePrefixCache, config.kvBits == nil, effectiveKVBits == 8,
           let cached = previousState, cached.kvBits == nil,
           let old = cached.targetCaches as? [EagleTreeKVCache],
           let cachedDraft = cached.draftCache {
            let count = min(commonPrefixLength(cached.targetTokenIDs, promptIDs) - 1,
                            cachedDraft.offset, old.first?.offset ?? 0)
            if count >= 256 {
                let converted = old.compactMap { $0.quantizedPrefix(count) }
                if converted.count == old.count {
                    eval(converted.flatMap { $0.innerState() })
                    previousState = PrefixCacheState(
                        targetTokenIDs: Array(cached.targetTokenIDs.prefix(count + 1)),
                        kvBits: 8, targetCaches: converted, draftCache: cachedDraft
                    )
                }
            }
        }
        #else
        if supportsExtendedKV, tuning.convertPrefix, config.reusePrefixCache, config.kvBits == nil,
           effectiveKVBits == 8, promptIDs.count >= 2048,
           let cached = previousState, cached.kvBits == nil,
           let old = cached.targetCaches as? [EagleTreeKVCache],
           let cachedDraft = cached.draftCache {
            let count = min(commonPrefixLength(cached.targetTokenIDs, promptIDs) - 1,
                            cachedDraft.offset, old.first?.offset ?? 0)
            if tuning.canConvert(reuse: count, available: MemoryMonitor.availableMemoryMB(),
                                 footprint: MemoryMonitor.currentFootprintMB()) {
                let converted = old.compactMap { $0.quantizedPrefix(count) }
                if converted.count == old.count {
                    eval(converted.flatMap { $0.innerState() })
                    // Keep the overlapping token for commonPrefixLength; actual reuse is bounded by offset.
                    previousState = PrefixCacheState(targetTokenIDs: Array(cached.targetTokenIDs.prefix(count + 1)),
                        kvBits: 8, targetCaches: converted, draftCache: cachedDraft)
                }
            }
        }
        #endif

        let targetCaches: [KVCache]
        let draftCache: KVCacheSimple
        var reuseLen = 0

        if config.reusePrefixCache,
           let cached = previousState,
           cached.kvBits == effectiveKVBits,
           let cachedDraft = cached.draftCache,
           cachedDraft.offset > 0
        {
            let common = commonPrefixLength(cached.targetTokenIDs, promptIDs)
            // Keep 1-token overlap (R <= common - 1) so target produces aux[R..<N]
            // which pairs 1-to-1 with draft inputs prompt[(R+1)..<N] + [firstTokenID] (zero extra aux memory!).
            let targetAvail = cached.targetCaches.first?.offset ?? 0
            let maxReuse = min(min(common - 1, promptIDs.count - 1), min(targetAvail, cachedDraft.offset))
            if maxReuse >= 2 {
                let trimTarget = targetAvail - maxReuse
                if trimTarget > 0 {
                    for c in cached.targetCaches {
                        _ = c.trim(trimTarget)
                    }
                }
                let trimDraft = cachedDraft.offset - maxReuse
                if trimDraft > 0 {
                    _ = cachedDraft.trim(trimDraft)
                }
                targetCaches = cached.targetCaches
                draftCache = cachedDraft
                reuseLen = maxReuse
                metrics.reusedPromptTokens = reuseLen
            } else {
                targetCaches = target.makeCaches(kvBits: effectiveKVBits)
                draftCache = KVCacheSimple()
            }
        } else {
            targetCaches = target.makeCaches(kvBits: effectiveKVBits)
            draftCache = KVCacheSimple()
        }

        let isGreedy = config.temperature <= 1e-4
        let envK = ProcessInfo.processInfo.environment["LLMJP_EAGLE3_K"]
        let useAdaptiveK = (envK == "adaptive") || (envK == nil && config.adaptiveDraftK && config.draftTokens == nil)
        let fixedK = envK.flatMap { Int($0) } ?? config.draftTokens ?? max(1, draft.config.recommendedK)
        #if os(iOS)
        // Exp 18 (iPhone Duo): No M=9 Metal tile cliff on iPhone GPU; K=8 beats K=7 (+6.2% on code),
        // and 2-draft-pass T8_331 beats 3-pass T8_3211 (+8.4%) & linear (+12.2%) on Japanese prose.
        let maxAdaptiveK = 8
        let defaultTreeSpec: EagleTreeSpec = .t8_331
        var currentK = useAdaptiveK ? 4 : max(1, fixedK)
        #else
        // Apple Silicon macOS (TerminalBench 2.1 tuning):
        // M=9 tile cliff caps adaptive K at 7; 2-draft-pass T8_331 is used only below 2K context,
        // and long contexts (>=2K) switch to linear K=2..6 to avoid +10-12 ms/tok verify overhead.
        let maxAdaptiveK = 7
        let defaultTreeSpec: EagleTreeSpec = .t8_331
        var currentK = useAdaptiveK
            ? MacTuning.current.initialAdaptiveK(promptLength: promptIDs.count, maxK: maxAdaptiveK)
            : max(1, fixedK)
        #endif
        var acceptedEMA: Double = 2.5
        var controller = DuoDraftController()

        var inAnalysis = false
        var forcedFinalInjected = false

        func emitToken(_ tokenID: UInt32) -> Bool {
            if firstTokenTime == nil {
                firstTokenTime = CFAbsoluteTimeGetCurrent()
                metrics.ttftMs = (firstTokenTime! - startTime) * 1000.0
                decodeStart = firstTokenTime!
            }
            metrics.generatedTokens += 1
            let elapsedDecode = max(0.0001, CFAbsoluteTimeGetCurrent() - decodeStart)
            metrics.decodeTokensPerSecond = Double(metrics.generatedTokens) / elapsedDecode

            let event = parser.push(tokenID: tokenID)
            switch event {
            case .delta(let ch, _):
                if ch == .analysis {
                    inAnalysis = true
                    metrics.thinkingTokens += 1
                } else if ch == .final {
                    inAnalysis = false
                    metrics.answerTokens += 1
                }
                onEvent(event, metrics)
            case .messageEnd(let ch, let isReturn, let isCall):
                if ch == .analysis { inAnalysis = false }
                onEvent(event, metrics)
                if isReturn || isCall { return true }
            case .toolCall(_, _, let isCall):
                inAnalysis = false
                onEvent(event, metrics)
                if isCall { return true }
            case .none:
                break
            }
            return tokenizer.eosTokenIDs.contains(tokenID)
        }

        // 1. Chunked Target + Draft Prefill on non-cached suffix (Exp 15B: bounds activation RAM on 2K-8K prompts)
        #if os(macOS)
        let defaultPrefillChunk = (tuning.chunk == DuoTuning.baseline.chunk)
            ? MacTuning.current.prefillChunkSize
            : tuning.chunk
        #else
        let defaultPrefillChunk = tuning.chunk
        #endif
        let prefillChunkSize = ProcessInfo.processInfo.environment["LLMJP_PREFILL_CHUNK"].flatMap { Int($0) } ?? defaultPrefillChunk
        var prefillPos = reuseLen
        if prefillChunkSize > 0 {
            while (promptIDs.count - prefillPos) > prefillChunkSize {
                try Task.checkCancellation()
                let chunkEnd = prefillPos + prefillChunkSize
                let chunkTargetArr = MLXArray(promptIDs[prefillPos..<chunkEnd].map { Int32($0) })
                    .reshaped([1, chunkEnd - prefillPos])
                let chunkAux = target.forwardAuxOnly(
                    chunkTargetArr,
                    cache: targetCaches,
                    auxAfterLayers: draft.auxLayerSet
                )
                let chunkDraftArr = MLXArray(promptIDs[(prefillPos + 1)..<(chunkEnd + 1)].map { Int32($0) })
                    .reshaped([1, chunkEnd - prefillPos])
                let chunkDraftEmbeds = target.embed(chunkDraftArr)
                let chunkProjAux = draft.projectAux(chunkAux)
                draft.stepNoLogits(
                    inputsEmbeds: chunkDraftEmbeds,
                    hiddenStates: chunkProjAux,
                    cache: draftCache
                )
                var chunkEval: [MLXArray] = []
                for c in targetCaches { chunkEval.append(contentsOf: c.innerState()) }
                chunkEval.append(contentsOf: draftCache.innerState())
                eval(chunkEval)
                prefillPos = chunkEnd
            }
        }

        let finalPrefillSlice = prefillPos > 0 ? Array(promptIDs[prefillPos...]) : promptIDs
        let promptArray = MLXArray(finalPrefillSlice.map { Int32($0) }).reshaped([1, finalPrefillSlice.count])
        let (prefillLogits, prefillAux) = target.forwardWithAux(
            promptArray,
            cache: targetCaches,
            auxAfterLayers: draft.auxLayerSet,
            lastOnly: true
        )
        let repPen = config.repetitionPenalty
        let useRepPen = repPen > 1.0001
        var seenMaskGPU: MLXArray? = nil
        if useRepPen {
            var maskArr = Array(repeating: false, count: target.config.vocabSize)
            for tid in promptIDs where Int(tid) < maskArr.count {
                maskArr[Int(tid)] = true
            }
            seenMaskGPU = MLXArray(maskArr)
        }
        func markSeen(_ tokenIDs: [UInt32]) {
            guard useRepPen, var mask = seenMaskGPU, !tokenIDs.isEmpty else { return }
            let idx = MLXArray(tokenIDs.map { Int32($0) })
            mask[idx] = MLXArray(true)
            seenMaskGPU = mask
        }

        let firstLogits = applyRepetitionPenalty(prefillLogits[0, 0, 0...], seenMask: seenMaskGPU, penalty: repPen)
        let firstTokenID: UInt32
        if isGreedy {
            let y = argMax(firstLogits, axis: -1)
            eval(y, prefillAux)
            firstTokenID = UInt32(y.item(Int32.self))
        } else {
            let probs = filteredTemperatureProbs(
                firstLogits,
                temperature: config.temperature,
                topP: config.topP,
                topK: config.topK,
                minP: config.minP
            )
            let sampled = MLXRandom.categorical(log(maximum(probs, MLXArray(Float(1e-12)))))
            eval(sampled, prefillAux)
            firstTokenID = UInt32(sampled.item(Int32.self))
        }
        markSeen([firstTokenID])

        var verifiedTargetSeq = promptIDs // exact tokens stored in targetCaches[0..offset]
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        if emitToken(firstTokenID) || metrics.generatedTokens >= config.maxNewTokens {
            if config.reusePrefixCache {
                self.prefixCache = PrefixCacheState(
                    targetTokenIDs: verifiedTargetSeq,
                    kvBits: effectiveKVBits,
                    targetCaches: targetCaches,
                    draftCache: draftCache.offset > 0 ? draftCache : nil
                )
            }
            return metrics
        }
        onProgress?("MLX + EAGLE-3 生成中...")

        // 2. Final chunk Draft prefill: shifted left by 1 (prompt[(prefillPos+1)...] + [firstTokenID])
        var draftInIDs: [UInt32] = (prefillPos + 1) < promptIDs.count ? Array(promptIDs[(prefillPos + 1)...]) : []
        draftInIDs.append(firstTokenID)
        let draftInArr = MLXArray(draftInIDs.map { Int32($0) }).reshaped([1, draftInIDs.count])
        let draftEmbeds = target.embed(draftInArr)
        let projAux = draft.projectAux(prefillAux)
        let (prefillDraftH, prefillDraftLogits) = draft.step(
            inputsEmbeds: draftEmbeds,
            hiddenStates: projAux,
            cache: draftCache,
            lastOnly: true
        )
        var lastDraftH = prefillDraftH
        var lastDraftLogits = prefillDraftLogits
        var nextDraftLocalGPU: MLXArray
        var nextDraftTargetGPU: MLXArray
        var nextDraftProbsGPU: MLXArray? = nil

        let draftSeen0 = seenMaskGPU.map { $0[draft.draftToTargetGPU] }
        let prefillDraftLogitsAdj = applyRepetitionPenalty(prefillDraftLogits[0, 0, 0...], seenMask: draftSeen0, penalty: repPen)
        if isGreedy {
            let dArg = argMax(prefillDraftLogitsAdj, axis: -1).asType(.int32)
            nextDraftLocalGPU = dArg.reshaped([1])
            nextDraftTargetGPU = draft.draftToTargetGPU[dArg].reshaped([1])
        } else {
            let dProbsArr = filteredTemperatureProbs(
                prefillDraftLogitsAdj,
                temperature: config.temperature,
                topP: config.topP,
                topK: config.topK,
                minP: config.minP
            )
            let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12))))).asType(.int32)
            nextDraftLocalGPU = dSample.reshaped([1])
            nextDraftTargetGPU = draft.draftToTargetGPU[dSample].reshaped([1])
            nextDraftProbsGPU = dProbsArr
        }

        let treeEnv = ProcessInfo.processInfo.environment["LLMJP_EAGLE3_TREE"]?.lowercased()
        let treeSpec: EagleTreeSpec? = {
            if let treeEnv {
                switch treeEnv {
                case "off", "none", "0": return nil
                case "t8_232", "hybrid_t8_232": return .t8_232
                case "t8_331", "hybrid_t8_331": return .t8_331
                case "t8_2221", "hybrid_t8_2221": return .t8_2221
                case "t8_3211", "hybrid_t8_3211", "hybrid": return .t8_3211
                case "t16", "hybrid_t16": return .t16
                default: return nil
                }
            }
            return (config.useTreeAttention && useAdaptiveK) ? defaultTreeSpec : nil
        }()
        let isHybridTree: Bool = {
            if let treeEnv { return treeEnv.hasPrefix("hybrid") }
            return treeSpec != nil
        }()
        let treeTargetCaches = targetCaches as? [EagleTreeKVCache]
        var inTreeMode = (treeSpec != nil && !isHybridTree)

        var lastAcceptedToken = firstTokenID
        var totalDrafted = 0
        var totalAccepted = 0
        var verifySteps = 0
        var tDraftSum = 0.0
        var tVerifySum = 0.0
        var tSyncSum = 0.0

        /// Exp 16: Forces a clean Harmony transition from `analysis` into `final` when `maxThinkingTokens` is reached.
        /// Keeps targetCaches, draftCache, verifiedTargetSeq, and HarmonyStreamParser 100% synchronized.
        func forceTransitionToFinal(
            emitIdx: Int,
            acceptedChunk: [UInt32],
            acceptedAux: MLXArray,
            draftBaseOffset: Int
        ) -> Bool {
            forcedFinalInjected = true
            inAnalysis = false

            let extraTarget = (acceptedChunk.count - 1) - emitIdx
            if extraTarget > 0 {
                for c in targetCaches { _ = c.trim(extraTarget) }
                verifiedTargetSeq.removeLast(extraTarget)
            }

            let trimDraft = draftCache.offset - draftBaseOffset
            if trimDraft > 0 { _ = draftCache.trim(trimDraft) }
            if emitIdx > 0 {
                let prefixChunk = Array(acceptedChunk[0..<emitIdx])
                let pArr = MLXArray(prefixChunk.map { Int32($0) }).reshaped([1, emitIdx])
                let pEmbeds = target.embed(pArr)
                let pAux = draft.projectAux(acceptedAux[0..., 0..<emitIdx, 0...])
                draft.stepNoLogits(inputsEmbeds: pEmbeds, hiddenStates: pAux, cache: draftCache)
            }

            let transitionText = (config.allowToolsAfterThinkingBudget && !config.tools.isEmpty)
                ? "<|end|><|start|>assistant"
                : "<|end|><|start|>assistant<|channel|>final<|message|>"
            let transIDs = tokenizer.encode(transitionText, addSpecialTokens: false)
            for tid in transIDs {
                let ev = parser.push(tokenID: tid)
                if case .messageEnd = ev {
                    onEvent(ev, metrics)
                }
            }

            var injectIn: [UInt32] = [acceptedChunk[emitIdx]]
            injectIn.append(contentsOf: transIDs)
            let injectArr = MLXArray(injectIn.map { Int32($0) }).reshaped([1, injectIn.count])
            let (injLogits, injAux) = target.forwardWithAux(
                injectArr,
                cache: targetCaches,
                auxAfterLayers: draft.auxLayerSet,
                lastOnly: true
            )
            let nextFinalLogits = applyRepetitionPenalty(injLogits[0, 0, 0...], seenMask: seenMaskGPU, penalty: repPen)
            let nextFinalToken: UInt32
            if isGreedy {
                let y = argMax(nextFinalLogits, axis: -1)
                eval(y, injAux)
                nextFinalToken = UInt32(y.item(Int32.self))
            } else {
                let probs = filteredTemperatureProbs(
                    nextFinalLogits,
                    temperature: config.temperature,
                    topP: config.topP,
                    topK: config.topK,
                    minP: config.minP
                )
                let s = MLXRandom.categorical(log(maximum(probs, MLXArray(Float(1e-12)))))
                eval(s, injAux)
                nextFinalToken = UInt32(s.item(Int32.self))
            }
            markSeen(injectIn + [nextFinalToken])

            verifiedTargetSeq.append(contentsOf: injectIn)
            lastAcceptedToken = nextFinalToken
            if emitToken(nextFinalToken) || metrics.generatedTokens >= config.maxNewTokens {
                return true
            }

            var draftSyncIDs = transIDs
            draftSyncIDs.append(nextFinalToken)
            let dsArr = MLXArray(draftSyncIDs.map { Int32($0) }).reshaped([1, draftSyncIDs.count])
            let dsEmbeds = target.embed(dsArr)
            let dsAux = draft.projectAux(injAux)
            let (syncH, syncLogits) = draft.step(
                inputsEmbeds: dsEmbeds,
                hiddenStates: dsAux,
                cache: draftCache,
                lastOnly: true
            )
            lastDraftH = syncH
            lastDraftLogits = syncLogits
            if isGreedy {
                let dArg = argMax(syncLogits[0, 0, 0...], axis: -1).asType(.int32)
                nextDraftLocalGPU = dArg.reshaped([1])
                nextDraftTargetGPU = draft.draftToTargetGPU[dArg].reshaped([1])
                nextDraftProbsGPU = nil
            } else {
                let dProbsArr = filteredTemperatureProbs(
                    syncLogits[0, 0, 0...],
                    temperature: config.temperature,
                    topP: config.topP,
                    topK: config.topK,
                    minP: config.minP
                )
                let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12))))).asType(.int32)
                nextDraftLocalGPU = dSample.reshaped([1])
                nextDraftTargetGPU = draft.draftToTargetGPU[dSample].reshaped([1])
                nextDraftProbsGPU = dProbsArr
            }
            return false
        }

        // 3. GPU-Resident Speculative Decode Loop (1 CPU-GPU sync per full draft+verify step)
        while metrics.generatedTokens < config.maxNewTokens {
            try Task.checkCancellation()
            let tStep0 = CFAbsoluteTimeGetCurrent()
            let remaining = config.maxNewTokens - metrics.generatedTokens

            #if os(macOS)
            let treeContextAllowed = (treeEnv != nil)
                || ((treeTargetCaches?.first?.offset ?? 0) < MacTuning.current.treeMaxContextOffset)
            let useTreeThisStep = isGreedy && !useRepPen && treeSpec != nil && treeTargetCaches != nil
                && remaining >= 4 && inTreeMode && treeContextAllowed
            #else
            let useTreeThisStep = isGreedy && !useRepPen && treeSpec != nil && treeTargetCaches != nil && remaining >= 4 && inTreeMode
            #endif

            if useTreeThisStep, let tree = treeSpec, let treeCaches = treeTargetCaches {
                // Exp 14: GPU-Resident EAGLE-3 Tree Attention Verification
                let draftBaseOffset = draftCache.offset
                let targetBaseOffset = treeCaches[0].offset

                var nodeTokensGPU = Array(repeating: MLXArray([Int32(0)]), count: tree.nodeCount)
                nodeTokensGPU[0] = MLXArray([Int32(lastAcceptedToken)])

                let rootTopLocal = topKDescendingIndices(lastDraftLogits[0, 0, 0...], k: tree.rootFanout)
                let rootTopTarget = draft.draftToTargetGPU[rootTopLocal]
                for (cIdx, childNode) in tree.children[0].enumerated() {
                    nodeTokensGPU[childNode] = rootTopTarget[cIdx..<(cIdx + 1)]
                }

                var prevLevelH: MLXArray? = nil
                let hiddenDim = lastDraftH.dim(2)
                for plan in tree.draftLevels {
                    let L = plan.inputTreeNodes.count
                    let inToks = concatenated(plan.inputTreeNodes.map { nodeTokensGPU[$0] }, axis: 0).reshaped([1, L])
                    let inEmbeds = target.embed(inToks)
                    let inHidden: MLXArray
                    if plan.hiddenSourceIdx[0] == -1 {
                        inHidden = broadcast(lastDraftH, to: [1, L, hiddenDim])
                    } else {
                        let srcIdx = MLXArray(plan.hiddenSourceIdx.map { Int32($0) })
                        inHidden = take(prevLevelH!, srcIdx, axis: 1)
                    }
                    let dMask: MLXArray
                    if draftBaseOffset > 0 {
                        let pastOnes = broadcast(MLXArray(true), to: [L, draftBaseOffset])
                        dMask = concatenated([pastOnes, plan.draftLocalMask], axis: 1)
                            .reshaped([1, 1, L, draftBaseOffset + plan.draftLocalMask.dim(1)])
                    } else {
                        dMask = plan.draftLocalMask.reshaped([1, 1, L, plan.draftLocalMask.dim(1)])
                    }
                    let dPos = MLXArray(Array(repeating: Int32(draftBaseOffset + plan.relativeDepth), count: L))
                    let (lvlH, lvlLogits) = draft.step(
                        inputsEmbeds: inEmbeds,
                        hiddenStates: inHidden,
                        cache: draftCache,
                        lastOnly: false,
                        customMask: .array(dMask),
                        positions: dPos
                    )
                    prevLevelH = lvlH
                    for (row, parentNode) in plan.inputTreeNodes.enumerated() {
                        let fanout = plan.fanoutPerInput[row]
                        let topLocal = topKDescendingIndices(lvlLogits[0, row, 0...], k: fanout)
                        let topTarget = draft.draftToTargetGPU[topLocal]
                        for (cIdx, childNode) in tree.children[parentNode].enumerated() {
                            nodeTokensGPU[childNode] = topTarget[cIdx..<(cIdx + 1)]
                        }
                    }
                }

                let tStep1 = CFAbsoluteTimeGetCurrent()
                tDraftSum += (tStep1 - tStep0)

                let treeTokensVec = concatenated(nodeTokensGPU, axis: 0) // [M] Int32
                let verifyArr = treeTokensVec.reshaped([1, tree.nodeCount])
                let tPastOnes = broadcast(MLXArray(true), to: [tree.nodeCount, targetBaseOffset])
                let tMask = concatenated([tPastOnes, tree.targetLocalMask], axis: 1)
                    .reshaped([1, 1, tree.nodeCount, targetBaseOffset + tree.nodeCount])
                let tPos = tree.depthsArray + MLXArray(Int32(targetBaseOffset))

                let (vLogits, vAux) = target.forwardWithAux(
                    verifyArr,
                    cache: targetCaches,
                    auxAfterLayers: draft.auxLayerSet,
                    lastOnly: false,
                    customMask: .array(tMask),
                    positions: tPos
                )
                let vPredsArr = argMax(vLogits[0], axis: -1).asType(.int32)
                eval(treeTokensVec, vPredsArr, vAux)

                let treeTokens = treeTokensVec.asArray(Int32.self).map { UInt32($0) }
                let vPreds = vPredsArr.asArray(Int32.self).map { UInt32($0) }

                var acceptedPath: [Int] = [0]
                var acceptedDraftTokens: [UInt32] = []
                var cur = 0
                var bonusToken: UInt32 = vPreds[0]
                while true {
                    let targetNext = vPreds[cur]
                    var matchedChild: Int? = nil
                    for c in tree.children[cur] {
                        if treeTokens[c] == targetNext {
                            matchedChild = c
                            break
                        }
                    }
                    if let nextNode = matchedChild {
                        acceptedPath.append(nextNode)
                        acceptedDraftTokens.append(targetNext)
                        cur = nextNode
                    } else {
                        bonusToken = targetNext
                        break
                    }
                }
                let nAcc = acceptedDraftTokens.count
                metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

                totalDrafted += (tree.nodeCount - 1)
                totalAccepted += nAcc
                verifySteps += 1
                metrics.eagle3AcceptRate = Double(totalAccepted) / Double(max(1, totalDrafted))
                metrics.eagle3TokensPerStep = Double(totalAccepted + verifySteps) / Double(max(1, verifySteps))

                if useAdaptiveK {
                    acceptedEMA = 0.5 * acceptedEMA + 0.5 * Double(nAcc)
                    #if os(macOS)
                    if isHybridTree && (nAcc >= tree.maxDepth || acceptedEMA >= 2.3) {
                        inTreeMode = false
                        currentK = min(maxAdaptiveK, 5)
                    } else {
                        currentK = MacTuning.current.nextAdaptiveK(
                            currentK: currentK,
                            accepted: nAcc,
                            ema: acceptedEMA,
                            contextOffset: targetBaseOffset,
                            maxK: maxAdaptiveK
                        )
                    }
                    #else
                    if isHybridTree && (nAcc >= tree.maxDepth || acceptedEMA >= 2.3) {
                        inTreeMode = false
                        currentK = maxAdaptiveK
                    } else if acceptedEMA >= 3.5 {
                        currentK = maxAdaptiveK
                    } else if acceptedEMA >= 2.5 {
                        currentK = 5
                    } else {
                        currentK = 4
                    }
                    #endif
                }

                let tStep2 = CFAbsoluteTimeGetCurrent()
                tVerifySum += (tStep2 - tStep1)

                for c in treeCaches {
                    c.compactTree(baseOffset: targetBaseOffset, relativeIndices: acceptedPath)
                }
                verifiedTargetSeq.append(lastAcceptedToken)
                verifiedTargetSeq.append(contentsOf: acceptedDraftTokens)

                var acceptedChunk = acceptedDraftTokens
                acceptedChunk.append(bonusToken)

                var stopped = false
                var budgetTriggeredAt: Int? = nil
                for (idx, tok) in acceptedChunk.enumerated() {
                    lastAcceptedToken = tok
                    if emitToken(tok) || metrics.generatedTokens >= config.maxNewTokens {
                        stopped = true
                        break
                    }
                    if let budget = config.maxThinkingTokens, inAnalysis, !forcedFinalInjected, metrics.thinkingTokens >= budget {
                        budgetTriggeredAt = idx
                        break
                    }
                }
                if let hitIdx = budgetTriggeredAt {
                    let pathIdxArr = MLXArray(acceptedPath.map { Int32($0) })
                    let acceptedAux = take(vAux, pathIdxArr, axis: 1)
                    if forceTransitionToFinal(
                        emitIdx: hitIdx,
                        acceptedChunk: acceptedChunk,
                        acceptedAux: acceptedAux,
                        draftBaseOffset: draftBaseOffset
                    ) {
                        break
                    }
                    continue
                }
                let trimDraft = draftCache.offset - draftBaseOffset
                if trimDraft > 0 {
                    _ = draftCache.trim(trimDraft)
                }
                if stopped {
                    break
                }

                let syncArr = MLXArray(acceptedChunk.map { Int32($0) }).reshaped([1, acceptedChunk.count])
                let syncEmbeds = target.embed(syncArr)
                let pathIdxArr = MLXArray(acceptedPath.map { Int32($0) })
                let syncAux = draft.projectAux(take(vAux, pathIdxArr, axis: 1))
                let (syncH, syncLogits) = draft.step(
                    inputsEmbeds: syncEmbeds,
                    hiddenStates: syncAux,
                    cache: draftCache,
                    lastOnly: true
                )
                lastDraftH = syncH
                lastDraftLogits = syncLogits
                let dArg = argMax(syncLogits[0, 0, 0...], axis: -1).asType(.int32)
                nextDraftLocalGPU = dArg.reshaped([1])
                nextDraftTargetGPU = draft.draftToTargetGPU[dArg].reshaped([1])
                nextDraftProbsGPU = nil

                let tStep3 = CFAbsoluteTimeGetCurrent()
                tSyncSum += (tStep3 - tStep2)
                continue
            }

            let k = min(currentK, remaining)

            var proposedTargetsGPU: [MLXArray] = [nextDraftTargetGPU]
            var proposedLocalsGPU: [MLXArray] = [nextDraftLocalGPU]
            var proposedQProbsGPU: [MLXArray] = []
            proposedTargetsGPU.reserveCapacity(k)
            proposedLocalsGPU.reserveCapacity(k)
            if let q0 = nextDraftProbsGPU {
                proposedQProbsGPU.reserveCapacity(k)
                proposedQProbsGPU.append(q0)
            }

            let draftBaseOffset = draftCache.offset
            let draftSeenStep = seenMaskGPU.map { $0[draft.draftToTargetGPU] }
            var curH = lastDraftH
            if k > 1 {
                for _ in 1..<k {
                    let prevTokGPU = proposedTargetsGPU[proposedTargetsGPU.count - 1]
                    let emb = target.embed(prevTokGPU.reshaped([1, 1]))
                    let (nextH, dLogits) = draft.step(inputsEmbeds: emb, hiddenStates: curH, cache: draftCache)
                    curH = nextH
                    let dLogitsAdj = applyRepetitionPenalty(dLogits[0, 0, 0...], seenMask: draftSeenStep, penalty: repPen)
                    if isGreedy {
                        let dArg = argMax(dLogitsAdj, axis: -1).asType(.int32)
                        proposedLocalsGPU.append(dArg.reshaped([1]))
                        proposedTargetsGPU.append(draft.draftToTargetGPU[dArg].reshaped([1]))
                    } else {
                        let dProbsArr = filteredTemperatureProbs(
                            dLogitsAdj,
                            temperature: config.temperature,
                            topP: config.topP,
                            topK: config.topK,
                            minP: config.minP
                        )
                        let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12))))).asType(.int32)
                        proposedLocalsGPU.append(dSample.reshaped([1]))
                        proposedTargetsGPU.append(draft.draftToTargetGPU[dSample].reshaped([1]))
                        proposedQProbsGPU.append(dProbsArr)
                    }
                }
            }

            // Target verifies [lastAcceptedToken, d_1, ..., d_k] in ONE fused GPU pass (zero sync during draft!)
            let tStep1 = CFAbsoluteTimeGetCurrent()
            tDraftSum += (tStep1 - tStep0)
            let proposedTargetsVec = concatenated(proposedTargetsGPU, axis: 0) // [k] Int32
            let lastAccArr = MLXArray([Int32(lastAcceptedToken)])
            let verifyArr = concatenated([lastAccArr, proposedTargetsVec], axis: 0).reshaped([1, k + 1])

            let (vLogits, vAux) = target.forwardWithAux(
                verifyArr,
                cache: targetCaches,
                auxAfterLayers: draft.auxLayerSet
            )

            var nAcc = 0
            let bonusToken: UInt32
            let proposedTargets: [UInt32]
            let vLogitsAdj = applyRepetitionPenalty(vLogits[0], seenMask: seenMaskGPU, penalty: repPen)

            if isGreedy {
                let vPredsArr = argMax(vLogitsAdj, axis: -1).asType(.int32)
                eval(proposedTargetsVec, vPredsArr, vAux)
                proposedTargets = proposedTargetsVec.asArray(Int32.self).map { UInt32($0) }
                let vPreds = vPredsArr.asArray(Int32.self).map { UInt32($0) }
                for i in 0..<k {
                    if proposedTargets[i] == vPreds[i] {
                        nAcc += 1
                    } else {
                        break
                    }
                }
                bonusToken = vPreds[nAcc]
            } else {
                // Lossless Leviathan et al. speculative rejection sampling.
                // On Apple Silicon UMA, pre-sampling only the single full-accept bonus row (pMat[k])
                // avoids a 2nd GPU sync on nAcc==k without paying k-row GPU scatter overhead.
                let pMat = filteredTemperatureProbs2D(
                    vLogitsAdj,
                    temperature: config.temperature,
                    topP: config.topP,
                    topK: config.topK,
                    minP: config.minP
                )
                let rowIdx = MLXArray(Int32(0)..<Int32(k))
                let proposedLocalsVec = concatenated(proposedLocalsGPU, axis: 0)
                let pValsArr = pMat[rowIdx, proposedTargetsVec]
                let qStacked = stacked(proposedQProbsGPU, axis: 0)
                let qValsArr = qStacked[rowIdx, proposedLocalsVec]
                let fullAccBonusArr = MLXRandom.categorical(
                    log(maximum(pMat[k], MLXArray(Float(1e-12))))
                ).asType(.int32)
                eval(proposedTargetsVec, pValsArr, qValsArr, fullAccBonusArr, pMat, vAux)

                proposedTargets = proposedTargetsVec.asArray(Int32.self).map { UInt32($0) }
                let pVals = pValsArr.asArray(Float.self)
                let qVals = qValsArr.asArray(Float.self)
                for i in 0..<k {
                    let qVal = qVals[i]
                    let ratio = qVal > 1e-10 ? min(1.0, pVals[i] / qVal) : 1.0
                    if Float.random(in: 0..<1) < ratio {
                        nAcc += 1
                    } else {
                        break
                    }
                }

                if nAcc == k {
                    bonusToken = UInt32(fullAccBonusArr.item(Int32.self))
                } else {
                    // Residual distribution: norm(max(0, p - q_remapped)) — zero-copy UMA read of 1 row
                    let pRow = pMat[nAcc].asArray(Float.self)
                    let qVec = proposedQProbsGPU[nAcc].asArray(Float.self)
                    var residual = pRow
                    for j in 0..<qVec.count {
                        let qj = qVec[j]
                        if qj > 0 {
                            let tid = Int(draft.draftToTarget[j])
                            let diff = residual[tid] - qj
                            residual[tid] = diff > 0 ? diff : 0
                        }
                    }
                    let resSum = residual.reduce(0, +)
                    if resSum > 1e-7 {
                        bonusToken = sampleCategorical(residual, totalWeight: resSum)
                    } else {
                        bonusToken = sampleCategorical(pRow)
                    }
                }
            }

            metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

            totalDrafted += k
            totalAccepted += nAcc
            verifySteps += 1
            metrics.eagle3AcceptRate = Double(totalAccepted) / Double(max(1, totalDrafted))
            metrics.eagle3TokensPerStep = Double(totalAccepted + verifySteps) / Double(max(1, verifySteps))

            if useAdaptiveK {
                acceptedEMA = 0.5 * acceptedEMA + 0.5 * Double(nAcc)
                #if os(macOS)
                let ctxOffset = targetCaches.first?.offset ?? 0
                if isHybridTree && ctxOffset < MacTuning.current.treeMaxContextOffset && acceptedEMA < 2.2 && nAcc <= 1 {
                    inTreeMode = true
                }
                currentK = MacTuning.current.nextAdaptiveK(
                    currentK: currentK,
                    accepted: nAcc,
                    ema: acceptedEMA,
                    contextOffset: ctxOffset,
                    maxK: maxAdaptiveK
                )
                #else
                if isHybridTree && acceptedEMA < 2.2 && nAcc <= 1 {
                    inTreeMode = true
                }
                if nAcc == k {
                    currentK = min(maxAdaptiveK, currentK + 2)
                } else if acceptedEMA >= 3.5 {
                    currentK = maxAdaptiveK
                } else if acceptedEMA >= 2.5 {
                    currentK = 5
                } else {
                    currentK = 4
                }
                #endif
            }

            if !isGreedy, useAdaptiveK, tuning.draft != .baseline {
                currentK = controller.next(tuning.draft, k: k, accepted: nAcc, ema: acceptedEMA,
                    analysis: inAnalysis, seconds: CFAbsoluteTimeGetCurrent() - tStep0,
                    fallback: currentK, ceiling: maxAdaptiveK)
            }

            // Trim rejected tokens from target KV caches
            let tStep2 = CFAbsoluteTimeGetCurrent()
            tVerifySum += (tStep2 - tStep1)
            let rejectCount = k - nAcc
            if rejectCount > 0 {
                for c in targetCaches {
                    _ = c.trim(rejectCount)
                }
            }
            // targetCaches now holds exact verified tokens: previous + [lastAcceptedToken] + proposedTargets[0..<nAcc]
            verifiedTargetSeq.append(lastAcceptedToken)
            for i in 0..<nAcc { verifiedTargetSeq.append(proposedTargets[i]) }

            // Emit accepted draft tokens + bonus token
            var acceptedChunk: [UInt32] = []
            acceptedChunk.reserveCapacity(nAcc + 1)
            for i in 0..<nAcc { acceptedChunk.append(proposedTargets[i]) }
            acceptedChunk.append(bonusToken)
            markSeen(acceptedChunk)

            var stopped = false
            var budgetTriggeredAt: Int? = nil
            for (idx, tok) in acceptedChunk.enumerated() {
                lastAcceptedToken = tok
                if emitToken(tok) || metrics.generatedTokens >= config.maxNewTokens {
                    stopped = true
                    break
                }
                if let budget = config.maxThinkingTokens, inAnalysis, !forcedFinalInjected, metrics.thinkingTokens >= budget {
                    budgetTriggeredAt = idx
                    break
                }
            }
            if let hitIdx = budgetTriggeredAt {
                let acceptedAux = vAux[0..., 0..<(nAcc + 1), 0...]
                if forceTransitionToFinal(
                    emitIdx: hitIdx,
                    acceptedChunk: acceptedChunk,
                    acceptedAux: acceptedAux,
                    draftBaseOffset: draftBaseOffset
                ) {
                    break
                }
                continue
            }
            if stopped {
                let trimDraftOnStop = draftCache.offset - draftBaseOffset
                if trimDraftOnStop > 0 {
                    _ = draftCache.trim(trimDraftOnStop)
                }
                break
            }

            // Synchronize draft KV cache back to draftBaseOffset and ingest the (nAcc + 1) verified pairs (lazy!)
            let trimDraft = draftCache.offset - draftBaseOffset
            if trimDraft > 0 {
                _ = draftCache.trim(trimDraft)
            }

            let syncArr = MLXArray(acceptedChunk.map { Int32($0) }).reshaped([1, acceptedChunk.count])
            let syncEmbeds = target.embed(syncArr)
            let syncAux = draft.projectAux(vAux[0..., 0..<(nAcc + 1), 0...])
            let (syncH, syncLogits) = draft.step(
                inputsEmbeds: syncEmbeds,
                hiddenStates: syncAux,
                cache: draftCache,
                lastOnly: true
            )
            lastDraftH = syncH
            lastDraftLogits = syncLogits

            let draftSeenSync = seenMaskGPU.map { $0[draft.draftToTargetGPU] }
            let syncLogitsAdj = applyRepetitionPenalty(syncLogits[0, 0, 0...], seenMask: draftSeenSync, penalty: repPen)
            if isGreedy {
                let dArg = argMax(syncLogitsAdj, axis: -1).asType(.int32)
                nextDraftLocalGPU = dArg.reshaped([1])
                nextDraftTargetGPU = draft.draftToTargetGPU[dArg].reshaped([1])
                nextDraftProbsGPU = nil
            } else {
                let dProbsArr = filteredTemperatureProbs(
                    syncLogitsAdj,
                    temperature: config.temperature,
                    topP: config.topP,
                    topK: config.topK,
                    minP: config.minP
                )
                let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12))))).asType(.int32)
                nextDraftLocalGPU = dSample.reshaped([1])
                nextDraftTargetGPU = draft.draftToTargetGPU[dSample].reshaped([1])
                nextDraftProbsGPU = dProbsArr
            }
            let tStep3 = CFAbsoluteTimeGetCurrent()
            tSyncSum += (tStep3 - tStep2)
        }

        if config.reusePrefixCache {
            self.prefixCache = PrefixCacheState(
                targetTokenIDs: verifiedTargetSeq,
                kvBits: effectiveKVBits,
                targetCaches: targetCaches,
                draftCache: draftCache.offset > 0 ? draftCache : nil
            )
        }

        if verifySteps > 0, ProcessInfo.processInfo.environment["LLMJP_PROFILE_EAGLE3"] == "1" {
            fputs(String(
                format: "[EAGLE-3 profile] steps=%d | draft=%.1f ms/step | verify=%.1f ms/step | sync=%.1f ms/step\n",
                verifySteps,
                tDraftSum * 1000.0 / Double(verifySteps),
                tVerifySum * 1000.0 / Double(verifySteps),
                tSyncSum * 1000.0 / Double(verifySteps)
            ), stderr)
        }

        return metrics
    }

    // MARK: - Path B: Standard Llama Decode with Optional 8-bit KV Cache

    private func generateStandardLlama(
        target: EagleLlamaTargetModel,
        tokenizer: LlmjpTokenizer,
        parser: HarmonyStreamParser,
        promptIDs: [UInt32],
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)?,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) throws -> InferenceMetrics {
        onProgress?("MLX Prefill 中...")

        var metrics = InferenceMetrics()
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?

        let effectiveKVBits = resolveEffectiveKVBits(requested: config.kvBits, promptLength: promptIDs.count)
        metrics.effectiveKVWidth = effectiveKVBits ?? 16
        let previousState = self.prefixCache
        self.prefixCache = nil

        let cache: [KVCache]
        var reuseLen = 0
        if config.reusePrefixCache,
           let cached = previousState,
           cached.kvBits == effectiveKVBits
        {
            let common = commonPrefixLength(cached.targetTokenIDs, promptIDs)
            let avail = cached.targetCaches.first?.offset ?? 0
            let maxReuse = min(min(common, promptIDs.count - 1), avail)
            if maxReuse >= 2 {
                let trimAmt = avail - maxReuse
                if trimAmt > 0 {
                    for c in cached.targetCaches {
                        _ = c.trim(trimAmt)
                    }
                }
                cache = cached.targetCaches
                reuseLen = maxReuse
                metrics.reusedPromptTokens = reuseLen
            } else {
                cache = target.makeCaches(kvBits: effectiveKVBits)
            }
        } else {
            cache = target.makeCaches(kvBits: effectiveKVBits)
        }

        let isGreedy = config.temperature <= 1e-4
        let useRepPen = config.repetitionPenalty > 1.0001
        let vocabSize = target.config.vocabSize
        var seenMaskGPU: MLXArray? = nil
        if useRepPen {
            var seenArr = Array(repeating: false, count: vocabSize)
            for id in promptIDs where Int(id) < vocabSize {
                seenArr[Int(id)] = true
            }
            seenMaskGPU = MLXArray(seenArr)
        }
        func sampleNext(_ rawLogits1D: MLXArray) -> MLXArray {
            let logits1D = useRepPen
                ? applyRepetitionPenalty(rawLogits1D, seenMask: seenMaskGPU, penalty: config.repetitionPenalty)
                : rawLogits1D
            if isGreedy {
                return argMax(logits1D, axis: -1).asType(.int32)
            }
            let probs = filteredTemperatureProbs(
                logits1D,
                temperature: config.temperature,
                topP: config.topP,
                topK: config.topK,
                minP: config.minP
            )
            return MLXRandom.categorical(log(maximum(probs, MLXArray(Float(1e-12))))).asType(.int32)
        }

        #if os(macOS)
        let stdChunk = ProcessInfo.processInfo.environment["LLMJP_PREFILL_CHUNK"].flatMap { Int($0) }
            ?? MacTuning.current.prefillChunkSize
        #else
        let stdChunk = ProcessInfo.processInfo.environment["LLMJP_PREFILL_CHUNK"].flatMap { Int($0) } ?? 512
        #endif
        var prefillPos = reuseLen
        if stdChunk > 0 {
            while (promptIDs.count - prefillPos) > stdChunk {
                try Task.checkCancellation()
                let chunkEnd = prefillPos + stdChunk
                let chunkArr = MLXArray(promptIDs[prefillPos..<chunkEnd].map { Int32($0) })
                    .reshaped([1, chunkEnd - prefillPos])
                _ = target.forward(chunkArr, cache: cache, lastOnly: true)
                eval(cache.flatMap { $0.innerState() })
                prefillPos = chunkEnd
            }
        }
        let prefillSlice = prefillPos > 0 ? Array(promptIDs[prefillPos...]) : promptIDs
        let promptArray = MLXArray(prefillSlice.map { Int32($0) }).reshaped([1, prefillSlice.count])
        let prefillOut = target.forward(promptArray, cache: cache, lastOnly: true)
        var y = sampleNext(prefillOut[0, 0, 0...])
        eval(y)

        var cachedSeq = promptIDs
        let decodeStart = CFAbsoluteTimeGetCurrent()

        for _ in 0..<config.maxNewTokens {
            try Task.checkCancellation()
            let tokenID = UInt32(y.item(Int32.self))
            if useRepPen, let mask = seenMaskGPU, Int(tokenID) < vocabSize {
                let idxArr = MLXArray([Int32(tokenID)])
                mask[idxArr] = MLXArray([true])
                seenMaskGPU = mask
            }

            if firstTokenTime == nil {
                firstTokenTime = CFAbsoluteTimeGetCurrent()
                metrics.ttftMs = (firstTokenTime! - startTime) * 1000.0
            }

            metrics.generatedTokens += 1
            let elapsedDecode = max(0.0001, CFAbsoluteTimeGetCurrent() - decodeStart)
            metrics.decodeTokensPerSecond = Double(metrics.generatedTokens) / elapsedDecode
            metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

            var shouldStop = false
            let event = parser.push(tokenID: tokenID)
            switch event {
            case .delta(let ch, _):
                if ch == .analysis { metrics.thinkingTokens += 1 }
                else if ch == .final { metrics.answerTokens += 1 }
                onEvent(event, metrics)
            case .messageEnd(_, let isReturn, let isCall):
                onEvent(event, metrics)
                if isReturn || isCall { shouldStop = true }
            case .toolCall(_, _, let isCall):
                onEvent(event, metrics)
                if isCall { shouldStop = true }
            case .none:
                break
            }

            if shouldStop || tokenizer.eosTokenIDs.contains(tokenID) {
                break
            }

            let nextIn = y.reshaped([1, 1])
            let stepOut = target.forward(nextIn, cache: cache)
            cachedSeq.append(tokenID)
            y = sampleNext(stepOut[0, -1, 0...])
            eval(y)
        }

        if config.reusePrefixCache {
            self.prefixCache = PrefixCacheState(
                targetTokenIDs: cachedSeq,
                kvBits: effectiveKVBits,
                targetCaches: cache,
                draftCache: nil
            )
        }

        return metrics
    }

    // MARK: - Path C: Generic LLMTypeRegistry Fallback

    private func generateFallback(
        model: any LanguageModel,
        tokenizer: LlmjpTokenizer,
        parser: HarmonyStreamParser,
        promptIDs: [UInt32],
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)?,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) throws -> InferenceMetrics {
        onProgress?("MLX Prefill 中...")

        var metrics = InferenceMetrics()
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?

        let cache = try model.newCache(parameters: GenerateParameters(maxKVSize: 4096))
        let sampler: LogitSampler = config.temperature <= 1e-4
            ? ArgMaxSampler()
            : TopPSampler(temperature: config.temperature, topP: config.topP)

        let promptArray = MLXArray(promptIDs.map { Int32($0) }).reshaped([1, promptIDs.count])
        let prefillOut = model(promptArray, cache: cache)
        var logits = prefillOut[0..., (promptIDs.count - 1)..., 0...]
        var y = sampler.sample(logits: logits.squeezed(axis: 1))
        eval(y)

        let decodeStart = CFAbsoluteTimeGetCurrent()

        for _ in 0..<config.maxNewTokens {
            try Task.checkCancellation()
            let tokenID = UInt32(y.item(Int32.self))

            if firstTokenTime == nil {
                firstTokenTime = CFAbsoluteTimeGetCurrent()
                metrics.ttftMs = (firstTokenTime! - startTime) * 1000.0
            }

            metrics.generatedTokens += 1
            let elapsedDecode = max(0.0001, CFAbsoluteTimeGetCurrent() - decodeStart)
            metrics.decodeTokensPerSecond = Double(metrics.generatedTokens) / elapsedDecode
            metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

            let event = parser.push(tokenID: tokenID)
            switch event {
            case .delta(let ch, _):
                if ch == .analysis { metrics.thinkingTokens += 1 }
                else if ch == .final { metrics.answerTokens += 1 }
                onEvent(event, metrics)
            case .messageEnd(_, let isReturn, let isCall):
                onEvent(event, metrics)
                if isReturn || isCall { return metrics }
            case .toolCall(_, _, let isCall):
                onEvent(event, metrics)
                if isCall { return metrics }
            case .none:
                break
            }

            if tokenizer.eosTokenIDs.contains(tokenID) {
                break
            }

            let nextIn = y.reshaped([1, 1])
            let stepOut = model(nextIn, cache: cache)
            logits = stepOut[0..., -1, 0...]
            y = sampler.sample(logits: logits)
            eval(y)
        }

        return metrics
    }

    // MARK: - Sampling Helpers (HF / vLLM generation_config.json compatible)

    private func applyRepetitionPenalty(
        _ logits: MLXArray,
        seenMask: MLXArray?,
        penalty: Float
    ) -> MLXArray {
        guard penalty > 1.0001, let mask = seenMask else {
            return logits
        }
        let f = logits.asType(.float32)
        let pen = MLXArray(penalty)
        let penalized = MLX.where(f .> MLXArray(Float(0)), f / pen, f * pen)
        return MLX.where(mask, penalized, f)
    }

    private func topKDescendingIndices(_ logits1D: MLXArray, k: Int) -> MLXArray {
        if k <= 1 {
            return argMax(logits1D, axis: -1).asType(.int32).reshaped([1])
        }
        let cand = argPartition(-logits1D, kth: k, axis: -1)[0..<k].asType(.int32)
        let vals = logits1D[cand]
        let order = argSort(-vals, axis: -1)
        return cand[order]
    }

    private func filteredTemperatureProbs(
        _ logits1D: MLXArray,
        temperature: Float,
        topP: Float,
        topK: Int = 0,
        minP: Float = 0.0
    ) -> MLXArray {
        var scaled = logits1D.asType(.float32) / max(temperature, 1e-4)
        let vocab = scaled.dim(-1)
        if topK > 0 && topK < vocab {
            let kthIdx = argPartition(-scaled, kth: topK - 1, axis: -1)[topK - 1]
            let thresh = scaled[kthIdx]
            scaled = MLX.where(scaled .>= thresh, scaled, MLXArray(-Float.infinity))
        }
        var probs = softmax(scaled, axis: -1)

        #if os(iOS)
        if topK <= 0 && minP <= 0 {
            let approxMinP = max(0.0, 1.0 - topP)
            if approxMinP <= 0 { return probs }
            let maxProb = probs.max()
            let filtered = MLX.where(probs .>= (maxProb * approxMinP), probs, MLXArray(Float(0)))
            let denom = maximum(filtered.sum(), MLXArray(Float(1e-9)))
            return filtered / denom
        }
        #endif

        if topP > 0 && topP < 0.9999 {
            // Exact nucleus (top-p) cutoff on GPU (before min_p, matching HF/vLLM order)
            let sortedProbs = sorted(-probs, axis: -1) * MLXArray(Float(-1))
            let cum = cumsum(sortedProbs, axis: -1)
            let keep = (cum - sortedProbs) .< MLXArray(topP)
            let keptMin = MLX.where(keep, sortedProbs, MLXArray(Float(2.0))).min()
            probs = MLX.where(probs .>= keptMin, probs, MLXArray(Float(0)))
        }
        if minP > 0 {
            let maxProb = probs.max()
            probs = MLX.where(probs .>= (maxProb * minP), probs, MLXArray(Float(0)))
        }
        let denom = maximum(probs.sum(), MLXArray(Float(1e-9)))
        return probs / denom
    }

    private func filteredTemperatureProbs2D(
        _ logits2D: MLXArray,
        temperature: Float,
        topP: Float,
        topK: Int = 0,
        minP: Float = 0.0
    ) -> MLXArray {
        var scaled = logits2D.asType(.float32) / max(temperature, 1e-4)
        let vocab = scaled.dim(-1)
        if topK > 0 && topK < vocab {
            let part = argPartition(-scaled, kth: topK - 1, axis: -1)[0..., (topK - 1)..<topK]
            let thresh = takeAlong(scaled, part, axis: -1)
            scaled = MLX.where(scaled .>= thresh, scaled, MLXArray(-Float.infinity))
        }
        var probs = softmax(scaled, axis: -1)

        #if os(iOS)
        if topK <= 0 && minP <= 0 {
            let approxMinP = max(0.0, 1.0 - topP)
            if approxMinP <= 0 { return probs }
            let maxProb = probs.max(axis: -1, keepDims: true)
            let filtered = MLX.where(probs .>= (maxProb * approxMinP), probs, MLXArray(Float(0)))
            let denom = maximum(filtered.sum(axis: -1, keepDims: true), MLXArray(Float(1e-9)))
            return filtered / denom
        }
        #endif

        if topP > 0 && topP < 0.9999 {
            let sortedProbs = sorted(-probs, axis: -1) * MLXArray(Float(-1))
            let cum = cumsum(sortedProbs, axis: -1)
            let keep = (cum - sortedProbs) .< MLXArray(topP)
            let keptMin = MLX.where(keep, sortedProbs, MLXArray(Float(2.0))).min(axis: -1, keepDims: true)
            probs = MLX.where(probs .>= keptMin, probs, MLXArray(Float(0)))
        }
        if minP > 0 {
            let maxProb = probs.max(axis: -1, keepDims: true)
            probs = MLX.where(probs .>= (maxProb * minP), probs, MLXArray(Float(0)))
        }
        let denom = maximum(probs.sum(axis: -1, keepDims: true), MLXArray(Float(1e-9)))
        return probs / denom
    }

    private func sampleCategorical(_ probs: [Float], totalWeight: Float? = nil) -> UInt32 {
        let total = totalWeight ?? probs.reduce(0, +)
        guard total > 0 else { return 0 }
        var threshold = Float.random(in: 0..<total)
        var bestIdx = 0
        var bestProb: Float = -1
        for i in 0..<probs.count {
            let p = probs[i]
            if p > bestProb {
                bestProb = p
                bestIdx = i
            }
            threshold -= p
            if threshold <= 0 {
                return UInt32(i)
            }
        }
        return UInt32(bestIdx)
    }

    #endif
}

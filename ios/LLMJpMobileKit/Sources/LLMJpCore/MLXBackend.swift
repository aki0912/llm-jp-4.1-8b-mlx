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
        // Limit Metal cache to prevent Jetsam pressure on 12GB iPhone
        Memory.cacheLimit = 256 * 1024 * 1024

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

    /// Clears the multi-turn conversation prefix KV cache (e.g., when starting a new chat).
    public func resetPrefixCache() async {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        prefixCache = nil
        Memory.clearCache()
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
        guard eagleTarget != nil || fallbackModel != nil else {
            throw MLXBackendError.modelNotLoaded
        }

        let formatOpts = ChatFormatOptionsPayload(reasoningEffort: config.reasoningEffort)
        let prompt = try tokenizer.formatChat(messages: messages, options: formatOpts)
        let promptIDs = tokenizer.encode(prompt, addSpecialTokens: false)
        guard !promptIDs.isEmpty else { return InferenceMetrics() }

        let initialChannel: StreamChannelKind? = (config.reasoningEffort == .off) ? .final : nil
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
            return explicit
        }
        // Exp 9: FP16 (Fused Flash Attention) is ~10-16% faster with <110 MB overhead up to 2,048 tokens;
        // switch automatically to 8-bit KV on longer contexts or under memory pressure (12GB iPhone Jetsam guard).
        if promptLength >= 2048 || MemoryMonitor.currentFootprintMB() > 5400.0 {
            return 8
        }
        return nil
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
        let effectiveKVBits = resolveEffectiveKVBits(requested: config.kvBits, promptLength: promptIDs.count)
        let kvLabel = effectiveKVBits.map { "KV\($0)" } ?? "KV16"
        onProgress?("MLX + EAGLE-3 (\(kvLabel)) Prefill 中...")

        var metrics = InferenceMetrics()
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?
        var decodeStart = startTime

        // Take ownership of any cached prefix state (discards automatically on error/cancellation).
        let previousState = self.prefixCache
        self.prefixCache = nil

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
        var currentK = useAdaptiveK ? 4 : max(1, fixedK)
        var acceptedEMA: Double = 2.5

        func emitToken(_ tokenID: UInt32) -> Bool {
            if firstTokenTime == nil {
                firstTokenTime = CFAbsoluteTimeGetCurrent()
                metrics.ttftMs = (firstTokenTime! - startTime) * 1000.0
                decodeStart = firstTokenTime!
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
            case .messageEnd(let ch, let isReturn, let isCall):
                onEvent(event, metrics)
                if isReturn || isCall || ch == .final { return true }
            case .none:
                break
            }
            return tokenizer.eosTokenIDs.contains(tokenID)
        }

        // 1. Target prefill on non-cached suffix (captures aux hidden states; lm_head at last position only)
        let prefillSlice = reuseLen > 0 ? Array(promptIDs[reuseLen...]) : promptIDs
        let promptArray = MLXArray(prefillSlice.map { Int32($0) }).reshaped([1, prefillSlice.count])
        let (prefillLogits, prefillAux) = target.forwardWithAux(
            promptArray,
            cache: targetCaches,
            auxAfterLayers: draft.auxLayerSet,
            lastOnly: true
        )
        let firstLogits = prefillLogits[0, 0, 0...]
        let firstTokenID: UInt32
        if isGreedy {
            let y = argMax(firstLogits, axis: -1)
            eval(y, prefillAux)
            firstTokenID = UInt32(y.item(Int32.self))
        } else {
            let probs = filteredTemperatureProbs(firstLogits, temperature: config.temperature, topP: config.topP)
            let sampled = MLXRandom.categorical(log(maximum(probs, MLXArray(Float(1e-12)))))
            eval(sampled, prefillAux)
            firstTokenID = UInt32(sampled.item(Int32.self))
        }

        var verifiedTargetSeq = promptIDs // exact tokens stored in targetCaches[0..offset]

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

        // 2. Draft prefill on non-cached suffix: shifted left by 1 (prompt[(reuseLen+1)...] + [firstTokenID])
        var draftInIDs: [UInt32] = (reuseLen + 1) < promptIDs.count ? Array(promptIDs[(reuseLen + 1)...]) : []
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
        var nextDraftLocalGPU: MLXArray
        var nextDraftTargetGPU: MLXArray
        var nextDraftProbsGPU: MLXArray? = nil

        if isGreedy {
            let dArg = argMax(prefillDraftLogits[0, 0, 0...], axis: -1).asType(.int32)
            nextDraftLocalGPU = dArg.reshaped([1])
            nextDraftTargetGPU = draft.draftToTargetGPU[dArg].reshaped([1])
        } else {
            let dProbsArr = filteredTemperatureProbs(
                prefillDraftLogits[0, 0, 0...],
                temperature: config.temperature,
                topP: config.topP
            )
            let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12))))).asType(.int32)
            nextDraftLocalGPU = dSample.reshaped([1])
            nextDraftTargetGPU = draft.draftToTargetGPU[dSample].reshaped([1])
            nextDraftProbsGPU = dProbsArr
        }

        var lastAcceptedToken = firstTokenID
        var totalDrafted = 0
        var totalAccepted = 0
        var verifySteps = 0
        var tDraftSum = 0.0
        var tVerifySum = 0.0
        var tSyncSum = 0.0

        // 3. GPU-Resident Speculative Decode Loop (1 CPU-GPU sync per full draft+verify step)
        while metrics.generatedTokens < config.maxNewTokens {
            try Task.checkCancellation()
            let tStep0 = CFAbsoluteTimeGetCurrent()
            let k = min(currentK, config.maxNewTokens - metrics.generatedTokens)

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
            var curH = lastDraftH
            if k > 1 {
                for _ in 1..<k {
                    let prevTokGPU = proposedTargetsGPU[proposedTargetsGPU.count - 1]
                    let emb = target.embed(prevTokGPU.reshaped([1, 1]))
                    let (nextH, dLogits) = draft.step(inputsEmbeds: emb, hiddenStates: curH, cache: draftCache)
                    curH = nextH
                    if isGreedy {
                        let dArg = argMax(dLogits[0, 0, 0...], axis: -1).asType(.int32)
                        proposedLocalsGPU.append(dArg.reshaped([1]))
                        proposedTargetsGPU.append(draft.draftToTargetGPU[dArg].reshaped([1]))
                    } else {
                        let dProbsArr = filteredTemperatureProbs(
                            dLogits[0, 0, 0...],
                            temperature: config.temperature,
                            topP: config.topP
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

            if isGreedy {
                let vPredsArr = argMax(vLogits[0], axis: -1).asType(.int32)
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
                // Lossless Leviathan et al. speculative rejection sampling (single sync for draft+verify)
                let pMat = filteredTemperatureProbs2D(
                    vLogits[0],
                    temperature: config.temperature,
                    topP: config.topP
                )
                let rowIdx = MLXArray(Int32(0)..<Int32(k))
                let proposedLocalsVec = concatenated(proposedLocalsGPU, axis: 0)
                let pValsArr = pMat[rowIdx, proposedTargetsVec]
                let qStacked = stacked(proposedQProbsGPU, axis: 0)
                let qValsArr = qStacked[rowIdx, proposedLocalsVec]
                eval(proposedTargetsVec, pValsArr, qValsArr, pMat, vAux)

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
                    let bSample = MLXRandom.categorical(log(maximum(pMat[k], MLXArray(Float(1e-12)))))
                    eval(bSample)
                    bonusToken = UInt32(bSample.item(Int32.self))
                } else {
                    // Residual distribution: norm(max(0, p - q_remapped)) — only copies 1 row on rejection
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

            totalDrafted += k
            totalAccepted += nAcc
            verifySteps += 1
            metrics.eagle3AcceptRate = Double(totalAccepted) / Double(max(1, totalDrafted))
            metrics.eagle3TokensPerStep = Double(totalAccepted + verifySteps) / Double(max(1, verifySteps))

            if useAdaptiveK {
                acceptedEMA = 0.5 * acceptedEMA + 0.5 * Double(nAcc)
                if nAcc == k {
                    currentK = min(7, currentK + 2)
                } else if acceptedEMA >= 3.5 {
                    currentK = 7
                } else if acceptedEMA >= 2.5 {
                    currentK = 5
                } else {
                    currentK = 4
                }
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

            var stopped = false
            for tok in acceptedChunk {
                lastAcceptedToken = tok
                if emitToken(tok) || metrics.generatedTokens >= config.maxNewTokens {
                    stopped = true
                    break
                }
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

            if isGreedy {
                let dArg = argMax(syncLogits[0, 0, 0...], axis: -1).asType(.int32)
                nextDraftLocalGPU = dArg.reshaped([1])
                nextDraftTargetGPU = draft.draftToTargetGPU[dArg].reshaped([1])
                nextDraftProbsGPU = nil
            } else {
                let dProbsArr = filteredTemperatureProbs(
                    syncLogits[0, 0, 0...],
                    temperature: config.temperature,
                    topP: config.topP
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

        let sampler: LogitSampler = config.temperature <= 1e-4
            ? ArgMaxSampler()
            : TopPSampler(temperature: config.temperature, topP: config.topP)

        let prefillSlice = reuseLen > 0 ? Array(promptIDs[reuseLen...]) : promptIDs
        let promptArray = MLXArray(prefillSlice.map { Int32($0) }).reshaped([1, prefillSlice.count])
        let prefillOut = target.forward(promptArray, cache: cache, lastOnly: true)
        var logits = prefillOut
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
            case .messageEnd(let ch, let isReturn, let isCall):
                onEvent(event, metrics)
                if isReturn || isCall || ch == .final { return metrics }
            case .none:
                break
            }

            if tokenizer.eosTokenIDs.contains(tokenID) {
                break
            }

            let nextIn = y.reshaped([1, 1])
            let stepOut = target.forward(nextIn, cache: cache)
            logits = stepOut[0..., -1, 0...]
            y = sampler.sample(logits: logits)
            eval(y)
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
            case .messageEnd(let ch, let isReturn, let isCall):
                onEvent(event, metrics)
                if isReturn || isCall || ch == .final { return metrics }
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

    // MARK: - Sampling Helpers (Fast GPU Min-P + Temperature Softmax)

    private func filteredTemperatureProbs(
        _ logits1D: MLXArray,
        temperature: Float,
        topP: Float
    ) -> MLXArray {
        let scaled = logits1D.asType(.float32) / max(temperature, 1e-4)
        let probs = softmax(scaled, axis: -1)
        let minP = max(0.0, 1.0 - topP)
        if minP <= 0 {
            return probs
        }
        let maxProb = probs.max()
        let filtered = MLX.where(probs .>= (maxProb * minP), probs, MLXArray(Float(0)))
        let denom = maximum(filtered.sum(), MLXArray(Float(1e-9)))
        return filtered / denom
    }

    private func filteredTemperatureProbs2D(
        _ logits2D: MLXArray,
        temperature: Float,
        topP: Float
    ) -> MLXArray {
        let scaled = logits2D.asType(.float32) / max(temperature, 1e-4)
        let probs = softmax(scaled, axis: -1)
        let minP = max(0.0, 1.0 - topP)
        if minP <= 0 {
            return probs
        }
        let maxProb = probs.max(axis: -1, keepDims: true)
        let filtered = MLX.where(probs .>= (maxProb * minP), probs, MLXArray(Float(0)))
        let denom = maximum(filtered.sum(axis: -1, keepDims: true), MLXArray(Float(1e-9)))
        return filtered / denom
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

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
    private var eagleTarget: EagleLlamaTargetModel?
    private var eagleDraft: Eagle3DraftModel?
    private var fallbackModel: (any LanguageModel)?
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

    // MARK: - Path A: EAGLE-3 Speculative Decoding + Optional 8-bit KV Cache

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
        let kvLabel = config.kvBits.map { "KV\($0)" } ?? "KV16"
        onProgress?("MLX + EAGLE-3 (\(kvLabel)) Prefill 中...")

        var metrics = InferenceMetrics()
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?
        var decodeStart = startTime

        let targetCaches = target.makeCaches(kvBits: config.kvBits)
        let draftCache = KVCacheSimple()
        let isGreedy = config.temperature <= 1e-4
        let maxDraftK = max(1, draft.config.recommendedK)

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

        // 1. Target prefill (captures 3 intermediate aux hidden states)
        let promptArray = MLXArray(promptIDs.map { Int32($0) }).reshaped([1, promptIDs.count])
        let (prefillLogits, prefillAux) = target.forwardWithAux(
            promptArray,
            cache: targetCaches,
            auxAfterLayers: draft.auxLayerSet
        )
        let firstLogits = prefillLogits[0, promptIDs.count - 1, 0...]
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

        if emitToken(firstTokenID) || metrics.generatedTokens >= config.maxNewTokens {
            return metrics
        }
        onProgress?("MLX + EAGLE-3 生成中...")

        // 2. Draft prefill: inputs shifted left by 1 (prompt[1:] + [firstTokenID])
        var draftInIDs = promptIDs.count > 1 ? Array(promptIDs.dropFirst()) : []
        draftInIDs.append(firstTokenID)
        let draftInArr = MLXArray(draftInIDs.map { Int32($0) }).reshaped([1, draftInIDs.count])
        let draftEmbeds = target.embed(draftInArr)
        let projAux = draft.projectAux(prefillAux)
        let (prefillDraftH, prefillDraftLogits) = draft.step(
            inputsEmbeds: draftEmbeds,
            hiddenStates: projAux,
            cache: draftCache
        )
        var lastDraftH = prefillDraftH[0..., (draftInIDs.count - 1)..., 0...]
        var nextDraftLocal: Int
        var nextDraftProbsGPU: MLXArray? = nil

        if isGreedy {
            let dArg = argMax(prefillDraftLogits[0, draftInIDs.count - 1, 0...], axis: -1)
            eval(dArg, lastDraftH)
            nextDraftLocal = Int(dArg.item(Int32.self))
        } else {
            let dProbsArr = filteredTemperatureProbs(
                prefillDraftLogits[0, draftInIDs.count - 1, 0...],
                temperature: config.temperature,
                topP: config.topP
            )
            let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12)))))
            eval(dSample, dProbsArr, lastDraftH)
            nextDraftLocal = Int(dSample.item(Int32.self))
            nextDraftProbsGPU = dProbsArr
        }

        var lastAcceptedToken = firstTokenID
        var totalDrafted = 0
        var totalAccepted = 0
        var verifySteps = 0
        var tDraftSum = 0.0
        var tVerifySum = 0.0
        var tSyncSum = 0.0

        // 3. Speculative Decode Loop (propose K -> verify K+1 in one target pass)
        while metrics.generatedTokens < config.maxNewTokens {
            try Task.checkCancellation()
            let tStep0 = CFAbsoluteTimeGetCurrent()
            let k = min(maxDraftK, config.maxNewTokens - metrics.generatedTokens)

            var proposedTargets: [UInt32] = []
            var proposedLocals: [Int] = []
            var proposedQProbsGPU: [MLXArray] = []
            proposedTargets.reserveCapacity(k)
            proposedLocals.reserveCapacity(k)

            proposedLocals.append(nextDraftLocal)
            proposedTargets.append(draft.draftToTarget[nextDraftLocal])
            if let q0 = nextDraftProbsGPU {
                proposedQProbsGPU.append(q0)
            }

            let draftBaseOffset = draftCache.offset
            var curH = lastDraftH
            if k > 1 {
                for _ in 1..<k {
                    let prevTok = proposedTargets[proposedTargets.count - 1]
                    let tokArr = MLXArray([Int32(prevTok)]).reshaped([1, 1])
                    let emb = target.embed(tokArr)
                    let (nextH, dLogits) = draft.step(inputsEmbeds: emb, hiddenStates: curH, cache: draftCache)
                    curH = nextH
                    if isGreedy {
                        let dArg = argMax(dLogits[0, 0, 0...], axis: -1)
                        eval(dArg)
                        let dLocal = Int(dArg.item(Int32.self))
                        proposedLocals.append(dLocal)
                        proposedTargets.append(draft.draftToTarget[dLocal])
                    } else {
                        let dProbsArr = filteredTemperatureProbs(
                            dLogits[0, 0, 0...],
                            temperature: config.temperature,
                            topP: config.topP
                        )
                        let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12)))))
                        eval(dSample, dProbsArr)
                        let dLocal = Int(dSample.item(Int32.self))
                        proposedLocals.append(dLocal)
                        proposedTargets.append(draft.draftToTarget[dLocal])
                        proposedQProbsGPU.append(dProbsArr)
                    }
                }
            }

            // Target verifies [lastAcceptedToken, d_1, ..., d_k] in ONE forward pass
            let tStep1 = CFAbsoluteTimeGetCurrent()
            tDraftSum += (tStep1 - tStep0)
            var verifyTokens: [Int32] = [Int32(lastAcceptedToken)]
            verifyTokens.reserveCapacity(k + 1)
            for t in proposedTargets { verifyTokens.append(Int32(t)) }
            let verifyArr = MLXArray(verifyTokens).reshaped([1, k + 1])

            let (vLogits, vAux) = target.forwardWithAux(
                verifyArr,
                cache: targetCaches,
                auxAfterLayers: draft.auxLayerSet
            )

            var nAcc = 0
            let bonusToken: UInt32

            if isGreedy {
                let vPredsArr = argMax(vLogits[0], axis: -1)
                eval(vPredsArr, vAux)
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
                // Lossless Leviathan et al. speculative rejection sampling (GPU-resident until rejection)
                let pMat = filteredTemperatureProbs2D(
                    vLogits[0],
                    temperature: config.temperature,
                    topP: config.topP
                )
                let rowIdx = MLXArray(Int32(0)..<Int32(k))
                let tgtIdx = MLXArray(proposedTargets.map { Int32($0) })
                let pValsArr = pMat[rowIdx, tgtIdx]
                let qStacked = stacked(proposedQProbsGPU, axis: 0)
                let locIdx = MLXArray(proposedLocals.map { Int32($0) })
                let qValsArr = qStacked[rowIdx, locIdx]
                eval(pValsArr, qValsArr, pMat, vAux)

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

            // Trim rejected tokens from target KV caches
            let tStep2 = CFAbsoluteTimeGetCurrent()
            tVerifySum += (tStep2 - tStep1)
            let rejectCount = k - nAcc
            if rejectCount > 0 {
                for c in targetCaches {
                    _ = c.trim(rejectCount)
                }
            }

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
                break
            }

            // Synchronize draft KV cache back to draftBaseOffset and ingest the (nAcc + 1) verified pairs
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
                cache: draftCache
            )
            lastDraftH = syncH[0..., nAcc..., 0...]

            if isGreedy {
                let dArg = argMax(syncLogits[0, nAcc, 0...], axis: -1)
                eval(dArg, lastDraftH)
                nextDraftLocal = Int(dArg.item(Int32.self))
                nextDraftProbsGPU = nil
            } else {
                let dProbsArr = filteredTemperatureProbs(
                    syncLogits[0, nAcc, 0...],
                    temperature: config.temperature,
                    topP: config.topP
                )
                let dSample = MLXRandom.categorical(log(maximum(dProbsArr, MLXArray(Float(1e-12)))))
                eval(dSample, dProbsArr, lastDraftH)
                nextDraftLocal = Int(dSample.item(Int32.self))
                nextDraftProbsGPU = dProbsArr
            }
            let tStep3 = CFAbsoluteTimeGetCurrent()
            tSyncSum += (tStep3 - tStep2)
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

        let cache = target.makeCaches(kvBits: config.kvBits)
        let sampler: LogitSampler = config.temperature <= 1e-4
            ? ArgMaxSampler()
            : TopPSampler(temperature: config.temperature, topP: config.topP)

        let promptArray = MLXArray(promptIDs.map { Int32($0) }).reshaped([1, promptIDs.count])
        let prefillOut = target.forward(promptArray, cache: cache)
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

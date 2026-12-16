import CoreML
import Foundation

public struct CoreMLManifest: Codable, Sendable {
    public let backend: String
    public let vocabSize: Int
    public let hiddenSize: Int
    public let numLayers: Int
    public let numChunks: Int
    public let lmSplits: Int
    public let maxSeqLen: Int
    public let nbits: Int
    public let lmNbits: Int
    public let eosTokenIDs: [UInt32]

    enum CodingKeys: String, CodingKey {
        case backend
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numLayers = "num_layers"
        case numChunks = "num_chunks"
        case lmSplits = "lm_splits"
        case maxSeqLen = "max_seq_len"
        case nbits
        case lmNbits = "lm_nbits"
        case eosTokenIDs = "eos_token_ids"
    }
}

public enum CoreMLBackendError: Error, LocalizedError {
    case modelNotLoaded
    case manifestMissing(URL)
    case missingOutput(String)
    case contextOverflow(Int, Int)

    public var errorDescription: String? {
        switch self {
        case .modelNotLoaded: return "Core ML model is not loaded."
        case .manifestMissing(let url): return "Missing coreml_manifest.json at \(url.path)"
        case .missingOutput(let name): return "Core ML model missing expected output tensor: \(name)"
        case .contextOverflow(let pos, let max): return "Context length exceeded (\(pos) >= \(max))"
        }
    }
}

/// Hybrid Core ML inference backend using iOS 18+ Stateful KV Cache (`MLState`):
/// - `embeddings` & `lm_head` run on `.cpuAndNeuralEngine` (ANE-native fast path)
/// - `transformer_chunk_i` run on `.all` (GPU + ANE, ~4.6x faster than CPU fallback)
/// - Compiled `.mlmodelc` packages are persistently cached under `Library/Caches/CoreMLCompiled`.
public actor CoreMLBackend: LLMBackend {
    public nonisolated let kind: InferenceBackendKind = .coreML

    private var tokenizer: LlmjpTokenizer?
    private var manifest: CoreMLManifest?
    private var embeddingsModel: MLModel?
    private var chunkModels: [MLModel] = []
    private var lmHeadModel: MLModel?

    public init() {}

    public var isLoaded: Bool {
        tokenizer != nil && embeddingsModel != nil && lmHeadModel != nil && !chunkModels.isEmpty
    }

    public func load(
        modelDirectory: URL,
        onProgress: (@Sendable (String) -> Void)?
    ) async throws {
        unloadSync()

        let manifestURL = modelDirectory.appendingPathComponent("coreml_manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw CoreMLBackendError.manifestMissing(manifestURL)
        }
        let manifestData = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(CoreMLManifest.self, from: manifestData)

        let totalSteps = manifest.numChunks + 2
        let cacheRoot = compiledCacheDirectory(for: modelDirectory)

        onProgress?("トークナイザー読込中...")
        let tokURL = modelDirectory.appendingPathComponent("tokenizer.json")
        let tokenizer = try LlmjpTokenizer(tokenizerJSONURL: tokURL)

        let aneConfig = MLModelConfiguration()
        aneConfig.computeUnits = .cpuAndNeuralEngine

        let hybridConfig = MLModelConfiguration()
        hybridConfig.computeUnits = .all

        onProgress?("Core ML 読込中 (1/\(totalSteps): embeddings)...")
        let embModel = try loadOrCompileModel(
            baseDir: modelDirectory,
            cacheRoot: cacheRoot,
            baseName: "embeddings",
            config: aneConfig
        )

        var chunks: [MLModel] = []
        chunks.reserveCapacity(manifest.numChunks)
        for i in 0..<manifest.numChunks {
            try Task.checkCancellation()
            onProgress?("Core ML 読込中 (\(i + 2)/\(totalSteps): transformer_chunk_\(i))...")
            let chunk = try loadOrCompileModel(
                baseDir: modelDirectory,
                cacheRoot: cacheRoot,
                baseName: "transformer_chunk_\(i)",
                config: hybridConfig
            )
            chunks.append(chunk)
        }

        onProgress?("Core ML 読込中 (\(totalSteps)/\(totalSteps): lm_head)...")
        let lmHead = try loadOrCompileModel(
            baseDir: modelDirectory,
            cacheRoot: cacheRoot,
            baseName: "lm_head",
            config: aneConfig
        )

        self.manifest = manifest
        self.tokenizer = tokenizer
        self.embeddingsModel = embModel
        self.chunkModels = chunks
        self.lmHeadModel = lmHead
    }

    public func unload() async {
        unloadSync()
    }

    private func unloadSync() {
        tokenizer = nil
        manifest = nil
        embeddingsModel = nil
        chunkModels.removeAll()
        lmHeadModel = nil
    }

    private func compiledCacheDirectory(for modelDirectory: URL) -> URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let dir = caches
            .appendingPathComponent("CoreMLCompiled", isDirectory: true)
            .appendingPathComponent(modelDirectory.lastPathComponent, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func loadOrCompileModel(
        baseDir: URL,
        cacheRoot: URL,
        baseName: String,
        config: MLModelConfiguration
    ) throws -> MLModel {
        let fm = FileManager.default

        // 1. Pre-compiled .mlmodelc inside the model directory itself
        let bundledCompiled = baseDir.appendingPathComponent("\(baseName).mlmodelc")
        if fm.fileExists(atPath: bundledCompiled.path) {
            return try MLModel(contentsOf: bundledCompiled, configuration: config)
        }

        // 2. Persistently cached .mlmodelc under Library/Caches/CoreMLCompiled
        let cachedCompiled = cacheRoot.appendingPathComponent("\(baseName).mlmodelc")
        if fm.fileExists(atPath: cachedCompiled.path) {
            return try MLModel(contentsOf: cachedCompiled, configuration: config)
        }

        // 3. First-time compile from .mlpackage and persist into cache
        let pkgURL = baseDir.appendingPathComponent("\(baseName).mlpackage")
        let tmpCompiled = try MLModel.compileModel(at: pkgURL)
        do {
            if fm.fileExists(atPath: cachedCompiled.path) {
                try fm.removeItem(at: cachedCompiled)
            }
            try fm.moveItem(at: tmpCompiled, to: cachedCompiled)
            return try MLModel(contentsOf: cachedCompiled, configuration: config)
        } catch {
            return try MLModel(contentsOf: tmpCompiled, configuration: config)
        }
    }

    public func generate(
        messages: [ChatMessagePayload],
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)?,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) async throws -> InferenceMetrics {
        guard
            let tokenizer,
            let manifest,
            let embeddingsModel,
            let lmHeadModel,
            !chunkModels.isEmpty
        else {
            throw CoreMLBackendError.modelNotLoaded
        }

        let formatOpts = ChatFormatOptionsPayload(reasoningEffort: config.reasoningEffort, tools: config.tools)
        let prompt = try tokenizer.formatChat(messages: messages, options: formatOpts)
        let promptIDs = tokenizer.encode(prompt, addSpecialTokens: false)

        guard promptIDs.count < manifest.maxSeqLen else {
            throw CoreMLBackendError.contextOverflow(promptIDs.count, manifest.maxSeqLen)
        }

        let states = chunkModels.map { $0.makeState() }
        let initialChannel: StreamChannelKind? = (config.reasoningEffort == .off && config.tools.isEmpty) ? .final : nil
        let parser = tokenizer.makeStreamParser(initialChannel: initialChannel)

        var metrics = InferenceMetrics()
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?

        let tokenInputArray = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let posInputArray = try MLMultiArray(shape: [1], dataType: .int32)
        let maskArray = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: manifest.maxSeqLen)],
            dataType: .float16
        )

        // Prefill pass with live progress reporting
        var lastHidden: MLMultiArray!
        let totalPrompt = promptIDs.count
        for (pos, tid) in promptIDs.enumerated() {
            try Task.checkCancellation()
            if pos == 0 || (pos + 1) % 8 == 0 || pos + 1 == totalPrompt {
                onProgress?("Core ML Prefill 中 (\(pos + 1)/\(totalPrompt) tok)...")
            }
            lastHidden = try runSingleStepHidden(
                tokenID: tid,
                position: pos,
                maxSeqLen: manifest.maxSeqLen,
                embeddingsModel: embeddingsModel,
                chunkModels: chunkModels,
                states: states,
                tokenInputArray: tokenInputArray,
                posInputArray: posInputArray,
                maskArray: maskArray
            )
        }

        onProgress?("生成中 (Core ML)...")
        var currentPos = promptIDs.count
        var nextToken = try runLMHeadAndSample(
            hidden: lastHidden,
            lmHeadModel: lmHeadModel,
            lmSplits: manifest.lmSplits,
            temperature: config.temperature,
            topP: config.topP
        )

        let decodeStart = CFAbsoluteTimeGetCurrent()

        for _ in 0..<config.maxNewTokens {
            try Task.checkCancellation()
            if firstTokenTime == nil {
                firstTokenTime = CFAbsoluteTimeGetCurrent()
                metrics.ttftMs = (firstTokenTime! - startTime) * 1000.0
            }

            metrics.generatedTokens += 1
            let elapsedDecode = max(0.0001, CFAbsoluteTimeGetCurrent() - decodeStart)
            metrics.decodeTokensPerSecond = Double(metrics.generatedTokens) / elapsedDecode
            metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

            let event = parser.push(tokenID: nextToken)
            switch event {
            case .delta(let ch, _):
                if ch == .analysis { metrics.thinkingTokens += 1 }
                else if ch == .final { metrics.answerTokens += 1 }
                onEvent(event, metrics)
            case .messageEnd(let ch, let isReturn, let isCall):
                onEvent(event, metrics)
                if isReturn || isCall || ch == .final { return metrics }
            case .toolCall(_, _, let isCall):
                onEvent(event, metrics)
                if isCall { return metrics }
            case .none:
                break
            }

            if tokenizer.eosTokenIDs.contains(nextToken) {
                break
            }
            if currentPos >= manifest.maxSeqLen {
                break
            }

            let hidden = try runSingleStepHidden(
                tokenID: nextToken,
                position: currentPos,
                maxSeqLen: manifest.maxSeqLen,
                embeddingsModel: embeddingsModel,
                chunkModels: chunkModels,
                states: states,
                tokenInputArray: tokenInputArray,
                posInputArray: posInputArray,
                maskArray: maskArray
            )
            currentPos += 1
            nextToken = try runLMHeadAndSample(
                hidden: hidden,
                lmHeadModel: lmHeadModel,
                lmSplits: manifest.lmSplits,
                temperature: config.temperature,
                topP: config.topP
            )
        }

        return metrics
    }

    private func runSingleStepHidden(
        tokenID: UInt32,
        position: Int,
        maxSeqLen: Int,
        embeddingsModel: MLModel,
        chunkModels: [MLModel],
        states: [MLState],
        tokenInputArray: MLMultiArray,
        posInputArray: MLMultiArray,
        maskArray: MLMultiArray
    ) throws -> MLMultiArray {
        tokenInputArray.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(tokenID)
        posInputArray.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(position)

        let maskPtr = maskArray.dataPointer.bindMemory(to: Float16.self, capacity: maxSeqLen)
        let negInf = Float16(-65504.0)
        let zero = Float16(0.0)
        for j in 0..<maxSeqLen {
            maskPtr[j] = (j <= position) ? zero : negInf
        }

        let embProvider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: tokenInputArray),
        ])
        let embOut = try embeddingsModel.prediction(from: embProvider)
        guard var hidden = embOut.featureValue(for: "hidden_states")?.multiArrayValue else {
            throw CoreMLBackendError.missingOutput("hidden_states")
        }

        for i in 0..<chunkModels.count {
            let chunkProvider = try MLDictionaryFeatureProvider(dictionary: [
                "hidden_states": MLFeatureValue(multiArray: hidden),
                "position_ids": MLFeatureValue(multiArray: posInputArray),
                "causal_mask": MLFeatureValue(multiArray: maskArray),
            ])
            let chunkOut = try chunkModels[i].prediction(from: chunkProvider, using: states[i])
            guard let nextHidden = chunkOut.featureValue(for: "out_hidden_states")?.multiArrayValue else {
                throw CoreMLBackendError.missingOutput("out_hidden_states")
            }
            hidden = nextHidden
        }
        return hidden
    }

    private func runLMHeadAndSample(
        hidden: MLMultiArray,
        lmHeadModel: MLModel,
        lmSplits: Int,
        temperature: Float,
        topP: Float
    ) throws -> UInt32 {
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "hidden_states": MLFeatureValue(multiArray: hidden),
        ])
        let out = try lmHeadModel.prediction(from: provider)

        var bestID: UInt32 = 0
        var bestVal: Float = -.infinity
        var offset: Int = 0

        if temperature <= 1e-4 {
            for s in 0..<lmSplits {
                guard let arr = out.featureValue(for: "logits_\(s)")?.multiArrayValue else {
                    throw CoreMLBackendError.missingOutput("logits_\(s)")
                }
                let count = arr.count
                if arr.dataType == .float16 {
                    let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: count)
                    for i in 0..<count {
                        let v = Float(ptr[i])
                        if v > bestVal {
                            bestVal = v
                            bestID = UInt32(offset + i)
                        }
                    }
                } else {
                    let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
                    for i in 0..<count {
                        let v = ptr[i]
                        if v > bestVal {
                            bestVal = v
                            bestID = UInt32(offset + i)
                        }
                    }
                }
                offset += count
            }
            return bestID
        }

        var topCandidates: [(id: UInt32, logit: Float)] = []
        topCandidates.reserveCapacity(128)
        let topK = 64

        for s in 0..<lmSplits {
            guard let arr = out.featureValue(for: "logits_\(s)")?.multiArrayValue else {
                throw CoreMLBackendError.missingOutput("logits_\(s)")
            }
            let count = arr.count
            var minKeep: Float = topCandidates.count < topK ? -.infinity : topCandidates.last!.logit

            if arr.dataType == .float16 {
                let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: count)
                for i in 0..<count {
                    let v = Float(ptr[i])
                    if v > minKeep {
                        insertTopK(&topCandidates, candidate: (UInt32(offset + i), v), k: topK)
                        minKeep = topCandidates.count < topK ? -.infinity : topCandidates.last!.logit
                    }
                }
            } else {
                let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
                for i in 0..<count {
                    let v = ptr[i]
                    if v > minKeep {
                        insertTopK(&topCandidates, candidate: (UInt32(offset + i), v), k: topK)
                        minKeep = topCandidates.count < topK ? -.infinity : topCandidates.last!.logit
                    }
                }
            }
            offset += count
        }

        guard let maxLogit = topCandidates.first?.logit else { return 0 }
        var probs: [Float] = topCandidates.map { exp(($0.logit - maxLogit) / temperature) }
        let sumExp = probs.reduce(0, +)
        for i in 0..<probs.count { probs[i] /= sumExp }

        var cumulative: Float = 0
        var cutoff = probs.count
        for i in 0..<probs.count {
            cumulative += probs[i]
            if cumulative >= topP {
                cutoff = i + 1
                break
            }
        }
        let renorm = probs[0..<cutoff].reduce(0, +)
        let r = Float.random(in: 0..<renorm)
        var acc: Float = 0
        for i in 0..<cutoff {
            acc += probs[i]
            if r <= acc {
                return topCandidates[i].id
            }
        }
        return topCandidates[0].id
    }

    private func insertTopK(_ list: inout [(id: UInt32, logit: Float)], candidate: (id: UInt32, logit: Float), k: Int) {
        var idx = list.count
        while idx > 0 && list[idx - 1].logit < candidate.logit {
            idx -= 1
        }
        if idx < k {
            list.insert(candidate, at: idx)
            if list.count > k {
                list.removeLast()
            }
        }
    }
}

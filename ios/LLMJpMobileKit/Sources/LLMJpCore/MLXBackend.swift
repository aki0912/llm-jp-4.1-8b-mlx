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
/// Loads `LlamaModel` weights (including `mixed_3_6` per-layer quantization) directly via
/// `LLMTypeRegistry` + `loadWeights`, completely bypassing `swift-transformers` tokenizer
/// so our Rust `LlmjpTokenizer` + `HarmonyStreamParser` drives 100% of tokenization & Harmony.
public actor MLXBackend: LLMBackend {
    public nonisolated let kind: InferenceBackendKind = .mlx

    private var tokenizer: LlmjpTokenizer?
    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
    private var model: (any LanguageModel)?
    #endif

    public init() {}

    public var isLoaded: Bool {
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        return tokenizer != nil && model != nil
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

        let loadedModel = try await LLMTypeRegistry.shared.createModel(
            configuration: configData,
            modelType: baseConfig.modelType
        )
        try loadWeights(
            modelDirectory: modelDirectory,
            model: loadedModel,
            perLayerQuantization: baseConfig.perLayerQuantization
        )

        self.tokenizer = tokenizer
        self.model = loadedModel
        #else
        throw MLXBackendError.mlxNotLinked
        #endif
    }

    public func unload() async {
        tokenizer = nil
        #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
        model = nil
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
        guard let tokenizer, let model else {
            throw MLXBackendError.modelNotLoaded
        }
        onProgress?("MLX Prefill 中...")

        let formatOpts = ChatFormatOptionsPayload(reasoningEffort: config.reasoningEffort)
        let prompt = try tokenizer.formatChat(messages: messages, options: formatOpts)
        let promptIDs = tokenizer.encode(prompt, addSpecialTokens: false)

        let initialChannel: StreamChannelKind? = (config.reasoningEffort == .off) ? .final : nil
        let parser = tokenizer.makeStreamParser(initialChannel: initialChannel)

        var metrics = InferenceMetrics()
        metrics.promptTokens = promptIDs.count
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        let startTime = CFAbsoluteTimeGetCurrent()
        var firstTokenTime: CFAbsoluteTime?

        let cache = model.newCache(parameters: GenerateParameters(maxKVSize: 4096))
        let sampler: LogitSampler = config.temperature <= 1e-4
            ? ArgMaxSampler()
            : TopPSampler(temperature: config.temperature, topP: config.topP)

        // Prefill prompt tokens directly through MLX LlamaModel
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
        #else
        throw MLXBackendError.mlxNotLinked
        #endif
    }
}

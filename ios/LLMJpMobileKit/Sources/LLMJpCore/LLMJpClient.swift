import Foundation

/// High-level chunk emitted by `LLMJpClient.stream(...)` for ergonomic integration
/// into any iOS or macOS app.
public enum LLMJpStreamChunk: Sendable, Equatable {
    case thinking(String)
    case answer(String)
    case toolCall(String)
    case structuredToolCall(ToolCallPayload)
    case completed(InferenceMetrics)
}

/// High-level OSS facade for embedding `llm-jp-4.1-8b-thinking` in iOS & macOS apps
/// with a unified Swift AsyncStream API across MLX (Metal GPU) and Core ML (ANE).
///
/// Example:
/// ```swift
/// let client = LLMJpClient(backend: .mlx)
/// try await client.load(modelDirectory: modelURL)
/// for try await chunk in client.stream(prompt: "東京のおすすめを教えて", reasoning: .low) {
///     if case .answer(let text) = chunk { print(text, terminator: "") }
/// }
/// ```
public final class LLMJpClient: Sendable {
    public let backendKind: InferenceBackendKind
    private let backend: any LLMBackend

    public init(backend: InferenceBackendKind = .mlx) {
        self.backendKind = backend
        switch backend {
        case .mlx:
            self.backend = MLXBackend()
        case .coreML:
            self.backend = CoreMLBackend()
        }
    }

    public var isLoaded: Bool {
        get async { await backend.isLoaded }
    }

    public func load(modelDirectory: URL) async throws {
        try await backend.load(modelDirectory: modelDirectory)
    }

    public func unload() async {
        await backend.unload()
    }

    /// Pre-warms the Harmony system prompt prefix KV cache (MLX only) so even Turn 1 achieves sub-100 ms TTFT.
    public func prewarmSystemPrompt(
        reasoning: ReasoningEffort = .low,
        systemPrompt: String? = nil,
        tools: [ToolDefinitionPayload] = []
    ) async throws {
        if let mlx = backend as? MLXBackend {
            try await mlx.prewarmSystemPrompt(reasoning: reasoning, systemPrompt: systemPrompt, tools: tools)
        }
    }

    /// Clears the multi-turn prefix KV cache (MLX only), e.g. when switching threads or freeing memory.
    public func resetPrefixCache() async {
        if let mlx = backend as? MLXBackend {
            await mlx.resetPrefixCache()
        }
    }

    public func stream(
        prompt: String,
        systemPrompt: String? = nil,
        reasoning: ReasoningEffort = .low,
        temperature: Float = 0.6,
        maxNewTokens: Int = 1024
    ) -> AsyncThrowingStream<LLMJpStreamChunk, Error> {
        var msgs: [ChatMessagePayload] = []
        if let systemPrompt, !systemPrompt.isEmpty {
            msgs.append(ChatMessagePayload(role: "system", content: systemPrompt))
        }
        msgs.append(ChatMessagePayload(role: "user", content: prompt))
        return stream(
            messages: msgs,
            config: GenerationConfig(
                maxNewTokens: maxNewTokens,
                temperature: temperature,
                topP: 0.95,
                reasoningEffort: reasoning
            )
        )
    }

    public func stream(
        messages: [ChatMessagePayload],
        config: GenerationConfig = .init()
    ) -> AsyncThrowingStream<LLMJpStreamChunk, Error> {
        let backend = self.backend
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let finalMetrics = try await backend.generate(
                        messages: messages,
                        config: config
                    ) { event, _ in
                        switch event {
                        case .delta(let ch, let text):
                            switch ch {
                            case .analysis:
                                continuation.yield(.thinking(text))
                            case .final, .other:
                                continuation.yield(.answer(text))
                            case .commentary:
                                continuation.yield(.toolCall(text))
                            }
                        case .toolCall(let name, let arguments, _):
                            continuation.yield(.structuredToolCall(ToolCallPayload(name: name, arguments: arguments)))
                        case .messageEnd, .none:
                            break
                        }
                    }
                    continuation.yield(.completed(finalMetrics))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }
}

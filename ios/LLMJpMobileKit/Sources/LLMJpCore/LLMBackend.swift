import Foundation
import Darwin

public enum InferenceBackendKind: String, CaseIterable, Sendable, Identifiable {
    case mlx = "MLX (Metal GPU)"
    case coreML = "Core ML (ANE)"

    public var id: String { rawValue }

    public var storageKey: String {
        switch self {
        case .mlx: return "mlx"
        case .coreML: return "coreml"
        }
    }
}

public struct GenerationConfig: Sendable {
    var tuning = DuoTuning.production
    public var maxNewTokens: Int
    public var temperature: Float
    public var topP: Float
    /// Optional Top-K filtering (`<= 0` disables; matches HuggingFace / vLLM `generation_config.json`).
    public var topK: Int
    /// Optional Min-P filtering (`<= 0` disables; keeps `prob >= max_prob * minP`).
    public var minP: Float
    /// Optional repetition penalty (`<= 1.0` disables; exact HF/vLLM positive-divide / negative-multiply formula).
    public var repetitionPenalty: Float
    public var reasoningEffort: ReasoningEffort
    /// Adaptive KV when nil. iPhone Duo can retain a matching FP16 prefix below 4096
    /// tokens with enough headroom. Set 8 or 4 to force a quantized cache.
    public var kvBits: Int?
    /// Automatically enable bundled EAGLE-3 speculative decoding if `eagle3/` is present in model directory.
    public var useEagle3: Bool
    /// Optional fixed draft count K for EAGLE-3 (nil uses model default or adaptive policy).
    public var draftTokens: Int?
    /// Dynamically adapt EAGLE-3 draft count K up to 8 on iOS and 7 on macOS based on recent accepted tokens (default: true).
    public var adaptiveDraftK: Bool
    /// Use Hybrid EAGLE-3 Tree Attention (iOS: T8_331, macOS: T8_3211) for Greedy FP16 decode (default: true).
    public var useTreeAttention: Bool
    /// Reuse matching prompt prefix KV cache across multi-turn chats (default: true).
    public var reusePrefixCache: Bool
    /// Optional thinking token budget (`analysis` channel). When reached, forces a clean Harmony transition
    /// into `<|channel|>final<|message|>` (or `<|end|><|start|>assistant` when `allowToolsAfterThinkingBudget`
    /// is true and `tools` is non-empty) so the model finishes promptly (nil = unlimited).
    public var maxThinkingTokens: Int?
    /// Opt-in: when `maxThinkingTokens` triggers while `tools` is non-empty, inject only
    /// `<|end|><|start|>assistant` instead of forcing `<|channel|>final<|message|>` so the model
    /// can emit a Harmony `commentary` tool call or a `final` reply. Defaults to `false`.
    public var allowToolsAfterThinkingBudget: Bool
    /// Native Harmony function tool definitions exposed under `namespace functions`.
    public var tools: [ToolDefinitionPayload]

    public init(
        maxNewTokens: Int = 1024,
        temperature: Float = 0.6,
        topP: Float = 0.95,
        topK: Int = 0,
        minP: Float = 0.0,
        repetitionPenalty: Float = 1.0,
        reasoningEffort: ReasoningEffort = .low,
        kvBits: Int? = nil,
        useEagle3: Bool = true,
        draftTokens: Int? = nil,
        adaptiveDraftK: Bool = true,
        useTreeAttention: Bool = true,
        reusePrefixCache: Bool = true,
        maxThinkingTokens: Int? = nil,
        allowToolsAfterThinkingBudget: Bool = false,
        tools: [ToolDefinitionPayload] = []
    ) {
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.reasoningEffort = reasoningEffort
        self.kvBits = kvBits
        self.useEagle3 = useEagle3
        self.draftTokens = draftTokens
        self.adaptiveDraftK = adaptiveDraftK
        self.useTreeAttention = useTreeAttention
        self.reusePrefixCache = reusePrefixCache
        self.maxThinkingTokens = maxThinkingTokens
        self.allowToolsAfterThinkingBudget = allowToolsAfterThinkingBudget
        self.tools = tools
    }
}

public struct InferenceMetrics: Sendable, Equatable {
    public var effectiveKVWidth: Int = 0
    public var promptTokens: Int = 0
    public var generatedTokens: Int = 0
    public var thinkingTokens: Int = 0
    public var answerTokens: Int = 0
    public var ttftMs: Double = 0
    public var decodeTokensPerSecond: Double = 0
    public var memoryFootprintMB: Double = 0
    /// Average tokens produced per target verification step when EAGLE-3 is active (1.0 when disabled).
    public var eagle3TokensPerStep: Double = 1.0
    /// Draft token acceptance rate in [0, 1] when EAGLE-3 is active.
    public var eagle3AcceptRate: Double = 0
    /// Number of prompt prefix tokens reused from the multi-turn KV cache (0 on cold prefill).
    public var reusedPromptTokens: Int = 0

    public init() {}
}

public protocol LLMBackend: AnyObject, Sendable {
    var kind: InferenceBackendKind { get }
    var isLoaded: Bool { get async }

    func load(
        modelDirectory: URL,
        onProgress: (@Sendable (String) -> Void)?
    ) async throws
    func unload() async
    func generate(
        messages: [ChatMessagePayload],
        config: GenerationConfig,
        onProgress: (@Sendable (String) -> Void)?,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) async throws -> InferenceMetrics
}

public extension LLMBackend {
    func load(modelDirectory: URL) async throws {
        try await load(modelDirectory: modelDirectory, onProgress: nil)
    }

    func generate(
        messages: [ChatMessagePayload],
        config: GenerationConfig,
        onEvent: @escaping @Sendable (HarmonyStreamEvent, InferenceMetrics) -> Void
    ) async throws -> InferenceMetrics {
        try await generate(messages: messages, config: config, onProgress: nil, onEvent: onEvent)
    }
}

public enum MemoryMonitor {
    /// Returns current app physical footprint in MB (the exact metric iOS Jetsam monitors).
    public static func currentFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kerr == KERN_SUCCESS else { return 0 }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }

    /// Returns remaining Jetsam memory headroom in MB on iOS (`os_proc_available_memory`), or `nil` on macOS.
    public static func availableMemoryMB() -> Double? {
        #if os(iOS)
        return Double(os_proc_available_memory()) / (1024.0 * 1024.0)
        #else
        return nil
        #endif
    }
}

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
    public var maxNewTokens: Int
    public var temperature: Float
    public var topP: Float
    public var reasoningEffort: ReasoningEffort

    public init(
        maxNewTokens: Int = 1024,
        temperature: Float = 0.6,
        topP: Float = 0.95,
        reasoningEffort: ReasoningEffort = .low
    ) {
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.topP = topP
        self.reasoningEffort = reasoningEffort
    }
}

public struct InferenceMetrics: Sendable, Equatable {
    public var promptTokens: Int = 0
    public var generatedTokens: Int = 0
    public var thinkingTokens: Int = 0
    public var answerTokens: Int = 0
    public var ttftMs: Double = 0
    public var decodeTokensPerSecond: Double = 0
    public var memoryFootprintMB: Double = 0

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
}

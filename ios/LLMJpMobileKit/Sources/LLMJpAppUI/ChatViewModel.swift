import Foundation
import LLMJpCore
import SwiftUI

public struct DisplayChatMessage: Identifiable, Equatable, Sendable {
    public let id: UUID
    public var role: String
    public var content: String
    public var thinking: String
    public var isThinkingExpanded: Bool

    public init(
        id: UUID = UUID(),
        role: String,
        content: String,
        thinking: String = "",
        isThinkingExpanded: Bool = false
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.thinking = thinking
        self.isThinkingExpanded = isThinkingExpanded
    }
}

@MainActor
public final class ChatViewModel: ObservableObject {
    @Published public var messages: [DisplayChatMessage] = []
    @Published public var inputText: String = ""
    @Published public var selectedBackend: InferenceBackendKind = .mlx
    @Published public var reasoningEffort: ReasoningEffort = .low
    @Published public var temperature: Float = 0.6
    @Published public var isGenerating: Bool = false
    @Published public var isLoadingModel: Bool = false
    @Published public var loadedModelName: String?
    @Published public var statusMessage: String = "モデルフォルダを選択してください"
    @Published public var metrics: InferenceMetrics = .init()

    private let mlxBackend = MLXBackend()
    private let coreMLBackend = CoreMLBackend()
    private var generationTask: Task<Void, Never>?

    public init() {
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()
    }

    private var activeBackend: any LLMBackend {
        switch selectedBackend {
        case .mlx: return mlxBackend
        case .coreML: return coreMLBackend
        }
    }

    public func loadModel(from directoryURL: URL) {
        isLoadingModel = true
        statusMessage = "\(selectedBackend.rawValue) で読み込み中..."

        Task {
            defer { isLoadingModel = false }
            let access = directoryURL.startAccessingSecurityScopedResource()
            defer {
                if access { directoryURL.stopAccessingSecurityScopedResource() }
            }
            do {
                await mlxBackend.unload()
                await coreMLBackend.unload()
                try await activeBackend.load(modelDirectory: directoryURL)
                loadedModelName = directoryURL.lastPathComponent
                metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()
                statusMessage = "準備完了: \(directoryURL.lastPathComponent)"
            } catch {
                loadedModelName = nil
                statusMessage = "読込エラー: \(error.localizedDescription)"
            }
        }
    }

    public func send() {
        let trimmed = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating else { return }

        inputText = ""
        messages.append(DisplayChatMessage(role: "user", content: trimmed))
        let assistantMsg = DisplayChatMessage(role: "assistant", content: "", thinking: "")
        messages.append(assistantMsg)
        let assistantID = assistantMsg.id

        let payloadMessages = messages.dropLast().map {
            ChatMessagePayload(role: $0.role, content: $0.content)
        }
        let genConfig = GenerationConfig(
            maxNewTokens: 1024,
            temperature: temperature,
            topP: 0.95,
            reasoningEffort: reasoningEffort
        )
        let backend = activeBackend

        isGenerating = true
        statusMessage = "生成中 (\(selectedBackend.rawValue))..."

        generationTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isGenerating = false
            }
            do {
                let finalMetrics = try await backend.generate(
                    messages: payloadMessages,
                    config: genConfig
                ) { [weak self] event, liveMetrics in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.metrics = liveMetrics
                        guard let idx = self.messages.firstIndex(where: { $0.id == assistantID }) else {
                            return
                        }
                        if case .delta(let ch, let text) = event {
                            switch ch {
                            case .analysis:
                                self.messages[idx].thinking.append(text)
                            case .final, .commentary, .other:
                                self.messages[idx].content.append(text)
                            }
                        }
                    }
                }
                self.metrics = finalMetrics
                self.statusMessage = String(
                    format: "完了 (%.1f tok/s · TTFT %.0f ms)",
                    finalMetrics.decodeTokensPerSecond,
                    finalMetrics.ttftMs
                )
            } catch is CancellationError {
                self.statusMessage = "停止しました"
            } catch {
                self.statusMessage = "推論エラー: \(error.localizedDescription)"
            }
        }
    }

    public func stop() {
        generationTask?.cancel()
        generationTask = nil
    }

    public func clearChat() {
        stop()
        messages.removeAll()
    }
}

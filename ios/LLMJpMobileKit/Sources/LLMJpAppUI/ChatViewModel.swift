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

/// Persists per-backend model folder locations across launches using both
/// app-container relative names (resilient to iOS sandbox UUID changes) and
/// security-scoped bookmarks for external folders.
@MainActor
private enum SavedModelStore {
    private static let defaults = UserDefaults.standard
    private static let lastBackendKey = "llmjp.lastSelectedBackend"

    private static func folderNameKey(_ kind: InferenceBackendKind) -> String {
        "llmjp.savedFolderName.\(kind.storageKey)"
    }

    private static func bookmarkKey(_ kind: InferenceBackendKind) -> String {
        "llmjp.savedBookmark.\(kind.storageKey)"
    }

    private static func pathKey(_ kind: InferenceBackendKind) -> String {
        "llmjp.savedPath.\(kind.storageKey)"
    }

    static var lastSelectedBackend: InferenceBackendKind {
        get {
            guard
                let raw = defaults.string(forKey: lastBackendKey),
                let kind = InferenceBackendKind.allCases.first(where: { $0.storageKey == raw })
            else {
                return .mlx
            }
            return kind
        }
        set {
            defaults.set(newValue.storageKey, forKey: lastBackendKey)
        }
    }

    static func save(url: URL, for kind: InferenceBackendKind) {
        defaults.set(url.path, forKey: pathKey(kind))

        if let docs = documentsDirectory(), url.standardizedFileURL.path.hasPrefix(docs.standardizedFileURL.path) {
            defaults.set(url.lastPathComponent, forKey: folderNameKey(kind))
        } else {
            defaults.removeObject(forKey: folderNameKey(kind))
        }

        #if os(macOS)
        let options: URL.BookmarkCreationOptions = [.withSecurityScope]
        #else
        let options: URL.BookmarkCreationOptions = []
        #endif
        if let bookmark = try? url.bookmarkData(options: options, includingResourceValuesForKeys: nil, relativeTo: nil) {
            defaults.set(bookmark, forKey: bookmarkKey(kind))
        }
    }

    static func resolve(for kind: InferenceBackendKind) -> URL? {
        let fm = FileManager.default

        // 1. Prefer app Documents container relative name (survives iOS container UUID changes)
        if let name = defaults.string(forKey: folderNameKey(kind)),
           let docs = documentsDirectory()
        {
            let candidate = docs.appendingPathComponent(name, isDirectory: true)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }

        // 2. Security-scoped bookmark (external folders picked via Files / Finder)
        if let data = defaults.data(forKey: bookmarkKey(kind)) {
            var isStale = false
            #if os(macOS)
            let options: URL.BookmarkResolutionOptions = [.withSecurityScope]
            #else
            let options: URL.BookmarkResolutionOptions = []
            #endif
            if let url = try? URL(resolvingBookmarkData: data, options: options, relativeTo: nil, bookmarkDataIsStale: &isStale) {
                if isStale {
                    save(url: url, for: kind)
                }
                return url
            }
        }

        // 3. Direct path fallback
        if let path = defaults.string(forKey: pathKey(kind)), fm.fileExists(atPath: path) {
            return URL(fileURLWithPath: path, isDirectory: true)
        }

        // 4. Auto-discover matching model inside app Documents directory
        if let autoFound = autoDiscoverInDocuments(for: kind) {
            save(url: autoFound, for: kind)
            return autoFound
        }

        return nil
    }

    static func displayName(for kind: InferenceBackendKind) -> String? {
        resolve(for: kind)?.lastPathComponent
    }

    private static func documentsDirectory() -> URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
    }

    private static func autoDiscoverInDocuments(for kind: InferenceBackendKind) -> URL? {
        guard let docs = documentsDirectory() else { return nil }
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: docs,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }

        let sorted = entries.sorted { a, b in
            let aHasE3 = fm.fileExists(atPath: a.appendingPathComponent("eagle3/eagle3_config.json").path)
            let bHasE3 = fm.fileExists(atPath: b.appendingPathComponent("eagle3/eagle3_config.json").path)
            if aHasE3 != bHasE3 { return aHasE3 }
            return a.lastPathComponent < b.lastPathComponent
        }
        for dir in sorted {
            guard (try? dir.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
                continue
            }
            let hasCoreMLManifest = fm.fileExists(atPath: dir.appendingPathComponent("coreml_manifest.json").path)
            let hasMLXManifest = fm.fileExists(atPath: dir.appendingPathComponent("mobile_manifest.json").path)
            let hasConfig = fm.fileExists(atPath: dir.appendingPathComponent("config.json").path)

            switch kind {
            case .coreML:
                if hasCoreMLManifest { return dir }
            case .mlx:
                if hasMLXManifest || (hasConfig && !hasCoreMLManifest) { return dir }
            }
        }
        return nil
    }
}

@MainActor
public final class ChatViewModel: ObservableObject {
    @Published public var messages: [DisplayChatMessage] = []
    @Published public var inputText: String = ""
    @Published public var selectedBackend: InferenceBackendKind
    @Published public var reasoningEffort: ReasoningEffort = .low
    @Published public var temperature: Float = 0.6
    @Published public var isGenerating: Bool = false
    @Published public var isLoadingModel: Bool = false
    @Published public var loadedModelName: String?
    @Published public var savedModelNames: [InferenceBackendKind: String] = [:]
    @Published public var statusMessage: String = "モデルを確認中..."
    @Published public var metrics: InferenceMetrics = .init()

    private let mlxBackend = MLXBackend()
    private let coreMLBackend = CoreMLBackend()
    private var generationTask: Task<Void, Never>?
    private var loadTask: Task<Void, Never>?
    private var activeSecurityScopedURL: URL?

    public init() {
        let initial = SavedModelStore.lastSelectedBackend
        self.selectedBackend = initial
        self.metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()
        refreshSavedModelNames()

        // Automatically load saved (or Documents-discovered) model on launch
        Task { [weak self] in
            await self?.activateBackend(initial)
        }
    }

    private func backend(for kind: InferenceBackendKind) -> any LLMBackend {
        switch kind {
        case .mlx: return mlxBackend
        case .coreML: return coreMLBackend
        }
    }

    private var activeBackend: any LLMBackend {
        backend(for: selectedBackend)
    }

    public func refreshSavedModelNames() {
        var names: [InferenceBackendKind: String] = [:]
        for kind in InferenceBackendKind.allCases {
            if let name = SavedModelStore.displayName(for: kind) {
                names[kind] = name
            }
        }
        savedModelNames = names
    }

    public func onBackendChanged(_ newBackend: InferenceBackendKind) {
        SavedModelStore.lastSelectedBackend = newBackend
        Task { [weak self] in
            await self?.activateBackend(newBackend)
        }
    }

    public func activateBackend(_ kind: InferenceBackendKind) async {
        stop()
        loadTask?.cancel()
        loadTask = nil

        // Unload previous backend first to free RAM on 12GB iPhone
        await mlxBackend.unload()
        await coreMLBackend.unload()
        releaseSecurityScopedAccess()
        loadedModelName = nil
        metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()

        refreshSavedModelNames()
        guard let savedURL = SavedModelStore.resolve(for: kind) else {
            statusMessage = "\(kind.rawValue) のモデルフォルダを右上から選択してください"
            return
        }

        loadModel(from: savedURL, for: kind, persistSelection: false)
    }

    public func loadModel(from directoryURL: URL) {
        loadModel(from: directoryURL, for: selectedBackend, persistSelection: true)
    }

    private func loadModel(
        from directoryURL: URL,
        for kind: InferenceBackendKind,
        persistSelection: Bool
    ) {
        stop()
        loadTask?.cancel()

        isLoadingModel = true
        loadedModelName = nil
        statusMessage = "\(kind.rawValue) で読み込み準備中..."

        if persistSelection {
            SavedModelStore.save(url: directoryURL, for: kind)
            refreshSavedModelNames()
        }

        let targetBackend = backend(for: kind)

        loadTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isLoadingModel = false
            }

            await self.mlxBackend.unload()
            await self.coreMLBackend.unload()
            self.releaseSecurityScopedAccess()

            if directoryURL.startAccessingSecurityScopedResource() {
                self.activeSecurityScopedURL = directoryURL
            }

            do {
                try await targetBackend.load(modelDirectory: directoryURL) { [weak self] progressMsg in
                    Task { @MainActor [weak self] in
                        self?.statusMessage = progressMsg
                    }
                }
                try Task.checkCancellation()
                if kind == .mlx {
                    try? await self.mlxBackend.prewarmSystemPrompt(reasoning: self.reasoningEffort)
                }
                self.loadedModelName = directoryURL.lastPathComponent
                self.metrics.memoryFootprintMB = MemoryMonitor.currentFootprintMB()
                let label: String
                if kind == .mlx, await self.mlxBackend.hasEagle3Loaded {
                    label = "MLX + EAGLE-3"
                } else {
                    label = kind.rawValue
                }
                self.statusMessage = "準備完了 (\(label)): \(directoryURL.lastPathComponent)"
            } catch is CancellationError {
                self.statusMessage = "読込をキャンセルしました"
            } catch {
                self.loadedModelName = nil
                self.statusMessage = "読込エラー: \(error.localizedDescription)"
            }
        }
    }

    private func releaseSecurityScopedAccess() {
        if let url = activeSecurityScopedURL {
            url.stopAccessingSecurityScopedResource()
            activeSecurityScopedURL = nil
        }
    }

    public func send() {
        let trimmed = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating, !isLoadingModel else { return }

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
        statusMessage = "推論開始 (\(selectedBackend.rawValue))..."

        generationTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.isGenerating = false
            }
            do {
                let finalMetrics = try await backend.generate(
                    messages: payloadMessages,
                    config: genConfig,
                    onProgress: { [weak self] progressMsg in
                        Task { @MainActor [weak self] in
                            self?.statusMessage = progressMsg
                        }
                    }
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
        Task { [mlxBackend] in
            await mlxBackend.resetPrefixCache()
        }
    }
}

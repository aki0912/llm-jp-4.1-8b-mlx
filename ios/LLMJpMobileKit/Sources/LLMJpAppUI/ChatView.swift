import LLMJpCore
import SwiftUI
import UniformTypeIdentifiers

public struct ChatView: View {
    @StateObject private var vm = ChatViewModel()
    @State private var showingFolderPicker = false

    public init() {}

    public var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                benchmarkHUD
                Divider()
                controlsBar
                Divider()
                messageList
                Divider()
                inputBar
            }
            .navigationTitle("LLM-jp 4.1 Mobile")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItemGroup(placement: .automatic) {
                    Button {
                        showingFolderPicker = true
                    } label: {
                        Label("モデル変更", systemImage: "folder")
                    }
                    .disabled(vm.isGenerating)

                    Button(role: .destructive) {
                        vm.clearChat()
                    } label: {
                        Label("クリア", systemImage: "trash")
                    }
                }
            }
            .fileImporter(
                isPresented: $showingFolderPicker,
                allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let url = urls.first {
                    vm.loadModel(from: url)
                }
            }
            .onChange(of: vm.selectedBackend) { _, newBackend in
                vm.onBackendChanged(newBackend)
            }
        }
    }

    private var benchmarkHUD: some View {
        HStack(spacing: 12) {
            metricPill(title: "Speed", value: String(format: "%.1f t/s", vm.metrics.decodeTokensPerSecond))
            metricPill(title: "TTFT", value: String(format: "%.0f ms", vm.metrics.ttftMs))
            metricPill(title: "RAM", value: String(format: "%.0f MB", vm.metrics.memoryFootprintMB))
            metricPill(title: "Think/Ans", value: "\(vm.metrics.thinkingTokens)/\(vm.metrics.answerTokens)")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial)
    }

    private func metricPill(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.monospacedDigit().bold())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var controlsBar: some View {
        VStack(spacing: 6) {
            HStack {
                Picker("Backend", selection: $vm.selectedBackend) {
                    ForEach(InferenceBackendKind.allCases) { kind in
                        Text(kind.rawValue).tag(kind)
                    }
                }
                .pickerStyle(.segmented)
                .disabled(vm.isGenerating)
            }
            HStack {
                Text("思考:")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Reasoning", selection: $vm.reasoningEffort) {
                    ForEach(ReasoningEffort.allCases) { eff in
                        Text(eff.displayName).tag(eff)
                    }
                }
                .pickerStyle(.segmented)
            }
            HStack(spacing: 6) {
                if vm.isLoadingModel || vm.isGenerating {
                    ProgressView()
                        .controlSize(.mini)
                }
                Text(vm.statusMessage)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                if let saved = vm.savedModelNames[vm.selectedBackend], vm.loadedModelName == nil, !vm.isLoadingModel {
                    Button("再読込") {
                        Task { await vm.activateBackend(vm.selectedBackend) }
                    }
                    .font(.caption2)
                    .accessibilityHint(saved)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach($vm.messages) { $msg in
                        messageBubble($msg)
                            .id(msg.id)
                    }
                }
                .padding(12)
            }
            .onChange(of: vm.messages.last?.content) {
                if let lastID = vm.messages.last?.id {
                    proxy.scrollTo(lastID, anchor: .bottom)
                }
            }
        }
    }

    private func messageBubble(_ msg: Binding<DisplayChatMessage>) -> some View {
        let isUser = msg.wrappedValue.role == "user"
        return VStack(alignment: isUser ? .trailing : .leading, spacing: 6) {
            if !isUser && !msg.wrappedValue.thinking.isEmpty {
                DisclosureGroup(
                    isExpanded: msg.isThinkingExpanded,
                    content: {
                        Text(msg.wrappedValue.thinking)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                            .background(Color.secondary.opacity(0.08))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                    },
                    label: {
                        Label("思考プロセス (\(msg.wrappedValue.thinking.count)文字)", systemImage: "brain")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                )
            }

            if !msg.wrappedValue.content.isEmpty || isUser {
                Text(msg.wrappedValue.content)
                    .textSelection(.enabled)
                    .padding(10)
                    .background(isUser ? Color.accentColor.opacity(0.18) : Color.secondary.opacity(0.12))
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            }
        }
        .frame(maxWidth: .infinity, alignment: isUser ? .trailing : .leading)
    }

    private var inputBar: some View {
        HStack(spacing: 8) {
            TextField("メッセージを入力...", text: $vm.inputText, axis: .vertical)
                .lineLimit(1...5)
                .textFieldStyle(.roundedBorder)

            if vm.isGenerating {
                Button {
                    vm.stop()
                } label: {
                    Image(systemName: "stop.circle.fill")
                        .font(.title2)
                        .foregroundStyle(.red)
                }
            } else {
                Button {
                    vm.send()
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.title2)
                }
                .disabled(
                    vm.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || vm.loadedModelName == nil
                        || vm.isLoadingModel
                )
            }
        }
        .padding(10)
    }
}

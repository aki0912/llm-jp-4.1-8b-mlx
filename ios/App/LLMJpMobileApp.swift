import LLMJpAppUI
import LLMJpCore
import SwiftUI

@main
struct LLMJpMobileApp: App {
    private let isBenchmarkMode = CommandLine.arguments.contains("--benchmark")

    var body: some Scene {
        WindowGroup {
            if isBenchmarkMode {
                Text("Running on-device benchmark...")
                    .font(.caption.monospaced())
                    .padding()
                    .task {
                        await OnDeviceBenchmarkRunner.runInDocuments()
                        exit(0)
                    }
            } else {
                ChatView()
            }
        }
    }
}

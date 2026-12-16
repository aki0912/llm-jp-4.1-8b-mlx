import LLMJpAppUI
import LLMJpCore
import SwiftUI

@main
struct LLMJpMobileApp: App {
    private let isBenchmarkMode = CommandLine.arguments.contains("--benchmark")
    private let isTuneMode = CommandLine.arguments.contains("--tune-iphone")

    var body: some Scene {
        WindowGroup {
            if isBenchmarkMode || isTuneMode {
                Text(isTuneMode ? "Running iPhone tuning sweep..." : "Running on-device benchmark...")
                    .font(.caption.monospaced())
                    .padding()
                    .task {
                        if isTuneMode {
                            await OnDeviceBenchmarkRunner.runIphoneTuneSweep()
                        } else {
                            await OnDeviceBenchmarkRunner.runInDocuments()
                        }
                        exit(0)
                    }
            } else {
                ChatView()
            }
        }
    }
}

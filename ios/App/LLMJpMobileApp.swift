import LLMJpAppUI
import LLMJpCore
import SwiftUI

@main
struct LLMJpMobileApp: App {
    private let isBenchmarkMode = CommandLine.arguments.contains("--benchmark")
    private let isTuneMode = CommandLine.arguments.contains("--tune-iphone")

    private let duoSuite = CommandLine.arguments.first { $0.hasPrefix("--duo=") }

    var body: some Scene {
        WindowGroup {
            if isBenchmarkMode || isTuneMode || duoSuite != nil {
                Text(isTuneMode ? "Running iPhone tuning sweep..." : "Running on-device benchmark...")
                    .font(.caption.monospaced())
                    .padding()
                    .task {
                        #if os(iOS)
                        UIApplication.shared.isIdleTimerDisabled = true
                        #endif
                        if let duoSuite {
                            await OnDeviceBenchmarkRunner.runDuo(String(duoSuite.dropFirst(6)))
                        } else if isTuneMode {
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

// swift-tools-version: 6.0
import Foundation
import PackageDescription

// MLX Swift is enabled by default for OSS / Xcode consumers.
// Set DISABLE_MLX_SWIFT=1 for offline/CoreML-only builds.
let enableMLX = ProcessInfo.processInfo.environment["DISABLE_MLX_SWIFT"] != "1"

var packageDeps: [Package.Dependency] = []
var coreTargetDeps: [Target.Dependency] = [
    .target(name: "LlmjpTokenizerFFI"),
]

if enableMLX {
    packageDeps.append(
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "2.25.0")
    )
    coreTargetDeps.append(contentsOf: [
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
    ])
}

let package = Package(
    name: "LLMJpMobileKit",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(name: "LLMJpCore", targets: ["LLMJpCore"]),
        .library(name: "LLMJpAppUI", targets: ["LLMJpAppUI"]),
    ],
    dependencies: packageDeps,
    targets: [
        .binaryTarget(
            name: "LlmjpTokenizerFFI",
            path: "../../rust/xcframeworks/LlmjpTokenizerFFI.xcframework"
        ),
        .target(
            name: "LLMJpCore",
            dependencies: coreTargetDeps,
            path: "Sources/LLMJpCore"
        ),
        .target(
            name: "LLMJpAppUI",
            dependencies: ["LLMJpCore"],
            path: "Sources/LLMJpAppUI"
        ),
        .testTarget(
            name: "LLMJpCoreTests",
            dependencies: ["LLMJpCore"],
            path: "Tests/LLMJpCoreTests"
        ),
    ]
)

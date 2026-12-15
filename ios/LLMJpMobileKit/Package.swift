// swift-tools-version: 6.0
import Foundation
import PackageDescription

// Set USE_MLX_SWIFT=1 when resolving with network access (or inside Xcode) to pull apple/mlx-swift-lm.
let enableMLX = ProcessInfo.processInfo.environment["USE_MLX_SWIFT"] == "1"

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

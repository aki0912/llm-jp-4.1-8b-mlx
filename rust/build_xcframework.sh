#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CRATE_DIR="$SCRIPT_DIR/llmjp-tokenizer"
OUT_DIR="$SCRIPT_DIR/xcframeworks"
XCFRAMEWORK="$OUT_DIR/LlmjpTokenizerFFI.xcframework"

export PATH="$HOME/.cargo/bin:$PATH"

echo "=== Building Rust static libraries for macOS, iOS, and iOS Simulator ==="
cargo build --offline --manifest-path "$CRATE_DIR/Cargo.toml" --release --target aarch64-apple-darwin
cargo build --offline --manifest-path "$CRATE_DIR/Cargo.toml" --release --target aarch64-apple-ios
cargo build --offline --manifest-path "$CRATE_DIR/Cargo.toml" --release --target aarch64-apple-ios-sim

rm -rf "$XCFRAMEWORK"
mkdir -p "$OUT_DIR"

echo "=== Creating XCFramework ==="
xcodebuild -create-xcframework \
  -library "$CRATE_DIR/target/aarch64-apple-darwin/release/libllmjp_tokenizer.a" \
  -headers "$CRATE_DIR/include" \
  -library "$CRATE_DIR/target/aarch64-apple-ios/release/libllmjp_tokenizer.a" \
  -headers "$CRATE_DIR/include" \
  -library "$CRATE_DIR/target/aarch64-apple-ios-sim/release/libllmjp_tokenizer.a" \
  -headers "$CRATE_DIR/include" \
  -output "$XCFRAMEWORK"

echo "Done: $XCFRAMEWORK"

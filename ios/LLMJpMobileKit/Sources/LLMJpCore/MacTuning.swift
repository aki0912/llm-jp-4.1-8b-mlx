import Foundation

/// macOS-only inference tuning optimized for long-context, multi-turn agentic workloads
/// such as FT-LLM 2027 / Terminal-Bench 2.1.
///
/// iOS / iPhone Duo chatbot defaults remain completely isolated in `DuoTuning` and `#if os(iOS)` paths.
struct MacTuning: Sendable, Equatable {
    /// Metal allocator cache limit in MB, scaled to system RAM.
    let metalCacheLimitMB: Int
    /// Maximum prompt length (tokens) that stays in FP16 KV (Fused Flash Attention)
    /// before transitioning to 8-bit KV with lossless prefix conversion.
    let fp16KVMaxTokens: Int
    /// Physical footprint safety ceiling (MB) before falling back to 8-bit KV.
    let fp16KVFootprintLimitMB: Double
    /// Prefill chunk size in tokens (1024 won M3 Pro sweep for cold + delta prefill).
    let prefillChunkSize: Int
    /// Maximum KV cache offset (tokens) at which Hybrid EAGLE-3 Tree Attention is allowed.
    /// Above this length, explicit Bool tree masks underperform `.causal` linear Flash Attention.
    let treeMaxContextOffset: Int
    /// KV cache block allocation granularity (tokens) for `EagleTreeKVCache` on macOS.
    let kvCacheStep: Int

    static func forPhysicalMemoryBytes(_ bytes: UInt64) -> MacTuning {
        let gib = bytes / (1024 * 1024 * 1024)
        if gib >= 32 {
            // 32–36+ GB Macs (e.g., M3 Pro 36 GB): 32K FP16 KV is ~4.0 GB (total RAM ~9–11 GB).
            return MacTuning(
                metalCacheLimitMB: 2048,
                fp16KVMaxTokens: 32_768,
                fp16KVFootprintLimitMB: Double(gib) * 1024.0 * 0.60,
                prefillChunkSize: 1024,
                treeMaxContextOffset: 2048,
                kvCacheStep: 1024
            )
        } else if gib >= 16 {
            return MacTuning(
                metalCacheLimitMB: 1024,
                fp16KVMaxTokens: 16_384,
                fp16KVFootprintLimitMB: Double(gib) * 1024.0 * 0.55,
                prefillChunkSize: 1024,
                treeMaxContextOffset: 2048,
                kvCacheStep: 1024
            )
        } else {
            return MacTuning(
                metalCacheLimitMB: 512,
                fp16KVMaxTokens: 4_096,
                fp16KVFootprintLimitMB: 5400.0,
                prefillChunkSize: 512,
                treeMaxContextOffset: 2048,
                kvCacheStep: 512
            )
        }
    }

    static let current: MacTuning = forPhysicalMemoryBytes(ProcessInfo.processInfo.physicalMemory)

    /// Initial adaptive EAGLE-3 draft count `K` for a given starting prompt length.
    func initialAdaptiveK(promptLength: Int, maxK: Int) -> Int {
        if promptLength >= 2048 {
            return min(maxK, 2)
        }
        return min(maxK, 4)
    }

    /// Context-aware adaptive EAGLE-3 draft count `K` for Apple Silicon macOS (Greedy & Stochastic).
    ///
    /// On M3 Pro, verification cost per extra draft token increases sharply at long KV lengths
    /// (~10–12 ms per extra token at 17K context), while remaining nearly flat below 2K up to M=8 (K=7).
    /// Lowering the floor to K=2 at long context yields +29% (4K) to +62% (17K) decode speedup,
    /// while still expanding K on high-acceptance code/bash/JSON bursts (`accepted == currentK`).
    func nextAdaptiveK(
        currentK: Int,
        accepted: Int,
        ema: Double,
        contextOffset: Int,
        maxK: Int
    ) -> Int {
        if contextOffset >= 6144 {
            // Very long context (6K–32K): each extra draft token costs ~8–12 ms/step.
            // Stay at K=2 during reasoning; expand only on sustained high-acceptance bursts.
            let ceiling = min(maxK, 5)
            if accepted == currentK {
                return min(ceiling, currentK + 1)
            }
            if ema >= 3.2 { return min(ceiling, 4) }
            if ema >= 2.2 { return min(ceiling, 3) }
            return 2
        } else if contextOffset >= 2048 {
            // Mid context (2K–6K): K=2 wins at ~20–35% acc; expand up to K=6 on code bursts.
            let ceiling = min(maxK, 6)
            if accepted == currentK {
                return min(ceiling, currentK + 2)
            }
            if ema >= 3.4 { return min(ceiling, 5) }
            if ema >= 2.4 { return min(ceiling, 4) }
            if ema >= 1.7 { return min(ceiling, 3) }
            return 2
        } else {
            // Short context (<2K): M=8 verify is nearly flat; keep high burst headroom up to K=7.
            if accepted == currentK {
                return min(maxK, currentK + 2)
            }
            if ema >= 3.4 { return maxK }
            if ema >= 2.3 { return min(maxK, 5) }
            if ema >= 1.4 { return min(maxK, 4) }
            return min(maxK, 3)
        }
    }
}

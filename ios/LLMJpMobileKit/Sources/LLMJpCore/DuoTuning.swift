import Foundation

/// Internal overrides for paired device runs. The app uses the validated defaults.
struct DuoTuning: Sendable {
    enum Draft: String, Sendable {
        case baseline, short, single, timed
    }
    var draft: Draft = .baseline
    var kvLimit = 2048
    var convertPrefix = false
    var chunk = 512

    static let baseline = DuoTuning()
    static let production: DuoTuning = {
        #if os(iOS) && !targetEnvironment(simulator)
        var system = utsname()
        guard uname(&system) == 0 else { return baseline }
        let model = withUnsafeBytes(of: &system.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
        if model == "iPhone19,4" {
            return DuoTuning(kvLimit: 4096, convertPrefix: true)
        }
        #endif
        return baseline
    }()

    // 32 layers × K/V × 8 KV heads × 128 elements × 2 bytes.
    // Reserve another allocation block and room for activations during growth.
    func canExtend(prompt: Int, reuse: Int, budget: Int, available: Double?, footprint: Double) -> Bool {
        guard prompt >= 2048, prompt < kvLimit, reuse >= 1024,
              let available, available >= 1200, footprint > 0, footprint <= 5400 else { return false }
        let growth = (Double(max(0, prompt - reuse)) + Double(max(budget, 0)) + 256) / 8
        let transient = growth + Double(reuse) / 8
        return available - growth >= 1024 && available - transient >= 640 && footprint + growth <= 5400
    }

    func canConvert(reuse: Int, available: Double?, footprint: Double) -> Bool {
        guard convertPrefix, (1024...4096).contains(reuse), let available, available >= 1200,
              footprint > 0, footprint <= 5400 else { return false }
        // KV8 + affine metadata + at most one extra 256-token block during conversion.
        let extra = Double(reuse + 256) / 16 * 1.0625
        return available - extra >= 896 && footprint + extra <= 5400
    }
}

/// Only changes the number of speculative proposals. The target still verifies each proposal.
struct DuoDraftController {
    private struct Phase {
        var costs = [Double](repeating: 0, count: 9)
        var acceptance = 0.6
    }
    private var phases = [Phase(), Phase()]

    mutating func next(_ mode: DuoTuning.Draft, k: Int, accepted: Int, ema: Double,
                       analysis: Bool, seconds: Double, fallback: Int, ceiling: Int) -> Int {
        switch mode {
        case .baseline: return fallback
        case .single, .short:
            if accepted == k { return min(ceiling, k + 2) }
            if ema < 0.65 && mode == .single { return 1 }
            if ema < 1.3 { return 2 }
            if ema < 2.2 { return 3 }
            return fallback
        case .timed:
            let i = analysis ? 1 : 0
            let previous = phases[i].costs[k]
            phases[i].costs[k] = previous == 0 ? seconds : 0.75 * previous + 0.25 * seconds
            // Rejection observes only the accepted prefix and the first miss.
            let fraction = Double(accepted) / Double(min(k, accepted + 1))
            phases[i].acceptance = 0.7 * phases[i].acceptance + 0.3 * fraction
            let p = phases[i].acceptance
            var best = fallback
            var bestRate = 0.0
            var expected = 1.0
            var probability = 1.0
            for count in 1...ceiling {
                probability *= p
                expected += probability
                // Interpolate unobserved costs from the last full step.
                let measured = phases[i].costs[count]
                let estimate = phases[i].costs[k] * Double(16 + count) / Double(16 + k)
                let rate = expected / max(0.0001, measured > 0 ? measured : estimate)
                if rate > bestRate { bestRate = rate; best = count }
            }
            return best
        }
    }
}

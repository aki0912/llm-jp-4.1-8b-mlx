import Testing
@testable import LLMJpCore

struct DuoTuningTests {
    @Test
    func extensionRequiresPrefixAndHeadroom() {
        let policy = DuoTuning(kvLimit: 4096)
        func eligible(_ n: Int, prefix: Int = 1800, budget: Int = 1024,
                      available: Double? = 1500, footprint: Double = 4600) -> Bool {
            policy.canExtend(prompt: n, reuse: prefix, budget: budget,
                             available: available, footprint: footprint)
        }
        #expect(eligible(2048))
        #expect(eligible(3200))
        #expect(!eligible(4096))
        #expect(!eligible(2100, prefix: 1023))
        #expect(!eligible(2100, available: nil))
        #expect(!eligible(2100, available: 1199))
        #expect(!eligible(2100, footprint: 5399))
        #expect(!eligible(2100, budget: 8192))
        #expect(!DuoTuning.baseline.canExtend(prompt: 2048, reuse: 1800, budget: 64,
                                             available: 1700, footprint: 4600))
    }

    @Test
    func draftControllerStaysWithinBounds() {
        var control = DuoDraftController()
        for mode: DuoTuning.Draft in [.baseline, .short, .single, .timed] {
            for k in 1...8 {
                for n in 0...k {
                    let next = control.next(mode, k: k, accepted: n, ema: Double(n),
                                            analysis: n > 2, seconds: 0.06, fallback: 4, ceiling: 8)
                    #expect((1...8).contains(next))
                    if mode == .baseline { #expect(next == 4) }
                    if mode == .short, n == 0 { #expect(next == 2) }
                    if mode == .single, n == 0 { #expect(next == 1) }
                }
            }
        }
    }
}

extension DuoTuningTests {
    @Test
    func conversionChecksMemoryAndReuse() {
        let policy = DuoTuning(kvLimit: 4096, convertPrefix: true)
        #expect(policy.canConvert(reuse: 3150, available: 1320, footprint: 4810))
        #expect(!policy.canConvert(reuse: 100, available: 1600, footprint: 4400))
        #expect(!policy.canConvert(reuse: 3150, available: 1199, footprint: 4810))
        #expect(!policy.canConvert(reuse: 3150, available: 1320, footprint: 5300))
        #expect(!DuoTuning.baseline.canConvert(reuse: 3150, available: 1320, footprint: 4810))
    }
}

#if canImport(MLX) && canImport(MLXLMCommon)
import MLX
import MLXLMCommon

extension DuoTuningTests {
    @Test
    func conversionExcludesTrimmedAndRejectedTokens() throws {
        let cache = EagleTreeKVCache()
        let x = MLXArray((0..<(260 * 128)).map { Float($0 % 71) }).asType(.float16).reshaped(1, 1, 260, 128)
        _ = cache.update(keys: x, values: -x)
        cache.trim(2)
        #expect(cache.quantizedPrefix(259) == nil)
        let converted = try #require(cache.quantizedPrefix(257))
        #expect(converted.offset == 257)
        #expect(cache.offset == 258)
        let expected = QuantizedKVCache(groupSize: 64, bits: 8)
        let prefix = x[.ellipsis, ..<257, 0...]
        _ = expected.updateQuantized(keys: prefix, values: -prefix)
        for (lhs, rhs) in zip(converted.innerState(), expected.innerState()) {
            #expect(arrayEqual(lhs, rhs).item(Bool.self))
        }
    }
}
#endif

extension DuoTuningTests {
    @Test
    func transitionWithChatBudget() {
        let policy = DuoTuning(kvLimit: 4096, convertPrefix: true)
        #expect(policy.canExtend(prompt: 2140, reuse: 1929, budget: 1024,
                                 available: 1485, footprint: 4660))
        #expect(policy.canExtend(prompt: 3156, reuse: 2131, budget: 1024,
                                 available: 1475, footprint: 4669))
        #expect(!policy.canExtend(prompt: 4172, reuse: 3147, budget: 1024,
                                  available: 1327, footprint: 4817))
        #expect(policy.canConvert(reuse: 3147, available: 1327, footprint: 4817))
        #if os(macOS) || targetEnvironment(simulator)
        #expect(DuoTuning.production.kvLimit == 2048)
        #expect(!DuoTuning.production.convertPrefix)
        #expect(DuoTuning.production.chunk == 512)
        #endif
    }
}

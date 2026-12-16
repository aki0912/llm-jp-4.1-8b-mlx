import Testing
@testable import LLMJpCore

struct MacTuningTests {
    @Test
    func ramTiersScaleFP16AndMetalCache() {
        let gib: UInt64 = 1024 * 1024 * 1024
        let mac36 = MacTuning.forPhysicalMemoryBytes(36 * gib)
        #expect(mac36.metalCacheLimitMB == 2048)
        #expect(mac36.fp16KVMaxTokens == 32_768)
        #expect(mac36.prefillChunkSize == 1024)
        #expect(mac36.treeMaxContextOffset == 2048)
        #expect(mac36.kvCacheStep == 1024)
        #expect(mac36.fp16KVFootprintLimitMB > 20_000)

        let mac16 = MacTuning.forPhysicalMemoryBytes(16 * gib)
        #expect(mac16.metalCacheLimitMB == 1024)
        #expect(mac16.fp16KVMaxTokens == 16_384)
        #expect(mac16.prefillChunkSize == 1024)

        let mac8 = MacTuning.forPhysicalMemoryBytes(8 * gib)
        #expect(mac8.metalCacheLimitMB == 512)
        #expect(mac8.fp16KVMaxTokens == 4_096)
        #expect(mac8.prefillChunkSize == 512)
    }

    @Test
    func adaptiveKAdaptsToContextLengthAndBursts() {
        let mac = MacTuning.forPhysicalMemoryBytes(36 * 1024 * 1024 * 1024)

        // Initial K drops to 2 on >=2K prompts
        #expect(mac.initialAdaptiveK(promptLength: 512, maxK: 7) == 4)
        #expect(mac.initialAdaptiveK(promptLength: 4096, maxK: 7) == 2)

        // Short context (<2K): allows full burst up to 7
        #expect(mac.nextAdaptiveK(currentK: 5, accepted: 5, ema: 4.0, contextOffset: 500, maxK: 7) == 7)
        #expect(mac.nextAdaptiveK(currentK: 4, accepted: 1, ema: 1.0, contextOffset: 500, maxK: 7) == 3)

        // Mid context (2K–6K): drops to 2 on low acceptance, bursts up to 6
        #expect(mac.nextAdaptiveK(currentK: 4, accepted: 1, ema: 1.2, contextOffset: 4000, maxK: 7) == 2)
        #expect(mac.nextAdaptiveK(currentK: 4, accepted: 4, ema: 3.5, contextOffset: 4000, maxK: 7) == 6)

        // Long context (>=6K): stays at 2 on low acceptance, caps burst at 5
        #expect(mac.nextAdaptiveK(currentK: 4, accepted: 1, ema: 1.5, contextOffset: 12_000, maxK: 7) == 2)
        #expect(mac.nextAdaptiveK(currentK: 4, accepted: 4, ema: 3.8, contextOffset: 12_000, maxK: 7) == 5)
        #expect(mac.nextAdaptiveK(currentK: 5, accepted: 5, ema: 4.5, contextOffset: 12_000, maxK: 7) == 5)

        // Bounds check across all inputs
        for ctx in [256, 2048, 6144, 18_000] {
            for k in 1...7 {
                for acc in 0...k {
                    let next = mac.nextAdaptiveK(
                        currentK: k, accepted: acc, ema: Double(acc), contextOffset: ctx, maxK: 7
                    )
                    #expect((2...7).contains(next))
                }
            }
        }
    }
}

import Foundation
import Testing
@testable import LLMJpCore

struct TokenizerFFITests {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // LLMJpCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // LLMJpMobileKit
            .deletingLastPathComponent() // ios
            .deletingLastPathComponent() // repo root
    }

    @Test
    func rustFFIEncodeDecodeAndHarmonyStream() throws {
        let tokURL = Self.repoRoot.appendingPathComponent("models/llm-jp-4.1-8b-thinking-meta/tokenizer.json")
        let tok = try LlmjpTokenizer(tokenizerJSONURL: tokURL)
        #expect(tok.vocabSize == 196_608)
        #expect(tok.eosTokenIDs.contains(2))
        #expect(tok.eosTokenIDs.contains(13))

        let sample = "こんにちは、世界！"
        let ids = tok.encode(sample, addSpecialTokens: false)
        #expect(ids == [8404, 620, 2354, 935])
        let decoded = try tok.decode(ids, skipSpecialTokens: false)
        #expect(decoded == sample)

        let prompt = try tok.formatChat(
            messages: [ChatMessagePayload(role: "user", content: "17 * 23 は？")],
            options: ChatFormatOptionsPayload(currentDate: "2026-12-15", reasoningEffort: .off)
        )
        #expect(prompt.hasSuffix("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"))

        let parser = tok.makeStreamParser(initialChannel: nil)
        let sim = "<|channel|>analysis<|message|>計算中<|end|><|start|>assistant<|channel|>final<|message|>391です。<|return|>"
        let simIDs = tok.encode(sim, addSpecialTokens: false)
        var thinking = ""
        var answer = ""
        var sawReturn = false

        for tid in simIDs {
            switch parser.push(tokenID: tid) {
            case .delta(let ch, let text):
                if ch == .analysis { thinking += text }
                if ch == .final { answer += text }
            case .messageEnd(_, let isReturn, _):
                if isReturn { sawReturn = true }
            case .none:
                break
            }
        }
        #expect(thinking == "計算中")
        #expect(answer == "391です。")
        #expect(sawReturn)
    }
}

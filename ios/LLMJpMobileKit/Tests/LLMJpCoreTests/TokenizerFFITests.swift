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
            case .toolCall:
                break
            case .none:
                break
            }
        }
        #expect(thinking == "計算中")
        #expect(answer == "391です。")
        #expect(sawReturn)
    }

    @Test
    func harmonyToolsFormattingAndStreamingToolCall() throws {
        let tokURL = Self.repoRoot.appendingPathComponent("models/llm-jp-4.1-8b-thinking-meta/tokenizer.json")
        let tok = try LlmjpTokenizer(tokenizerJSONURL: tokURL)

        let weatherTool = ToolDefinitionPayload(
            name: "get_weather",
            description: "日本国内の指定都市の天気予報を取得する。",
            parameters: ToolParametersObject(
                properties: [
                    "city": ToolParameterSchema(type: "string", description: "市区町村名"),
                    "date": ToolParameterSchema(type: "string", description: "YYYY-MM-DD"),
                ],
                required: ["city", "date"]
            )
        )

        let prompt = try tok.formatChat(
            messages: [
                ChatMessagePayload(role: "user", content: "明日の東京の天気は？"),
                ChatMessagePayload(
                    role: "assistant",
                    content: "",
                    toolCalls: [ToolCallPayload(name: "get_weather", arguments: #"{"city":"東京","date":"2026-12-17"}"#)]
                ),
                ChatMessagePayload(role: "tool", content: #"{"weather":"晴れ"}"#, name: "get_weather"),
            ],
            options: ChatFormatOptionsPayload(
                currentDate: "2026-12-16",
                reasoningEffort: .low,
                tools: [weatherTool]
            )
        )
        #expect(prompt.contains("Calls to these tools must go to the commentary channel: 'functions'."))
        #expect(prompt.contains("type get_weather = (_: {"))
        #expect(prompt.contains("<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|> json<|message|>{\"city\":\"東京\",\"date\":\"2026-12-17\"}<|call|>"))

        let parser = tok.makeStreamParser(initialChannel: nil)
        let sim = "<|channel|>analysis<|message|>天気を調べよう。<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|> json<|message|>{\"city\":\"東京\",\"date\":\"2026-12-17\"}<|call|>"
        var called: [(String, String, Bool)] = []
        for tid in tok.encode(sim, addSpecialTokens: false) {
            if case .toolCall(let name, let args, let isCall) = parser.push(tokenID: tid) {
                called.append((name, args, isCall))
            }
        }
        #expect(called.count == 1)
        #expect(called.first?.0 == "get_weather")
        #expect(called.first?.1 == #"{"city":"東京","date":"2026-12-17"}"#)
        #expect(called.first?.2 == true)
    }
}

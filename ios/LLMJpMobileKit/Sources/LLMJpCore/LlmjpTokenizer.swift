import Foundation
import LlmjpTokenizerFFI

public enum ReasoningEffort: String, Codable, CaseIterable, Sendable, Identifiable {
    case off
    case low
    case medium
    case high

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .off: return "Off (即答)"
        case .low: return "Low"
        case .medium: return "Medium"
        case .high: return "High"
        }
    }
}

public struct ChatMessagePayload: Codable, Sendable, Equatable {
    public var role: String
    public var content: String
    public var thinking: String?
    public var name: String?

    public init(role: String, content: String, thinking: String? = nil, name: String? = nil) {
        self.role = role
        self.content = content
        self.thinking = thinking
        self.name = name
    }
}

public struct ChatFormatOptionsPayload: Codable, Sendable {
    public var modelIdentity: String
    public var knowledgeCutoff: String
    public var currentDate: String
    public var reasoningEffort: ReasoningEffort
    public var addGenerationPrompt: Bool

    enum CodingKeys: String, CodingKey {
        case modelIdentity = "model_identity"
        case knowledgeCutoff = "knowledge_cutoff"
        case currentDate = "current_date"
        case reasoningEffort = "reasoning_effort"
        case addGenerationPrompt = "add_generation_prompt"
    }

    public init(
        modelIdentity: String = "You are LLM-jp-4, a large language model trained by LLM-jp.",
        knowledgeCutoff: String = "2025-12",
        currentDate: String = Self.todayISO(),
        reasoningEffort: ReasoningEffort = .low,
        addGenerationPrompt: Bool = true
    ) {
        self.modelIdentity = modelIdentity
        self.knowledgeCutoff = knowledgeCutoff
        self.currentDate = currentDate
        self.reasoningEffort = reasoningEffort
        self.addGenerationPrompt = addGenerationPrompt
    }

    public static func todayISO() -> String {
        let f = DateFormatter()
        f.calendar = Calendar(identifier: .gregorian)
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"
        return f.string(from: Date())
    }
}

public enum StreamChannelKind: String, Codable, Sendable {
    case analysis
    case final
    case commentary
    case other
}

public enum HarmonyStreamEvent: Sendable, Equatable {
    case delta(channel: StreamChannelKind, text: String)
    case messageEnd(channel: StreamChannelKind, isReturn: Bool, isCall: Bool)
    case none
}

private struct RawStreamEvent: Decodable {
    let kind: String
    let channel: StreamChannelKind?
    let text: String?
    let is_return: Bool?
    let is_call: Bool?
}

public enum TokenizerWrapperError: Error, LocalizedError {
    case failedToLoad(String)
    case failedToFormatChat
    case failedToDecode

    public var errorDescription: String? {
        switch self {
        case .failedToLoad(let path): return "Failed to load Rust tokenizer from: \(path)"
        case .failedToFormatChat: return "Failed to render Harmony chat prompt"
        case .failedToDecode: return "Failed to decode token IDs"
        }
    }
}

/// Thread-safe Swift wrapper over the Rust `llmjp_tokenizer` XCFramework.
public final class LlmjpTokenizer: @unchecked Sendable {
    fileprivate let handle: OpaquePointer
    public let vocabSize: Int
    public let eosTokenIDs: Set<UInt32>

    public init(tokenizerJSONURL: URL) throws {
        guard let ptr = tokenizerJSONURL.path.withCString({ llmjp_tok_create_from_file($0) }) else {
            throw TokenizerWrapperError.failedToLoad(tokenizerJSONURL.path)
        }
        self.handle = ptr
        self.vocabSize = Int(llmjp_tok_vocab_size(ptr))
        let retId = llmjp_tok_eos_return_id(ptr)
        let callId = llmjp_tok_eos_call_id(ptr)
        self.eosTokenIDs = [retId, callId]
    }

    deinit {
        llmjp_tok_free(handle)
    }

    public func encode(_ text: String, addSpecialTokens: Bool = false) -> [UInt32] {
        let arr = text.withCString { llmjp_tok_encode(handle, $0, addSpecialTokens) }
        defer { llmjp_tok_array_free(arr) }
        guard let ptr = arr.data, arr.len > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: ptr, count: arr.len))
    }

    public func decode(_ ids: [UInt32], skipSpecialTokens: Bool = false) throws -> String {
        let cStr: UnsafeMutablePointer<CChar>? = ids.withUnsafeBufferPointer { buf in
            llmjp_tok_decode(handle, buf.baseAddress, buf.count, skipSpecialTokens)
        }
        guard let cStr else { throw TokenizerWrapperError.failedToDecode }
        defer { llmjp_tok_string_free(cStr) }
        return String(cString: cStr)
    }

    public func formatChat(
        messages: [ChatMessagePayload],
        options: ChatFormatOptionsPayload = .init()
    ) throws -> String {
        let encoder = JSONEncoder()
        let msgData = try encoder.encode(messages)
        let optData = try encoder.encode(options)
        guard
            let msgJSON = String(data: msgData, encoding: .utf8),
            let optJSON = String(data: optData, encoding: .utf8)
        else {
            throw TokenizerWrapperError.failedToFormatChat
        }

        let cStr: UnsafeMutablePointer<CChar>? = msgJSON.withCString { mPtr in
            optJSON.withCString { oPtr in
                llmjp_tok_format_chat_json(handle, mPtr, oPtr)
            }
        }
        guard let cStr else { throw TokenizerWrapperError.failedToFormatChat }
        defer { llmjp_tok_string_free(cStr) }
        return String(cString: cStr)
    }

    public func makeStreamParser(initialChannel: StreamChannelKind? = nil) -> HarmonyStreamParser {
        HarmonyStreamParser(tokenizer: self, initialChannel: initialChannel)
    }
}

public final class HarmonyStreamParser {
    private let tokenizer: LlmjpTokenizer
    private let streamHandle: OpaquePointer

    fileprivate init(tokenizer: LlmjpTokenizer, initialChannel: StreamChannelKind?) {
        self.tokenizer = tokenizer
        if let ch = initialChannel?.rawValue {
            self.streamHandle = ch.withCString { llmjp_tok_stream_create(tokenizer.handle, $0)! }
        } else {
            self.streamHandle = llmjp_tok_stream_create(tokenizer.handle, nil)!
        }
    }

    deinit {
        llmjp_tok_stream_free(streamHandle)
    }

    public func push(tokenID: UInt32) -> HarmonyStreamEvent {
        guard let cStr = llmjp_tok_stream_push_json(tokenizer.handle, streamHandle, tokenID) else {
            return .none
        }
        defer { llmjp_tok_string_free(cStr) }
        let jsonStr = String(cString: cStr)
        guard
            let data = jsonStr.data(using: .utf8),
            let raw = try? JSONDecoder().decode(RawStreamEvent.self, from: data)
        else {
            return .none
        }
        switch raw.kind {
        case "delta":
            return .delta(channel: raw.channel ?? .other, text: raw.text ?? "")
        case "message_end":
            return .messageEnd(
                channel: raw.channel ?? .other,
                isReturn: raw.is_return ?? false,
                isCall: raw.is_call ?? false
            )
        default:
            return .none
        }
    }
}

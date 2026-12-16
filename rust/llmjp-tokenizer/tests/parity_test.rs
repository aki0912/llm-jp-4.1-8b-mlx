use llmjp_tokenizer::{
    ChatFormatOptions, ChatMessage, HarmonyStreamEvent, LlmjpTokenizer, ReasoningEffort,
    StreamChannelKind, ToolCall, ToolDefinition,
};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct GoldenFile {
    vocab_size: usize,
    text_vectors: Vec<TextVector>,
    chat_vectors: Vec<ChatVector>,
}

#[derive(Deserialize)]
struct TextVector {
    text: String,
    ids_no_special: Vec<u32>,
    ids_with_special: Vec<u32>,
    decoded: String,
}

#[derive(Deserialize)]
struct ChatVector {
    name: String,
    messages: Vec<ChatMessage>,
    kwargs: serde_json::Value,
    rendered: String,
    ids: Vec<u32>,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_tokenizer() -> LlmjpTokenizer {
    let tok_path = repo_root().join("models/llm-jp-4.1-8b-thinking-meta/tokenizer.json");
    LlmjpTokenizer::from_file(&tok_path).expect("failed to load tokenizer.json")
}

#[test]
fn test_python_parity_text_and_chat() {
    let root = repo_root();
    let golden_raw =
        std::fs::read_to_string(root.join("tests/golden_tokenizer_vectors.json")).unwrap();
    let golden: GoldenFile = serde_json::from_str(&golden_raw).unwrap();

    let tok = load_tokenizer();
    assert_eq!(tok.vocab_size(), golden.vocab_size);

    for tv in &golden.text_vectors {
        let ids_no = tok.encode(&tv.text, false).unwrap();
        assert_eq!(ids_no, tv.ids_no_special, "encode(false) mismatch for {:?}", tv.text);

        let ids_yes = tok.encode(&tv.text, true).unwrap();
        assert_eq!(ids_yes, tv.ids_with_special, "encode(true) mismatch for {:?}", tv.text);

        let decoded = tok.decode(&ids_no, false).unwrap();
        assert_eq!(decoded, tv.decoded, "decode mismatch for {:?}", tv.text);
    }

    for cv in &golden.chat_vectors {
        let effort = match cv.kwargs.get("reasoning_effort").and_then(|v| v.as_str()) {
            Some("low") => ReasoningEffort::Low,
            Some("high") => ReasoningEffort::High,
            _ => ReasoningEffort::Medium,
        };
        let add_gen = cv
            .kwargs
            .get("add_generation_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let opts = ChatFormatOptions {
            model_identity: "You are LLM-jp-4, a large language model trained by LLM-jp.".to_string(),
            knowledge_cutoff: "2025-12".to_string(),
            current_date: "2026-12-15".to_string(),
            reasoning_effort: effort,
            add_generation_prompt: add_gen,
            tools: Vec::new(),
        };

        let rendered = tok.format_chat(&cv.messages, &opts);
        assert_eq!(rendered, cv.rendered, "rendered chat mismatch for {}", cv.name);

        let ids = tok.encode(&rendered, false).unwrap();
        assert_eq!(ids, cv.ids, "chat token IDs mismatch for {}", cv.name);
    }
}

#[test]
fn test_harmony_stream_parser() {
    let tok = load_tokenizer();
    let simulated_output = "<|channel|>analysis<|message|>17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391。<|end|><|start|>assistant<|channel|>final<|message|>17 × 23 の答えは **391** です。<|return|>";
    let ids = tok.encode(simulated_output, false).unwrap();

    let mut parser = tok.create_stream_parser(None);
    let mut thinking = String::new();
    let mut answer = String::new();
    let mut saw_return = false;

    for tid in ids {
        match parser.push_token(&tok, tid) {
            HarmonyStreamEvent::Delta {
                channel: StreamChannelKind::Analysis,
                text,
            } => thinking.push_str(&text),
            HarmonyStreamEvent::Delta {
                channel: StreamChannelKind::Final,
                text,
            } => answer.push_str(&text),
            HarmonyStreamEvent::MessageEnd { is_return: true, .. } => {
                saw_return = true;
            }
            _ => {}
        }
    }

    assert_eq!(thinking, "17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391。");
    assert_eq!(answer, "17 × 23 の答えは **391** です。");
    assert!(saw_return);
}

#[test]
fn test_reasoning_off_prefill_and_stream() {
    let tok = load_tokenizer();
    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "こんにちは".to_string(),
        thinking: None,
        name: None,
        tool_calls: Vec::new(),
    }];
    let opts = ChatFormatOptions {
        model_identity: "You are LLM-jp-4, a large language model trained by LLM-jp.".to_string(),
        knowledge_cutoff: "2025-12".to_string(),
        current_date: "2026-12-15".to_string(),
        reasoning_effort: ReasoningEffort::Off,
        add_generation_prompt: true,
        tools: Vec::new(),
    };
    let rendered = tok.format_chat(&msgs, &opts);
    assert!(rendered.ends_with("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"));

    let mut parser = tok.create_stream_parser(Some("final"));
    let gen_ids = tok.encode("こんにちは！何かお手伝いできますか？<|return|>", false).unwrap();
    let mut answer = String::new();
    for tid in gen_ids {
        if let HarmonyStreamEvent::Delta {
            channel: StreamChannelKind::Final,
            text,
        } = parser.push_token(&tok, tid)
        {
            answer.push_str(&text);
        }
    }
    assert_eq!(answer, "こんにちは！何かお手伝いできますか？");
}

#[test]
fn test_pruned_64k_tokenizer_if_present() {
    let pruned_tok_path =
        repo_root().join("artifacts/llm-jp-4.1-8b-thinking-v64k-mlx-mixed_3_6/tokenizer.json");
    if !pruned_tok_path.exists() {
        return;
    }
    let tok = LlmjpTokenizer::from_file(&pruned_tok_path).expect("failed to load 64k tokenizer");
    assert_eq!(tok.vocab_size(), 65_536);
    assert_eq!(tok.eos_token_ids(), [2, 13]);

    for sample in [
        "日本の四季の特徴を3行で簡潔に教えてください。",
        "二次方程式 x^2 - 5x + 6 = 0 の解を求めてください。",
        "func fib(_ n: Int) -> Int { n <= 1 ? n : fib(n-1) + fib(n-2) }",
        "特殊な漢字：𠮟る、𠮷野家、🚀",
    ] {
        let ids = tok.encode(sample, false).unwrap();
        let dec = tok.decode(&ids, false).unwrap();
        assert_eq!(dec, sample, "64K roundtrip failed for {:?}", sample);
    }
}

#[test]
fn test_harmony_tool_formatting_and_stream_parsing() {
    let tok = load_tokenizer();
    let weather_tool = ToolDefinition {
        name: "get_weather".to_string(),
        description: "日本国内の指定都市の天気予報を取得する。".to_string(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "市区町村名" },
                "date": { "type": "string", "description": "YYYY-MM-DD" }
            },
            "required": ["city", "date"]
        })),
    };

    let msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "日本語で簡潔に答えてください。".to_string(),
            thinking: None,
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: "明日の東京の天気は？".to_string(),
            thinking: None,
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
            thinking: None,
            name: None,
            tool_calls: vec![ToolCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city":"東京","date":"2026-12-17"}"#.to_string(),
                content_type: None,
            }],
        },
        ChatMessage {
            role: "tool".to_string(),
            content: r#"{"weather":"晴れ"}"#.to_string(),
            thinking: None,
            name: Some("get_weather".to_string()),
            tool_calls: Vec::new(),
        },
    ];

    let opts = ChatFormatOptions {
        model_identity: "You are LLM-jp-4, a large language model trained by LLM-jp.".to_string(),
        knowledge_cutoff: "2025-12".to_string(),
        current_date: "2026-12-16".to_string(),
        reasoning_effort: ReasoningEffort::Low,
        add_generation_prompt: true,
        tools: vec![weather_tool.clone()],
    };

    let rendered = tok.format_chat(&msgs, &opts);
    assert!(rendered.contains("Calls to these tools must go to the commentary channel: 'functions'."));
    assert!(rendered.contains("# Tools\n\n## functions\n\nnamespace functions {"));
    assert!(rendered.contains("type get_weather = (_: {"));
    assert!(rendered.contains("<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|> json<|message|>{\"city\":\"東京\",\"date\":\"2026-12-17\"}<|call|>"));
    assert!(rendered.contains("<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>"));
    assert!(rendered.ends_with("<|start|>assistant"));

    // Reasoning Off with tools must NOT force `<|channel|>final<|message|>` so tool calls remain possible
    let off_opts = ChatFormatOptions {
        reasoning_effort: ReasoningEffort::Off,
        ..opts
    };
    let off_rendered = tok.format_chat(&msgs[..2], &off_opts);
    assert!(off_rendered.ends_with("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant"));

    // Stream parsing: analysis followed by tool call
    let sim = "<|channel|>analysis<|message|>東京の明日の天気を調べよう。<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|> json<|message|>{\"city\":\"東京\",\"date\":\"2026-12-17\"}<|call|>";
    let ids = tok.encode(sim, false).unwrap();
    let mut parser = tok.create_stream_parser(None);
    let mut thinking = String::new();
    let mut calls = Vec::new();
    for tid in ids {
        match parser.push_token(&tok, tid) {
            HarmonyStreamEvent::Delta {
                channel: StreamChannelKind::Analysis,
                text,
            } => thinking.push_str(&text),
            HarmonyStreamEvent::ToolCall {
                name,
                arguments,
                is_call,
            } => calls.push((name, arguments, is_call)),
            _ => {}
        }
    }
    assert_eq!(thinking, "東京の明日の天気を調べよう。");
    assert_eq!(
        calls,
        vec![(
            "get_weather".to_string(),
            r#"{"city":"東京","date":"2026-12-17"}"#.to_string(),
            true
        )]
    );

    // Stream parsing: immediate tool call right after `<|start|>assistant` (no analysis block)
    let sim_direct = " to=functions.search_web<|channel|>commentary <|constrain|> json<|message|>{\"query\":\"東京タワー\"}<|call|>";
    let direct_ids = tok.encode(sim_direct, false).unwrap();
    let mut direct_parser = tok.create_stream_parser(None);
    let mut direct_calls = Vec::new();
    for tid in direct_ids {
        if let HarmonyStreamEvent::ToolCall {
            name,
            arguments,
            is_call,
        } = direct_parser.push_token(&tok, tid)
        {
            direct_calls.push((name, arguments, is_call));
        }
    }
    assert_eq!(
        direct_calls,
        vec![(
            "search_web".to_string(),
            r#"{"query":"東京タワー"}"#.to_string(),
            true
        )]
    );
}


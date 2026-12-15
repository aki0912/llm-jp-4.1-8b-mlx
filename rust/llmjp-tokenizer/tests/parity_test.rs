use llmjp_tokenizer::{
    ChatFormatOptions, ChatMessage, HarmonyStreamEvent, LlmjpTokenizer, ReasoningEffort,
    StreamChannelKind,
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
    }];
    let opts = ChatFormatOptions {
        model_identity: "You are LLM-jp-4, a large language model trained by LLM-jp.".to_string(),
        knowledge_cutoff: "2025-12".to_string(),
        current_date: "2026-12-15".to_string(),
        reasoning_effort: ReasoningEffort::Off,
        add_generation_prompt: true,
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


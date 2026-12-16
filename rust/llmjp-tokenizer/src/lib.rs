use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;
use thiserror::Error;
use tokenizers::Tokenizer;

pub mod ffi;

/// Harmony special tokens used by llm-jp-4.1-8b-thinking.
pub const HARMONY_TOKENS: &[&str] = &[
    "<|start|>",
    "<|message|>",
    "<|channel|>",
    "<|constrain|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
];

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("failed to load tokenizer: {0}")]
    Load(String),
    #[error("encode failed: {0}")]
    Encode(String),
    #[error("decode failed: {0}")]
    Decode(String),
    #[error("missing required special token: {0}")]
    MissingSpecialToken(&'static str),
    #[error("invalid json: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// Forces empty analysis and prefills directly into `<|channel|>final<|message|>`.
    Off,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn as_template_str(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "low",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
    #[serde(default)]
    pub content_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatFormatOptions {
    #[serde(default = "default_model_identity")]
    pub model_identity: String,
    #[serde(default = "default_knowledge_cutoff")]
    pub knowledge_cutoff: String,
    /// YYYY-MM-DD
    pub current_date: String,
    #[serde(default = "default_reasoning_effort")]
    pub reasoning_effort: ReasoningEffort,
    #[serde(default = "default_true")]
    pub add_generation_prompt: bool,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
}

fn default_model_identity() -> String {
    "You are LLM-jp-4, a large language model trained by LLM-jp.".to_string()
}

fn default_knowledge_cutoff() -> String {
    "2025-12".to_string()
}

fn default_reasoning_effort() -> ReasoningEffort {
    ReasoningEffort::Medium
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HarmonyTokenIds {
    pub start: u32,
    pub message: u32,
    pub channel: u32,
    pub constrain: u32,
    pub end: u32,
    pub ret: u32,
    pub call: u32,
}

pub struct LlmjpTokenizer {
    inner: Tokenizer,
    harmony_ids: HarmonyTokenIds,
    harmony_id_set: HashSet<u32>,
}

impl LlmjpTokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| TokenizerError::Load(e.to_string()))?;
        Self::from_tokenizer(inner)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let inner = Tokenizer::from_bytes(bytes)
            .map_err(|e| TokenizerError::Load(e.to_string()))?;
        Self::from_tokenizer(inner)
    }

    fn from_tokenizer(inner: Tokenizer) -> Result<Self, TokenizerError> {
        let lookup = |tok: &'static str| -> Result<u32, TokenizerError> {
            inner
                .token_to_id(tok)
                .ok_or(TokenizerError::MissingSpecialToken(tok))
        };

        let harmony_ids = HarmonyTokenIds {
            start: lookup("<|start|>")?,
            message: lookup("<|message|>")?,
            channel: lookup("<|channel|>")?,
            constrain: lookup("<|constrain|>")?,
            end: lookup("<|end|>")?,
            ret: lookup("<|return|>")?,
            call: lookup("<|call|>")?,
        };

        let mut harmony_id_set = HashSet::with_capacity(HARMONY_TOKENS.len());
        for &tok in HARMONY_TOKENS {
            if let Some(id) = inner.token_to_id(tok) {
                harmony_id_set.insert(id);
            }
        }

        Ok(Self {
            inner,
            harmony_ids,
            harmony_id_set,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn harmony_ids(&self) -> HarmonyTokenIds {
        self.harmony_ids
    }

    pub fn eos_token_ids(&self) -> [u32; 2] {
        [self.harmony_ids.ret, self.harmony_ids.call]
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Mirrors `Llmjp4Tokenizer._decode`: splits chunks right after every Harmony token
    /// so the `(?<!\n)^ ` decoder regex strips leading sentencepiece space cleanly.
    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        if token_ids.is_empty() {
            return Ok(String::new());
        }
        let mut out = String::new();
        let mut prev_pos = 0usize;
        for (idx, &tid) in token_ids.iter().enumerate() {
            let pos = idx + 1;
            if self.harmony_id_set.contains(&tid) || pos == token_ids.len() {
                let piece = self
                    .inner
                    .decode(&token_ids[prev_pos..pos], skip_special_tokens)
                    .map_err(|e| TokenizerError::Decode(e.to_string()))?;
                out.push_str(&piece);
                prev_pos = pos;
            }
        }
        Ok(out)
    }

    /// Renders messages using the exact `chat_template.jinja` Harmony v1 layout.
    pub fn format_chat(&self, messages: &[ChatMessage], opts: &ChatFormatOptions) -> String {
        let mut s = String::with_capacity(512);

        // System message
        s.push_str("<|start|>system<|message|>");
        s.push_str(&opts.model_identity);
        s.push('\n');
        s.push_str("Knowledge cutoff: ");
        s.push_str(&opts.knowledge_cutoff);
        s.push('\n');
        s.push_str("Current date: ");
        s.push_str(&opts.current_date);
        s.push_str("\n\n");
        s.push_str("Reasoning: ");
        s.push_str(opts.reasoning_effort.as_template_str());
        s.push_str("\n\n");
        s.push_str("# Valid channels: analysis, commentary, final. Channel must be included for every message.");
        if !opts.tools.is_empty() {
            s.push_str("\nCalls to these tools must go to the commentary channel: 'functions'.");
        }
        s.push_str("<|end|>");

        // Extract optional leading system / developer message
        let (developer_msg, loop_messages) = match messages.first() {
            Some(first) if first.role == "system" || first.role == "developer" => {
                (Some(first.content.as_str()), &messages[1..])
            }
            _ => (None, messages),
        };

        let has_dev = developer_msg.is_some_and(|d| !d.is_empty());
        if has_dev || !opts.tools.is_empty() {
            s.push_str("<|start|>developer<|message|>");
            if let Some(dev) = developer_msg {
                if !dev.is_empty() {
                    s.push_str("# Instructions\n\n");
                    s.push_str(dev);
                    s.push_str("\n\n");
                }
            }
            if !opts.tools.is_empty() {
                s.push_str("# Tools\n\n");
                render_tool_namespace(&mut s, "functions", &opts.tools);
            }
            s.push_str("<|end|>");
        }

        let total = loop_messages.len();
        for (i, msg) in loop_messages.iter().enumerate() {
            let is_last = i + 1 == total;
            match msg.role.as_str() {
                "user" => {
                    s.push_str("<|start|>user<|message|>");
                    s.push_str(&msg.content);
                    s.push_str("<|end|>");
                }
                "assistant" => {
                    if !msg.tool_calls.is_empty() {
                        if is_last && !opts.add_generation_prompt {
                            if let Some(ref thinking) = msg.thinking {
                                if !thinking.is_empty() {
                                    s.push_str("<|start|>assistant<|channel|>analysis<|message|>");
                                    s.push_str(thinking);
                                    s.push_str("<|end|>");
                                }
                            } else if !msg.content.is_empty() {
                                s.push_str("<|start|>assistant<|channel|>analysis<|message|>");
                                s.push_str(&msg.content);
                                s.push_str("<|end|>");
                            }
                        }
                        let call_total = msg.tool_calls.len();
                        for (c_idx, tc) in msg.tool_calls.iter().enumerate() {
                            s.push_str("<|start|>assistant to=functions.");
                            s.push_str(&tc.name);
                            s.push_str("<|channel|>commentary ");
                            let ct = tc
                                .content_type
                                .as_deref()
                                .unwrap_or("<|constrain|> json");
                            s.push_str(ct);
                            s.push_str("<|message|>");
                            s.push_str(&tc.arguments);
                            if c_idx + 1 == call_total {
                                s.push_str("<|call|>");
                            } else {
                                s.push_str("<|end|>");
                            }
                        }
                    } else if is_last && !opts.add_generation_prompt {
                        if let Some(ref thinking) = msg.thinking {
                            s.push_str("<|start|>assistant<|channel|>analysis<|message|>");
                            s.push_str(thinking);
                            s.push_str("<|end|>");
                        }
                        s.push_str("<|start|>assistant<|channel|>final<|message|>");
                        s.push_str(&msg.content);
                        s.push_str("<|return|>");
                    } else {
                        // CoT is dropped during previous turns
                        s.push_str("<|start|>assistant<|channel|>final<|message|>");
                        s.push_str(&msg.content);
                        s.push_str("<|end|>");
                    }
                }
                "tool" => {
                    let tool_name = msg.name.as_deref().unwrap_or("unknown");
                    s.push_str("<|start|>functions.");
                    s.push_str(tool_name);
                    s.push_str(" to=assistant<|channel|>commentary<|message|>");
                    if let Ok(json_str) = serde_json::to_string(&msg.content) {
                        s.push_str(&json_str);
                    } else {
                        s.push_str(&msg.content);
                    }
                    s.push_str("<|end|>");
                }
                _ => {}
            }
        }

        if opts.add_generation_prompt {
            if opts.reasoning_effort == ReasoningEffort::Off {
                if opts.tools.is_empty() {
                    // Fast-path: emit an empty analysis block so the model stays in-distribution,
                    // then prefill directly into the final channel.
                    s.push_str("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>");
                } else {
                    // With tools registered, leave channel open after empty analysis so the model
                    // can emit either ` to=functions.<name><|channel|>commentary` or `<|channel|>final`.
                    s.push_str("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant");
                }
            } else {
                s.push_str("<|start|>assistant");
            }
        }

        s
    }

    pub fn format_and_encode_chat(
        &self,
        messages: &[ChatMessage],
        opts: &ChatFormatOptions,
    ) -> Result<Vec<u32>, TokenizerError> {
        let rendered = self.format_chat(messages, opts);
        self.encode(&rendered, false)
    }

    pub fn create_stream_parser(&self, initial_channel: Option<&str>) -> HarmonyStreamParser {
        HarmonyStreamParser::new(self.harmony_ids, initial_channel)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarmonySection {
    None,
    Role,
    Channel,
    Constrain,
    Content,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamChannelKind {
    Analysis,
    Final,
    Commentary,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HarmonyStreamEvent {
    /// Incremental decoded text delta for the current channel.
    Delta {
        channel: StreamChannelKind,
        text: String,
    },
    /// Completed a single Harmony message block (`<|end|>`, `<|return|>`, `<|call|>`).
    MessageEnd {
        channel: StreamChannelKind,
        is_return: bool,
        is_call: bool,
    },
    /// Completed a structured Harmony function call (`to=functions.<name><|channel|>commentary`).
    ToolCall {
        name: String,
        arguments: String,
        is_call: bool,
    },
    /// Token consumed for metadata (role/channel/constrain) or incomplete UTF-8 sequence.
    None,
}

/// Streaming token-by-token parser for OpenAI Harmony output emitted by llm-jp-4.1-8b-thinking.
/// Safely handles multi-token UTF-8 / byte-fallback sequences without emitting replacement chars.
pub struct HarmonyStreamParser {
    ids: HarmonyTokenIds,
    section: HarmonySection,
    role_tokens: Vec<u32>,
    channel_tokens: Vec<u32>,
    channel_kind: StreamChannelKind,
    recipient: Option<String>,
    content_tokens: Vec<u32>,
    emitted_content_bytes: usize,
}

impl HarmonyStreamParser {
    pub fn new(ids: HarmonyTokenIds, initial_channel: Option<&str>) -> Self {
        let (section, channel_kind) = match initial_channel {
            Some("final") => (HarmonySection::Content, StreamChannelKind::Final),
            Some("analysis") => (HarmonySection::Content, StreamChannelKind::Analysis),
            Some("commentary") => (HarmonySection::Content, StreamChannelKind::Commentary),
            // Generation prompt ends with `<|start|>assistant`, so any tokens before `<|channel|>`
            // (such as ` to=functions.get_weather`) belong to the Role header section.
            _ => (HarmonySection::Role, StreamChannelKind::Other),
        };
        Self {
            ids,
            section,
            role_tokens: Vec::new(),
            channel_tokens: Vec::new(),
            channel_kind,
            recipient: None,
            content_tokens: Vec::new(),
            emitted_content_bytes: 0,
        }
    }

    pub fn push_token(&mut self, tokenizer: &LlmjpTokenizer, token_id: u32) -> HarmonyStreamEvent {
        if token_id == self.ids.start {
            self.section = HarmonySection::Role;
            self.role_tokens.clear();
            self.channel_tokens.clear();
            self.content_tokens.clear();
            self.emitted_content_bytes = 0;
            self.channel_kind = StreamChannelKind::Other;
            self.recipient = None;
            return HarmonyStreamEvent::None;
        }
        if token_id == self.ids.channel {
            self.finalize_role(tokenizer);
            self.section = HarmonySection::Channel;
            self.channel_tokens.clear();
            return HarmonyStreamEvent::None;
        }
        if token_id == self.ids.constrain {
            self.finalize_role(tokenizer);
            self.finalize_channel(tokenizer);
            self.section = HarmonySection::Constrain;
            return HarmonyStreamEvent::None;
        }
        if token_id == self.ids.message {
            self.finalize_role(tokenizer);
            self.finalize_channel(tokenizer);
            self.section = HarmonySection::Content;
            self.content_tokens.clear();
            self.emitted_content_bytes = 0;
            return HarmonyStreamEvent::None;
        }
        if token_id == self.ids.end || token_id == self.ids.ret || token_id == self.ids.call {
            let kind = self.channel_kind;
            let is_return = token_id == self.ids.ret;
            let is_call = token_id == self.ids.call;
            let recipient = self.recipient.take();
            let raw_content = if kind == StreamChannelKind::Commentary && recipient.is_some() {
                tokenizer
                    .decode(&self.content_tokens, true)
                    .unwrap_or_default()
                    .trim()
                    .to_string()
            } else {
                String::new()
            };
            self.section = HarmonySection::None;
            self.role_tokens.clear();
            self.channel_tokens.clear();
            self.content_tokens.clear();
            self.emitted_content_bytes = 0;
            if kind == StreamChannelKind::Commentary {
                if let Some(name) = recipient {
                    return HarmonyStreamEvent::ToolCall {
                        name,
                        arguments: raw_content,
                        is_call,
                    };
                }
            }
            return HarmonyStreamEvent::MessageEnd {
                channel: kind,
                is_return,
                is_call,
            };
        }

        match self.section {
            HarmonySection::Role => {
                self.role_tokens.push(token_id);
                HarmonyStreamEvent::None
            }
            HarmonySection::Channel => {
                self.channel_tokens.push(token_id);
                HarmonyStreamEvent::None
            }
            HarmonySection::Content => {
                self.content_tokens.push(token_id);
                let Ok(decoded) = tokenizer.decode(&self.content_tokens, true) else {
                    return HarmonyStreamEvent::None;
                };
                // Hold back if the trailing character is U+FFFD (incomplete UTF-8 byte-fallback sequence)
                if decoded.ends_with('\u{FFFD}') {
                    return HarmonyStreamEvent::None;
                }
                if decoded.len() > self.emitted_content_bytes
                    && decoded.is_char_boundary(self.emitted_content_bytes)
                {
                    let delta = decoded[self.emitted_content_bytes..].to_string();
                    self.emitted_content_bytes = decoded.len();
                    HarmonyStreamEvent::Delta {
                        channel: self.channel_kind,
                        text: delta,
                    }
                } else {
                    HarmonyStreamEvent::None
                }
            }
            _ => HarmonyStreamEvent::None,
        }
    }

    fn finalize_role(&mut self, tokenizer: &LlmjpTokenizer) {
        if self.section != HarmonySection::Role || self.role_tokens.is_empty() {
            return;
        }
        if let Ok(raw) = tokenizer.decode(&self.role_tokens, true) {
            if let Some(name) = extract_recipient(&raw) {
                self.recipient = Some(name);
            }
        }
    }

    fn finalize_channel(&mut self, tokenizer: &LlmjpTokenizer) {
        if self.section != HarmonySection::Channel {
            return;
        }
        let raw = tokenizer
            .decode(&self.channel_tokens, true)
            .unwrap_or_default();
        let trimmed = raw.trim();
        self.channel_kind = if trimmed.starts_with("analysis") {
            StreamChannelKind::Analysis
        } else if trimmed.starts_with("final") {
            StreamChannelKind::Final
        } else if trimmed.starts_with("commentary") {
            StreamChannelKind::Commentary
        } else {
            StreamChannelKind::Other
        };
        if self.recipient.is_none() {
            if let Some(name) = extract_recipient(trimmed) {
                self.recipient = Some(name);
            }
        }
    }
}

fn extract_recipient(header: &str) -> Option<String> {
    let idx = header.find("to=")?;
    let rest = &header[idx + 3..];
    let token = rest
        .split(|c: char| c.is_whitespace() || c == '<')
        .next()
        .unwrap_or("")
        .trim();
    if token.is_empty() {
        return None;
    }
    let name = token.strip_prefix("functions.").unwrap_or(token);
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

fn render_typescript_type(spec: &serde_json::Value) -> String {
    let ty = spec.get("type").and_then(|v| v.as_str());
    match ty {
        Some("string") => {
            if let Some(en) = spec.get("enum").and_then(|v| v.as_array()) {
                let items: Vec<String> = en
                    .iter()
                    .filter_map(|v| v.as_str())
                    .map(|s| format!("\"{}\"", s))
                    .collect();
                if !items.is_empty() {
                    return items.join(" | ");
                }
            }
            let nullable = spec
                .get("nullable")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if nullable {
                "string | null".to_string()
            } else {
                "string".to_string()
            }
        }
        Some("number") | Some("integer") => "number".to_string(),
        Some("boolean") => "boolean".to_string(),
        Some("array") => {
            let elem = spec
                .get("items")
                .map(render_typescript_type)
                .unwrap_or_else(|| "any".to_string());
            let nullable = spec
                .get("nullable")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if nullable {
                format!("{}[] | null", elem)
            } else {
                format!("{}[]", elem)
            }
        }
        Some("object") => {
            if let Some(props) = spec.get("properties").and_then(|v| v.as_object()) {
                let req: HashSet<&str> = spec
                    .get("required")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                    .unwrap_or_default();
                let mut out = String::from("{\n");
                let total = props.len();
                for (idx, (k, v)) in props.iter().enumerate() {
                    out.push_str(k);
                    if !req.contains(k.as_str()) {
                        out.push('?');
                    }
                    out.push_str(": ");
                    out.push_str(&render_typescript_type(v));
                    if idx + 1 < total {
                        out.push_str(", ");
                    }
                }
                out.push('}');
                out
            } else {
                "object".to_string()
            }
        }
        _ => "any".to_string(),
    }
}

fn render_tool_namespace(out: &mut String, namespace_name: &str, tools: &[ToolDefinition]) {
    out.push_str("## ");
    out.push_str(namespace_name);
    out.push_str("\n\nnamespace ");
    out.push_str(namespace_name);
    out.push_str(" {\n\n");
    for tool in tools {
        out.push_str("// ");
        out.push_str(&tool.description);
        out.push('\n');
        out.push_str("type ");
        out.push_str(&tool.name);
        out.push_str(" = ");
        if let Some(props) = tool
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(|v| v.as_object())
        {
            if !props.is_empty() {
                let req: HashSet<&str> = tool
                    .parameters
                    .as_ref()
                    .and_then(|p| p.get("required"))
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                    .unwrap_or_default();
                out.push_str("(_: {\n");
                for (param_name, param_spec) in props {
                    if let Some(desc) = param_spec.get("description").and_then(|v| v.as_str()) {
                        if !desc.is_empty() {
                            out.push_str("// ");
                            out.push_str(desc);
                            out.push('\n');
                        }
                    }
                    out.push_str(param_name);
                    if !req.contains(param_name.as_str()) {
                        out.push('?');
                    }
                    out.push_str(": ");
                    out.push_str(&render_typescript_type(param_spec));
                    if let Some(default_val) = param_spec.get("default") {
                        out.push_str(", // default: ");
                        out.push_str(&default_val.to_string());
                    }
                    out.push_str(",\n");
                }
                out.push_str("}) => any;\n\n");
                continue;
            }
        }
        out.push_str("() => any;\n\n");
    }
    out.push_str("} // namespace ");
    out.push_str(namespace_name);
}

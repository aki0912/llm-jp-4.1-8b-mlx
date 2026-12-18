# llm-jp-4.1-8b Workspace Guardrails

- When optimizing or modifying `LLMJpCore` for macOS or FT-LLM 2027 server workloads, never alter `#if os(iOS)` behavior or `DuoTuning` defaults unless explicitly requested for iOS.
- Keep `effectiveKVWidth` accurate whenever changing KV quantization logic, and keep standard (EAGLE-3 OFF) and EAGLE-3 ON sampling order consistent.
- Never touch unrelated Docker containers on the host.

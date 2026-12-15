#ifndef LLMJP_TOKENIZER_H
#define LLMJP_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LlmjpTokenizerHandle LlmjpTokenizerHandle;
typedef struct LlmjpStreamHandle LlmjpStreamHandle;

typedef struct {
    uint32_t *data;
    size_t len;
} LlmjpTokenArray;

LlmjpTokenizerHandle *llmjp_tok_create_from_file(const char *path);
void llmjp_tok_free(LlmjpTokenizerHandle *handle);

size_t llmjp_tok_vocab_size(const LlmjpTokenizerHandle *handle);
uint32_t llmjp_tok_eos_return_id(const LlmjpTokenizerHandle *handle);
uint32_t llmjp_tok_eos_call_id(const LlmjpTokenizerHandle *handle);

LlmjpTokenArray llmjp_tok_encode(
    const LlmjpTokenizerHandle *handle,
    const char *text,
    bool add_special_tokens
);

char *llmjp_tok_decode(
    const LlmjpTokenizerHandle *handle,
    const uint32_t *ids,
    size_t len,
    bool skip_special_tokens
);

char *llmjp_tok_format_chat_json(
    const LlmjpTokenizerHandle *handle,
    const char *messages_json,
    const char *options_json
);

LlmjpStreamHandle *llmjp_tok_stream_create(
    const LlmjpTokenizerHandle *handle,
    const char *initial_channel
);

char *llmjp_tok_stream_push_json(
    const LlmjpTokenizerHandle *handle,
    LlmjpStreamHandle *stream,
    uint32_t token_id
);

void llmjp_tok_stream_free(LlmjpStreamHandle *stream);
void llmjp_tok_string_free(char *s);
void llmjp_tok_array_free(LlmjpTokenArray arr);

#ifdef __cplusplus
}
#endif

#endif /* LLMJP_TOKENIZER_H */

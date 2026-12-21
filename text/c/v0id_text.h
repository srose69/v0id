/* v0id text layer: byte-level BPE tokenizer (a Hugging Face tokenizer.json), the chat prompt format,
 * a streaming detokenizer and the sampler. Plain C99, no dependencies, no allocation after v0t_load
 * except in v0t_sample with a top_k above V0T_SMALL_K.
 *
 * Together with libv0id (forward pass + KV cache) this is a complete embeddable model:
 *
 *   tok = v0t_load(json, len);
 *   n = v0t_chat_prompt(tok, messages, count, 384, ids, cap);
 *   v0id_forward(ctx, ids, n, 0, 1, logits);
 *   loop: id = v0t_sample(logits, V, ...); if (id == V0T_EOS) break;
 *         k = v0t_stream_push(tok, &st, id, text, sizeof text); v0id_forward(ctx, &id, 1, pos++, 1, logits);
 */
#ifndef V0ID_TEXT_H
#define V0ID_TEXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Special tokens, always ids 0..6. */
enum { V0T_PAD, V0T_UNK, V0T_BOS, V0T_SEP, V0T_EOS, V0T_USER, V0T_ASSISTANT, V0T_SPECIALS };

typedef struct v0t_tokenizer v0t_tokenizer;

/* Parses a tokenizer.json (byte-level BPE). Returns NULL if it is not one. */
v0t_tokenizer* v0t_load(const char* json, size_t len);
void v0t_free(v0t_tokenizer* tok);
int v0t_vocab_size(const v0t_tokenizer* tok);
/* Longest token in bytes: the output buffer v0t_stream_push needs is this + 4. */
int v0t_max_token_bytes(const v0t_tokenizer* tok);

/* UTF-8 text -> ids, special-token spellings in the text are ordinary text. Returns the number of ids
 * (more than cap means the output was cut), or -1 on invalid UTF-8. */
int v0t_encode(const v0t_tokenizer* tok, const char* text, size_t len, int32_t* out, int cap);

/* ids -> UTF-8 bytes, special tokens skipped, no terminator. Returns the byte count (more than cap means cut). */
size_t v0t_decode(const v0t_tokenizer* tok, const int32_t* ids, int n, char* out, size_t cap);

/* BOS (ROLE text SEP)* ASSISTANT for a conversation that ends with a user message; when the cap is hit the
 * newest messages are kept. Returns the id count, or a negative v0t_error. */
typedef struct {
    int role;               /* 0 user, 1 assistant */
    const char* text;       /* UTF-8, not empty after trimming */
    size_t len;
} v0t_message;

enum { V0T_E_ARGS = -1, V0T_E_UTF8 = -2, V0T_E_CAP = -3, V0T_E_ROLE = -4, V0T_E_EMPTY = -5 };
int v0t_chat_prompt(const v0t_tokenizer* tok, const v0t_message* messages, int count, int max_context_tokens,
                    int32_t* out, int cap);

/* Incremental detokenizer: emits only complete UTF-8 characters. */
typedef struct {
    uint8_t pending[4];
    int n;
} v0t_stream;
/* Appends the token's bytes; writes the complete characters now available to out (cap >= max_token_bytes + 4).
 * Returns the byte count. Special tokens add nothing. */
size_t v0t_stream_push(const v0t_tokenizer* tok, v0t_stream* st, int32_t id, char* out, size_t cap);
/* The unfinished tail as U+FFFD, 0 or 3 bytes. */
size_t v0t_stream_flush(v0t_stream* st, char* out, size_t cap);

/* xoshiro256** seeded through splitmix64; the same stream in every language port of this layer. */
typedef struct {
    uint64_t s[4];
} v0t_rng;
void v0t_rng_seed(v0t_rng* rng, uint64_t seed);
uint64_t v0t_rng_next(v0t_rng* rng);
double v0t_rng_uniform(v0t_rng* rng);   /* [0, 1), 53 bits */

typedef struct {
    float temperature;      /* 0 = greedy */
    float top_p;            /* keep the smallest head of the distribution whose mass reaches top_p */
    int top_k;              /* 0 = no limit */
} v0t_sampling;

#define V0T_SMALL_K 128
/* Next token from the logits: banned ids are excluded, temperature, then top-k, then top-p, then a draw.
 * Ties are ordered by id. Returns -1 if nothing can be chosen (all banned or non-finite logits). */
int v0t_sample(const float* logits, int n, const int32_t* banned, int n_banned, v0t_sampling cfg, v0t_rng* rng);
/* The ids a chat model must never emit: every special token but <eos>. */
int v0t_default_banned(int32_t* out);

#ifdef __cplusplus
}
#endif
#endif

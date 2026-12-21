"""Export a built model as plain files any language with a C FFI can load: the compiled kernel
library, the weight blob its offsets are baked against, a C header with the ABI, the config and
the tokenizer. No Python is needed to run the exported model."""
import json
import os
import shutil

HEADER = """/* v0id runtime ABI: {name} ({backend}). Generated; the library only works with weights.bin
 * from this directory (weight offsets and sizes are compiled in). */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define V0ID_VOCAB {vocab}
#define V0ID_CONTEXT_LEN {context_len}
#define V0ID_MAX_TOKENS_PER_CALL {chunk}   /* n_tokens limit of one v0id_forward call */

#ifdef __cplusplus
extern "C" {{
#endif

{create}
/* Process n_tokens ids at positions pos0 .. pos0 + n_tokens - 1. The KV cache is addressed by
 * position: to rewind, call again with a smaller pos0; to continue, pos0 = tokens so far.
 * If want_logits != 0, logits[V0ID_VOCAB] receives the next-token logits after the last id.
 * Returns 0, or 1 (nothing is touched) if n_tokens is outside [1, V0ID_MAX_TOKENS_PER_CALL] or the
 * positions leave [0, V0ID_CONTEXT_LEN). Feed longer prompts in chunks. */
int v0id_forward(void* ctx, const int32_t* ids, int n_tokens, int pos0, int want_logits, float* logits);

void v0id_destroy(void* ctx);

#ifdef __cplusplus
}}
#endif
"""

CREATE = {
    'cpu': ('/* weights: the bytes of weights.bin, kept alive while ctx exists; threads >= 1 */\n'
            'void* v0id_create(const uint8_t* weights, int threads);'),
    'cuda': ('/* weights: host bytes of weights.bin (copied to the device); weight_bytes their size */\n'
             'void* v0id_create(const uint8_t* weights, size_t weight_bytes, int device);'),
}


def export_runtime(session, cfg, meta, tokenizer_json, directory, backend):
    os.makedirs(directory, exist_ok=True)
    library = os.path.join(directory, 'libv0id.so')
    shutil.copy(session.lib_path, library)
    session.blob.tofile(os.path.join(directory, 'weights.bin'))
    with open(os.path.join(directory, 'v0id.h'), 'w', encoding='utf-8') as stream:
        stream.write(HEADER.format(name=meta['name'], backend=backend, vocab=cfg.vocab_size, context_len=cfg.context_len,
                                   chunk=session.chunk, create=CREATE[session.abi]))
    with open(os.path.join(directory, 'tokenizer.json'), 'w', encoding='utf-8') as stream:
        stream.write(tokenizer_json)
    with open(os.path.join(directory, 'model.json'), 'w', encoding='utf-8') as stream:
        json.dump({**meta, 'backend': backend, 'vocab_size': cfg.vocab_size, 'context_len': cfg.context_len,
                   'max_tokens_per_call': session.chunk, 'weights_bytes': int(session.blob.nbytes)}, stream, indent=1)
    return library

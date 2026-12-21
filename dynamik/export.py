"""Export a built model as plain files any language with a C FFI can load: the compiled kernel
library, the weight blob its offsets are baked against, a C header with the ABI, the config and
the tokenizer. No Python is needed to run the exported model."""
import json
import os
import shutil
import subprocess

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
    if backend == 'go':
        return export_go(session, cfg, meta, tokenizer_json, directory)
    if backend == 'wasm':
        return export_web(session, cfg, meta, tokenizer_json, directory)
    if backend in ('java', 'javame'):
        return export_java(session, cfg, meta, tokenizer_json, directory, backend == 'javame')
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


DEMO = '''// A chat with an exported v0id model, and the shortest example of embedding one in a Go program.
//
//   go run ./cmd/chat -message "hello"
//   go run ./cmd/chat -prompt "Once upon a time" -tokens 80
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"v0idmodel/v0id"
	"v0idmodel/v0text"
)

func main() {
	weights := flag.String("weights", "weights.bin", "the weight blob")
	tokenizer := flag.String("tokenizer", "tokenizer.json", "the tokenizer")
	message := flag.String("message", "", "one user message (chat models)")
	prompt := flag.String("prompt", "", "raw text to continue")
	tokens := flag.Int("tokens", 120, "tokens to generate")
	temperature := flag.Float64("temperature", 0.8, "0 = greedy")
	topP := flag.Float64("top-p", 0.9, "")
	topK := flag.Int("top-k", 40, "")
	seed := flag.Uint64("seed", 42, "")
	threads := flag.Int("threads", 4, "goroutines sharing the work")
	ids := flag.Bool("ids", false, "print the generated token ids instead of the text")
	flag.Parse()

	blob, err := os.ReadFile(*weights)
	check(err)
	tokJSON, err := os.ReadFile(*tokenizer)
	check(err)
	tok, err := v0text.Load(tokJSON)
	check(err)
	model, err := v0id.New(blob, *threads)
	check(err)
	defer model.Close()

	var start []int32
	switch {
	case *message != "":
		start, err = tok.ChatPrompt([]v0text.Message{{Text: *message}}, min(384, v0id.ContextLen/2))
		check(err)
	case *prompt != "":
		body, err := tok.Encode(*prompt)
		check(err)
		start = append([]int32{v0text.BOS}, body...)
	default:
		fmt.Fprintln(os.Stderr, "give -message or -prompt")
		os.Exit(2)
	}
	cfg := v0text.Sampling{Temperature: float32(*temperature), TopP: float32(*topP), TopK: *topK}
	var printed strings.Builder
	out, reason, err := v0text.Generate(tok, model.Forward, v0id.Vocab, v0id.ContextLen, v0id.MaxTokensPerCall, start, *tokens, cfg,
		v0text.NewRng(*seed), func(s string) {
			if !*ids {
				fmt.Print(s)
			}
			printed.WriteString(s)
		})
	check(err)
	if *ids {
		fmt.Println(out)
	} else {
		fmt.Println()
	}
	fmt.Fprintf(os.Stderr, "[%d tokens, stopped: %s]\\n", len(out), reason)
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
'''


def export_go(session, cfg, meta, tokenizer_json, directory):
    """A Go module: the generated package v0id, the text layer v0text, weights.bin, tokenizer.json and a demo."""
    from . import ROOT
    from .go import GO_MOD
    out = str(directory)
    for sub in ('v0id', 'v0text', os.path.join('cmd', 'chat')):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    with open(os.path.join(out, 'go.mod'), 'w', encoding='utf-8') as stream:
        stream.write(GO_MOD)
    for name, text in session.package.items():
        with open(os.path.join(out, 'v0id', name), 'w', encoding='utf-8') as stream:
            stream.write(text)
    text_dir = os.path.join(ROOT, 'text', 'go', 'v0text')
    for name in sorted(os.listdir(text_dir)):
        if name.endswith('.go') and not name.endswith('_test.go'):
            shutil.copy(os.path.join(text_dir, name), os.path.join(out, 'v0text', name))
    with open(os.path.join(out, 'cmd', 'chat', 'main.go'), 'w', encoding='utf-8') as stream:
        stream.write(DEMO)
    session.layout.data.tofile(os.path.join(out, 'weights.bin'))
    with open(os.path.join(out, 'tokenizer.json'), 'w', encoding='utf-8') as stream:
        stream.write(tokenizer_json)
    with open(os.path.join(out, 'model.json'), 'w', encoding='utf-8') as stream:
        json.dump({**meta, 'backend': 'go', 'vocab_size': cfg.vocab_size, 'context_len': cfg.context_len,
                   'max_tokens_per_call': 128, 'weights_bytes': int(session.layout.data.nbytes)}, stream, indent=1)
    gofmt = os.path.join(os.path.dirname(os.path.realpath(__import__('shutil').which('go') or '/usr/local/go/bin/go')), 'gofmt')
    if os.path.exists(gofmt):
        subprocess.run([gofmt, '-w', out], capture_output=True)
    return out


def export_web(model, cfg, meta, tokenizer_json, directory):
    """A folder of static files: v0id.wasm, weights.bin, tokenizer.json, model.json, the JavaScript that runs them and a
    demo page. Serve it with any web server; <v0id-chat src="folder/"> puts the model in a page."""
    from . import ROOT
    out = str(directory)
    os.makedirs(out, exist_ok=True)
    shutil.copy(model.wasm, os.path.join(out, 'v0id.wasm'))
    files = {'wasm': 'v0id.wasm', 'weights': 'weights.bin', 'tokenizer': 'tokenizer.json'}
    if getattr(model, 'wasm_mt', None):
        shutil.copy(model.wasm_mt, os.path.join(out, 'v0id-mt.wasm'))
        files['wasm_mt'] = 'v0id-mt.wasm'
    model.layout.data.tofile(os.path.join(out, 'weights.bin'))
    with open(os.path.join(out, 'tokenizer.json'), 'w', encoding='utf-8') as stream:
        stream.write(tokenizer_json)
    with open(os.path.join(out, 'model.json'), 'w', encoding='utf-8') as stream:
        json.dump({**meta, 'backend': 'wasm', 'vocab_size': cfg.vocab_size, 'context_len': cfg.context_len, 'max_tokens_per_call': 128,
                   'weights_bytes': int(model.layout.data.nbytes), 'files': files},
                  stream, indent=1)
    shutil.copy(os.path.join(ROOT, 'text', 'js', 'v0text.js'), out)
    for name in ('v0id.js', 'v0id-worker.js', 'v0id-chat.js', 'index.html', 'cli.mjs', 'serve.py'):
        shutil.copy(os.path.join(ROOT, 'web', name), out)
    return out


def export_java(session, cfg, meta, tokenizer_json, directory, me):
    """Java sources: the model (v0id), the text layer (v0text), weights.bin, tokenizer.bin and, for Java SE, a chat program;
    for Java ME (feature phones) a MIDlet, the resources of its JAR and build.py, which makes the .jar and .jad."""
    from . import ROOT
    from .tokbin import tokenizer_bin
    out = str(directory)
    for name, text in session.package.items():
        # the SIMD dot product needs --add-modules jdk.incubator.vector to compile: kept apart, build.sh adds it when it can
        path = os.path.join(out, 'src-vector' if name.endswith('VectorDot.java') else 'src', name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as stream:
            stream.write(text)
    os.makedirs(os.path.join(out, 'src', 'v0text'), exist_ok=True)
    text_dir = os.path.join(ROOT, 'text', 'java', 'v0text')
    for name in sorted(os.listdir(text_dir)):
        if name.endswith('.java'):
            shutil.copy(os.path.join(text_dir, name), os.path.join(out, 'src', 'v0text', name))
    blob, tokenizer = session.layout.data, tokenizer_bin(tokenizer_json)
    info = {**meta, 'backend': 'javame' if me else 'java', 'vocab_size': cfg.vocab_size, 'context_len': cfg.context_len,
            'max_tokens_per_call': 128, 'weights_bytes': int(blob.nbytes), 'tokenizer_bytes': len(tokenizer)}
    if me:
        os.makedirs(os.path.join(out, 'res'), exist_ok=True)
        shutil.copy(os.path.join(ROOT, 'text', 'java', 'demo', 'V0idMidlet.java'), os.path.join(out, 'src', 'V0idMidlet.java'))
        shutil.copy(os.path.join(ROOT, 'dynamik', 'javame.py'), os.path.join(out, 'build.py'))
        blob.tofile(os.path.join(out, 'res', 'weights.bin'))
        with open(os.path.join(out, 'res', 'tokenizer.bin'), 'wb') as stream:
            stream.write(tokenizer)
    else:
        shutil.copy(os.path.join(ROOT, 'text', 'java', 'demo', 'Chat.java'), os.path.join(out, 'src', 'Chat.java'))
        blob.tofile(os.path.join(out, 'weights.bin'))
        with open(os.path.join(out, 'tokenizer.bin'), 'wb') as stream:
            stream.write(tokenizer)
        with open(os.path.join(out, 'tokenizer.json'), 'w', encoding='utf-8') as stream:
            stream.write(tokenizer_json)
        with open(os.path.join(out, 'build.sh'), 'w', encoding='utf-8') as stream:
            stream.write('''#!/bin/sh
# Java 8 or newer.   ./build.sh && java -cp classes Chat --message "hello"
# With the Vector API (jdk.incubator.vector, JDK 16+) the dot products run on SIMD vectors, about twice as fast:
#                    java --add-modules jdk.incubator.vector -cp classes Chat --message "hello"
mkdir -p classes && javac -nowarn -d classes $(find src -name '*.java') || exit 1
if [ -d src-vector ] && java --list-modules | grep -q jdk.incubator.vector; then
  javac -nowarn --add-modules jdk.incubator.vector -cp classes -d classes $(find src-vector -name '*.java') && echo "built with the Vector API: run java with --add-modules jdk.incubator.vector"
fi
''')
        os.chmod(os.path.join(out, 'build.sh'), 0o755)
    with open(os.path.join(out, 'model.json'), 'w', encoding='utf-8') as stream:
        json.dump(info, stream, indent=1)
    return out

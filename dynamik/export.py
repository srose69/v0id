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
    if backend == 'javashards':
        raise ValueError('export the shards with chat.py --backend javashards --shards N --export DIR')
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
	system := flag.String("system", "", "a system message (chat models)")
	effort := flag.String("effort", "high", "reasoning effort: xhigh, high, low or off (off closes the thinking before the model starts)")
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
		level, err := v0text.ParseEffort(*effort)
		check(err)
		var messages []v0text.Message
		if *system != "" {
			messages = append(messages, v0text.Message{Role: v0text.RoleSystem, Text: *system})
		}
		messages = append(messages, v0text.Message{Role: v0text.RoleUser, Text: *message})
		start, err = tok.ChatPrompt(messages, min(384, v0id.ContextLen/2), v0text.ChatOptions{Effort: level})
		check(err)
	case *prompt != "":
		start, err = tok.Encode(*prompt) // raw text: no BOS, the first token is the first token of the text
		check(err)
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
        for name in ('V0idMidlet', 'ChatCanvas', 'ChatEngine', 'V0idWeights'):
            shutil.copy(os.path.join(ROOT, 'text', 'java', 'demo', name + '.java'), os.path.join(out, 'src', name + '.java'))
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


PERMISSIONS = 'javax.microedition.io.Connector.socket'


def export_shards(cfg, state, meta, tokenizer_json, directory, n, provision=False):
    """A model split by layers into up to n packages, each a Java ME MIDlet holding only its own weights in RAM: shardK/ (one per
    device), client/ (the chat screen and the tokenizer) and desktop/ (the same shards as plain Java processes, to run them on a PC
    or to try everything on one machine). provision=True keeps the weights out of the JARs (old phones limit them to 64-500 KB):
    they go to provision/shardK.bin and `python provision.py HOST PORT FILE` sends them to a waiting shard, which keeps them in
    its record store."""
    from . import ROOT
    from .java import SHARD_MAIN, build_shards, kernel_files
    from .tokbin import tokenizer_bin
    out = str(directory)
    parts = build_shards(cfg, state, n)
    demo = os.path.join(ROOT, 'text', 'java', 'demo')
    kernels = kernel_files(True)

    def write(folder, files):
        for name, text in files.items():
            path = os.path.join(folder, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as stream:
                stream.write(text)

    def copy_demo(folder, names):
        for name in names:
            shutil.copy(os.path.join(demo, name + '.java'), os.path.join(folder, 'src', name + '.java'))

    def package(folder, name, midlet, jad):
        with open(os.path.join(folder, 'package.json'), 'w', encoding='utf-8') as stream:
            json.dump({'name': name, 'midlet': midlet, 'jad': {**jad, 'MIDlet-Permissions': PERMISSIONS + ('' if midlet == 'V0idClientMidlet' else ',javax.microedition.io.Connector.serversocket')}}, stream, indent=1)
        shutil.copy(os.path.join(ROOT, 'dynamik', 'javame.py'), os.path.join(folder, 'build.py'))

    ranges = []
    for k, (first, last, lo, hi, layout, source) in enumerate(parts):
        folder = os.path.join(out, f'shard{k}')
        write(os.path.join(folder, 'src'), {**kernels, 'v0id/Shard.java': source})
        copy_demo(folder, ('V0idShardMidlet', 'V0idWeights'))
        if provision:
            os.makedirs(os.path.join(out, 'provision'), exist_ok=True)
            layout.data.tofile(os.path.join(out, 'provision', f'shard{k}.bin'))
        else:
            os.makedirs(os.path.join(folder, 'res'), exist_ok=True)
            layout.data.tofile(os.path.join(folder, 'res', 'weights.bin'))
        package(folder, f'V0idShard{k}', 'V0idShardMidlet', {'Shard-Listen': 5001 + k, 'Shard-Next': '' if last else f'socket://NEXT_HOST:{5002 + k}'})
        ranges.append({'shard': k, 'layers': [lo, hi], 'weights_bytes': int(layout.data.nbytes), 'first': first, 'last': last})
    client = os.path.join(out, 'client')
    info = (f'package v0id;\n\n/** The size of the model the client talks to. */\npublic final class ModelInfo {{\n    private ModelInfo() {{}}\n\n'
            f'    public static final int VOCAB = {cfg.vocab_size}, CONTEXT_LEN = {cfg.context_len}, CHUNK = 128;\n'
            f'    public static final String NAME = "{meta.get("name", "v0id")}";\n}}\n')
    write(os.path.join(client, 'src'), {**kernels, 'v0id/ModelInfo.java': info})
    os.makedirs(os.path.join(client, 'src', 'v0text'), exist_ok=True)
    text_dir = os.path.join(ROOT, 'text', 'java', 'v0text')
    for name in sorted(os.listdir(text_dir)):
        if name.endswith('.java'):
            shutil.copy(os.path.join(text_dir, name), os.path.join(client, 'src', 'v0text', name))
    copy_demo(client, ('V0idClientMidlet', 'ChatCanvas', 'ChatEngine', 'V0idWeights'))
    os.makedirs(os.path.join(client, 'res'), exist_ok=True)
    with open(os.path.join(client, 'res', 'tokenizer.bin'), 'wb') as stream:
        stream.write(tokenizer_bin(tokenizer_json))
    package(client, 'V0idClient', 'V0idClientMidlet', {'Shard-First': 'socket://FIRST_HOST:5001'})
    desktop = os.path.join(out, 'desktop')
    for k, (first, last, lo, hi, layout, source) in enumerate(parts):
        write(os.path.join(desktop, f'shard{k}', 'v0id'), {'Shard.java': source})
        layout.data.tofile(os.path.join(desktop, f'shard{k}', 'weights.bin'))
    write(desktop, {'v0id/' + n.split('/')[1]: t for n, t in kernels.items()})
    write(desktop, {'ShardMain.java': SHARD_MAIN})
    lines = ['#!/bin/sh', '# Runs the shards as processes on this machine, chained over loopback TCP (shard0 listens on 5001, shard1 on 5002, ...; BASE_PORT=6000 moves them).',
             '# A phone with the client MIDlet (Shard-First = socket://THIS_MACHINE:5001) or `python -m` anything speaking v0id.Wire can chat with them.',
             'cd "$(dirname "$0")"', 'P0=${BASE_PORT:-5001}']
    for k in range(len(parts)):
        lines.append(f'mkdir -p classes{k} && javac -nowarn -d classes{k} v0id/*.java shard{k}/v0id/Shard.java ShardMain.java || exit 1')
    for k in reversed(range(len(parts))):
        nxt = '' if k == len(parts) - 1 else f' $((P0 + {k + 1}))'
        lines.append(f'java -cp classes{k} ShardMain shard{k}/weights.bin $((P0 + {k})){nxt} &')
    lines.append('wait')
    with open(os.path.join(desktop, 'run-local.sh'), 'w', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')
    os.chmod(os.path.join(desktop, 'run-local.sh'), 0o755)
    with open(os.path.join(out, 'provision.py'), 'w', encoding='utf-8') as stream:
        stream.write(PROVISION)
    with open(os.path.join(out, 'model.json'), 'w', encoding='utf-8') as stream:
        json.dump({**meta, 'backend': 'javashards', 'vocab_size': cfg.vocab_size, 'context_len': cfg.context_len, 'shards': ranges,
                   'provision': provision}, stream, indent=1)
    return out


PROVISION = '''"""Sends a weights file to a shard that is waiting for it (a v0id shard MIDlet started without weights):

    python provision.py HOST PORT provision/shard0.bin

The shard keeps the weights in its record store, so this is needed once.
"""
import socket
import struct
import sys

host, port, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
data = open(path, 'rb').read()
with socket.create_connection((host, port), timeout=60) as s:
    s.sendall(struct.pack('>ii', 3, len(data)) + data)
print(f'sent {len(data)} bytes to {host}:{port}')
'''

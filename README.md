# v0id

**Design your own small language model in a YAML file, train it, and run it on kernels that are
generated for exactly that model, from any language that can call a C library.**

v0id is not one network. It is a design space: a stem, a residual stream and a list of layers, where
every layer chooses its own attention timescales, K/V sharing, FFN (dense or mixture-of-experts)
and depth. Around it sits the full path from text to a binary you can ship: training with Muon or
4-bit (NVFP4) quantization-aware training, a single-file model format, and runtimes whose
kernels are produced from the config, not written for a fixed shape.

P.S: I❤️⭐️

## License

v0id is licensed under the **Apache License 2.0 with Commons Clause 1.0**.
See [LICENSE](LICENSE) for the full terms.

This is a **source-available** project, not OSI-approved open source. Commons Clause
restricts selling products or services whose value derives entirely or substantially
from v0id's functionality, including qualifying paid hosting and support services.
It does not prohibit all commercial use. Required license and attribution notices
must include Commons Clause.

<details>
<summary><b>Features</b></summary>

**Stem and head**
- Factorized token embeddings: a `[vocab, embedding_dim]` table lifted to `dim` by a projection.
- Tied output head: ALBERT-style (`dim → embedding_dim`, GELU, LayerNorm), decoded through the same table, so the vocabulary matrix exists once.
- Per-layer embeddings (PLE, as in Gemma 3n): a second table plus a projection of the first embedding, read after a layer through a gate; `ple_dim` sets the width, `ple: false` turns it off for one layer, `ple_dim: null` for the whole model.
- Configurable `context_len`: KV-cache capacity in the runtime, length checks in training, default training length for YaRN.

**Positions**
- RoPE.
- YaRN context extension (`factor`, `original_max_len`, `beta_fast`, `beta_slow`, `attention_factor`), one function for training and every runtime.

**Residual stream**
- `mhc`: several residual streams with pre-mix, post-scale and a Sinkhorn-normalized stream-mixing matrix (`streams`, `sinkhorn_iters`).
- `gate`: GTrXL-style gated residual.
- `plain`: `x + branch`.

**Layers** (a list, each layer parameterized on its own)
- `block`: attention and an FFN.
- `recurrent`: an FFN applied `loops` times with shared weights, depth without parameters.
- Attention-free layers: any `recurrent` layer, so a model can have attention in 2 layers out of 8.

**Attention**
- Grouped-query attention: `heads`, `kv_heads`, `head_dim`.
- Per-layer local window (`window`).
- Several window scales in one layer: `window: [64, 512, 8192]` computes one attention per scale over the same q/k/v, and a learned gate per head and token mixes them.
- K/V sharing between layers (`kv_from`): the layer adds no KV cache of its own.
- Attention stride (`keep: {every, offset, mode: attn}`): every token runs the FFN, only every N-th token attends and is written to the layer's KV cache, as in [LoomFormer-Paraplex](https://github.com/srose69/Loomformer-Paraplex).
- Layer skip (`keep: {every, offset, mode: skip}`): the other tokens bypass the whole layer, with no attention, FFN or PLE compute.
- Staggered offsets: layers with different `offset` split the tokens between their KV caches (`every: 3`, offsets 0, 1, 2: each token is stored once, KV memory ÷ 3).
- RoPE, windows and the visible-slot range always use true token positions, not cache slots.

**FFN**
- SwiMGLU: one shared weight and four binary masks, stored as 1 bit per weight.
- Mixture of experts: `experts`, `top_k`, a `shared` always-on expert, aux-loss-free load balancing through a router bias (`router_bias_lr`).
- Per-layer choice between the two.

**Training**
- `--pt` on `.txt`/`.md`/`.jsonl`, `--sft` on `{"messages": [...]}` dialogues, only the reply is supervised.
- Telegram exports (`--tgx`): one person, several (`--tgx-target a b c`) or the N most trainable ones (`--tgx-top N`), several exports at once, merged in time order, newest messages for validation and test.
- `python -m training.tgx`: lists the senders of an export with their `from_id` and trainable dialogue counts.
- Optimizers: AdamW, Muon (hidden matrices) with AdamW for the rest, `adamwqat`.
- NVFP4 quantization-aware training: weights trained in place as NVFP4 without a master copy; `e4m3` or `ue5m3` block scales.
- Byte-level BPE tokenizer trained on your data (or your own `--tokenizer`).
- Run directory with `best.pt`, `last.pt`, `train.log`, `history.jsonl`, `metrics.json`.

**Model file**
- One `.srs` file: config, weights, tokenizer.
- Weight formats `fp32`, `fp16`, `nvfp4`; `--half-dense` keeps large dense tensors (such as the PLE table) in fp16 beside NVFP4 weights.
- The resolved config is baked into the bundle and read by the runtime; no torch is needed to run it.

**Runtimes**
- Kernels generated from the config for exactly that model: layers unrolled, sizes, formats and weight offsets baked in, compiled once and cached next to the bundle.
- Backends: `cpp` (AVX2/FMA, own thread pool, software prefetch), `zig`, `cuda`, `go` (no cgo, no assembly), `java` (Java SE, optional Vector API), `javame` (a MIDlet for feature phones: CLDC 1.1 + MIDP 2.0), `wasm` (the Zig kernels in a browser, SIMD128), `php`.
- fp16 is converted in registers; NVFP4 is multiplied straight from the packed codes, never expanded.
- PHP backend: matrix products through FFI to a CBLAS library (OpenBLAS or the system BLAS), a pure-PHP fallback, worker processes with shared memory.
- `chat.py --export DIR`: `libv0id.so`, `weights.bin` and a C header, a three-function ABI for any language with a C FFI. With `--backend go` it writes a ready Go module instead: the model as a Go package, the text layer, the weights and a chat program.
- `chat.py --export DIR --backend wasm`: a folder of static files; `<v0id-chat src="DIR/">` runs the model in a web page, no server code, nothing leaves the browser.
- Text layer (byte-level BPE tokenizer for a `tokenizer.json`, the 33 special tokens of Qwen4 and its ChatML chat format with a system turn, thinking and tool calls, UTF-8-safe streaming detokenizer, top-k/top-p sampler with a reproducible random stream) in C (`text/c`), Go (`text/go`), JavaScript (`text/js`) and Java (`text/java`, also the CLDC subset for phones), tested against the Python implementation.
- Out-of-range calls return an error code and touch no memory; long prompts are split into chunks.
- Chat, raw continuation, `--bench` and `--info` from one entry point.

**Tests**
- Every backend is compared with the PyTorch model on a matrix of layer layouts: gate or mHC residual, with or without PLE, several windows, MoE, recurrent layers, both `keep` modes.
- Every shipped config builds and runs; the smaller ones are also checked against the generated runtimes.

**Ready configs:** 13 of them, from a 1M nano to a 135M MoE, listed in [docs/config.md](docs/config.md#shipped-configs).

</details>

## Train it on your own chats

Point it at a Telegram export and get a model that answers the way the people in that chat answer. All of it
runs on your machine; nothing is uploaded anywhere.

```bash
# Telegram Desktop: Export chat history, format "Machine-readable JSON" -> result.json
python -m training.tgx result.json                  # who is in there: from_id, messages, replies, trainable dialogues

python train.py --sft result.json --tgx --tgx-target user123                  # answer like one person
python train.py --sft result.json --tgx --tgx-target user123 user456 user789  # ...like several of them: a fatter sample
python train.py --sft a.json b.json --tgx --tgx-top 5                         # the 5 most trainable people of every export

python pack.py runs/<run>/best.pt -o chat.srs && python chat.py chat.srs
```

- **Examples are real replies.** Every training example is one reply by a chosen person plus the chain of
  messages it explicitly replies to (`--tgx-context`, default 6), never neighbouring chatter. Forwards, self-replies
  and exact duplicates are skipped; only the reply is trained on.
- **More ids, more data.** Each chosen person contributes their replies from their own side of the conversation
  (everyone else, other chosen people included, is the user), all merged in time order; several exports can be
  given at once. The newest messages become validation and test, so the model is judged on what it has not seen.
  One person gives one voice; several give the voice they share.
- **Pretrain on the whole chat first.** `python train.py --pt result.json --tgx` learns the language of the chat from
  every text message, then `--sft ... --init runs/pt/best.pt` teaches it to answer. The tokenizer is trained on your
  text only (or pass `--tokenizer`).
- The same flags work with any other data: `.txt` / `.jsonl` corpora and `{"messages": [...]}` dialogues, see
  [docs/guide.md](docs/guide.md#2-training).

## Why

- **Compose, don't fork.** A different task needs a different net: change the YAML, not the code.
  Per-layer attention windows (several timescales mixed by a learned gate), `kv_from` to share K/V
  across layers, token schedules that write each token to only some layers' KV caches (every third
  token per layer, staggered; the `attn` mode follows
  [LoomFormer-Paraplex](https://github.com/srose69/Loomformer-Paraplex)), MoE with a shared expert, recurrent layers that reuse weights for depth without
  parameters, mHC residual streams, per-layer embeddings, YaRN for context extension, a configurable
  context length. Two very different models are below; both are the same code.
- **Train it on your own chats.** `--pt` on text, `--sft` on dialogues, and Telegram exports straight from the
  app with `--tgx` (one person or many);
  AdamW, Muon, or `adamwqat`, which trains weights directly as NVFP4 with no master copy.
- **Ship one file.** `pack.py` writes an `.srs`: config, weights (fp32 / fp16 / NVFP4, SwiMGLU masks as
  1 bit per weight) and tokenizer. The runtime needs no torch.
- **Kernels fitted to the model.** The generator unrolls your layers, bakes every size, format and
  weight offset into the source, compiles it once and caches it. Weights are used as stored: fp16 is
  converted in registers, NVFP4 codes are decoded in registers and multiplied without ever being
  expanded in memory.
- **Hackable at every level.** The hand-written kernels are small files, one per concern
  (`gemm`, `attention`, `moe`, …) in `primitives/<language>/`. Tune one, replace one, or add a
  language: a backend is a generator plus those primitives, and the test-suite checks any backend
  against the PyTorch model on every layer layout automatically.
- **Embed anywhere.** `chat.py --export DIR` writes `libv0id.so`, `weights.bin` and a C header. The
  ABI is three functions. Call it from C, C++, Rust, Zig, Python, Node, Java, C#, PHP (through FFI), a game
  engine, a plugin host: anything that can load a shared library. The library is the forward pass and the
  KV cache; the tokenizer, the chat prompt format and the sampler are a second small C file (`text/c`) with
  no dependencies. Where FFI is awkward there are native backends: **Go** (`--backend go`) exports a plain
  Go module, no cgo, with the model, the tokenizer and the sampler in Go and a chat program to start from;
  **WebAssembly** (`--backend wasm`) exports a folder of static files and one HTML tag puts the model in a
  page; **PHP** runs in the interpreter itself.

## Two models, one codebase

A small, fast chat model with six shallow blocks and a single local window:

```yaml
context_len: 1024
dim: 192
embedding_dim: 48
ple_dim: 96
rope: {type: default}
residual: {type: gate}
layers:
  - {type: block, attn: {heads: 6, kv_heads: 2, head_dim: 32, window: 256},
     ffn: {kind: swimglu, hidden: 384}}
  - {type: block, attn: {heads: 6, kv_heads: 2, head_dim: 32, window: 256, kv_from: 0},
     ffn: {kind: swimglu, hidden: 384}}
  - {type: block, attn: {heads: 6, kv_heads: 2, head_dim: 32, window: 256, kv_from: 0},
     ffn: {kind: swimglu, hidden: 384}}
  - {type: recurrent, ffn: {kind: swimglu, hidden: 384}, loops: 3}
```

A long-context model whose first layer reads three timescales through a learned gate, followed by a
mixture-of-experts layer, trained at 2k and run at 8k:

```yaml
context_len: 8192
dim: 256
embedding_dim: 64
ple_dim: 256
rope: {type: yarn, factor: 4.0}          # original_max_len resolves to 2048
residual: {type: mhc, streams: 4}
layers:
  - type: block
    attn: {heads: 4, kv_heads: 2, head_dim: 64, window: [64, 512, 8192]}   # three timescales, gated per head
    ffn:  {kind: moe, hidden: 256, experts: 16, top_k: 4, shared: true}
  - type: block
    attn: {heads: 4, kv_heads: 2, head_dim: 64, window: 1024, kv_from: 0}
    ffn:  {kind: swimglu, hidden: 256}
  - type: recurrent
    ffn:  {kind: swimglu, hidden: 256}
    loops: 2
```

What a layer can be:

| layer | choices |
|---|---|
| `block` | GQA attention (`heads`, `kv_heads`, `head_dim`; `window`: one size or a list of timescales; `kv_from`: reuse an earlier layer's K/V) + FFN |
| any layer | `keep: {every, offset, mode}`: which token positions the layer processes and writes to its KV cache (`skip` bypasses the layer for the others, `attn` keeps their FFN but not their attention); layers with different offsets split the tokens between their caches |
| `recurrent` | an FFN applied `loops` times with shared weights, no attention |
| `ffn` | `swimglu` (one shared weight, four binary masks), or `moe` (`experts`, `top_k`, optional `shared` expert, aux-loss-free balancing) |
| stem | `dim`, factorized `embedding_dim` with a tied head, `ple_dim` per-layer embeddings, `residual` (`mhc` / `gate` / `plain`), `rope` (`default` / `yarn`), `context_len` |

Every key and constraint, and fifteen ready configs (from a 0.24M one for feature phones through a 1M nano to a 135M MoE, a KV split three ways, sparse
attention, depth by looping, NVFP4-shaped): [docs/config.md](docs/config.md). The math and the machinery:
[docs/guide.md](docs/guide.md).

## Quick start

```bash
pip install -r requirements.txt

python train.py --pt corpus/ --config models/configs/v0id-33m.yaml --out runs/pt
python train.py --sft dialogues.jsonl --init runs/pt/best.pt --out runs/sft
python train.py --sft result.json --tgx --tgx-target user123 user456 --init runs/pt/best.pt   # Telegram export, two people
# batch size, steps, learning rate...: the `train:` section of the model YAML (docs/config.md); a flag overrides it
# 4-bit weights, trained as 4-bit: add  --optim adamwqat   (mlops-optimizers, CUDA), or use v0id-q4 / v0id-10m, whose YAML says so

python pack.py runs/sft/best.pt -o model.srs        # --dtype fp16 | nvfp4 | auto
python chat.py model.srs                            # --backend cpp|zig|cuda, --message, --prompt, --bench
python chat.py model.srs --export dist/             # libv0id.so + weights.bin + v0id.h
python serve.py model.srs --port 8000               # an OpenAI-compatible API on http://0.0.0.0:8000/v1 (--backend cpp|zig|cuda|go)
```

## On a feature phone

```bash
python chat.py pocket.srs --backend javame --export phone/        # pocket.srs: a model from models/configs/v0id-pocket.yaml
python phone/build.py phone/                                      # -> phone/V0id.jar + V0id.jad   (a JDK 8+ and Maven Central access, once)
```

To see words on the screen instead of noise, train a small model on this repository's own docs, with NVFP4 quantization-aware training. `v0id-10m` (10.2M parameters,
every feature of the architecture) packs to 5 MiB, needs a 1.3 MiB offload buffer, and takes about 25 minutes on one GPU:

```bash
python train.py --pt docs README.md --config models/configs/v0id-10m.yaml --device cuda:0 --out runs/10m-docs     # batch, steps, optimizer: the `train:` section of the YAML
python pack.py runs/10m-docs/best.pt -o 10m.srs --half-dense      # QAT -> NVFP4 layers, fp16 token tables (without --half-dense the tables stay fp32: a bigger file)
python chat.py 10m.srs --prompt "## On a feature phone"           # a quick look; then --backend javame --export phone/ as above
```

The corpus is about 20 thousand tokens, so the model learns the docs by heart: that is enough for screenshots, not a measure of quality.

`V0id.jar` is a MIDlet for **Java ME, CLDC 1.1 + MIDP 2.0**: the model, the tokenizer, the sampler and a small chat screen in one
JAR (weights and tokenizer inside it), class files version 47 with CLDC StackMaps. The build compiles against the real
CLDC/MIDP API stubs, scans the bytecode for library members a phone does not have (`Math.exp`, `StringBuilder`, collections: the
stubs let those through, the scan does not), and runs ProGuard with `-microedition`. A phone has a heap of 1-4 MB, so the model has
to be small: the shipped `v0id-pocket` (0.24M parameters) is about 0.5 MB in fp16 and 0.6 MB with the tokenizer in the JAR; the
weights stay in one `byte[]` and every matrix is decoded a row at a time. The kernels, the tokenizer and the sampler are the same
files as the desktop Java ones, written in the CLDC subset.

![the chat screen of the MIDlet](assets/phone-chat.png)

The chat screen is drawn on a `Canvas` (a header with the state, your messages as blue bubbles on the right, the model's as white
ones on the left with word wrap, the reply growing token by token, a typing indicator, scrolling with the keys or a drag, a footer
with tokens/s), text goes in through a `TextBox`, soft keys are ordinary MIDP commands.

What is verified: the generated code and the post-processed bytecode (version 47) compute the model like PyTorch on a JVM, the text
layer matches the reference, the build gate rejects what CLDC lacks, and the MIDlet runs in **MicroEmulator** on a virtual display
(`tests/test_java.py`, driven by clicks and typing, screenshots checked). That run found a real bug the other checks could not: a
class literal in a version-47 class file is a `VerifyError` on a phone; the build now rejects it. What is not: a real handset, so the
speed there is unmeasured (expect seconds per token on an old one).

### A model bigger than one phone's heap

Two ways, and they combine. **Offload**: the weights stay in the record store (RMS, or are copied there from the JAR in chunks on the first start) and a
single buffer, the size of the largest group of weights in use at a time (one layer, the token table), is refilled from it as the layers run; the
MIDlet switches to this by itself when the free heap is smaller than the blob (or with the JAD attribute `Weights-Offload: true`). The price is the
reads: in MicroEmulator, whose RMS is a fast file, the pocket model runs ~1580 tok/s from RAM and ~1400 tok/s offloaded; on a phone the record store
is far slower, so measure it there. The per-layer embedding (PLE) table is never loaded whole: its rows are read from the source one token at a time.
The 33M model packed with `python pack.py CKPT --dtype nvfp4 --half-dense` (NVFP4 layers, fp16 token tables) is a 39.7 MiB blob and needs a **2.15 MiB**
buffer; without `--half-dense` the NVFP4 pack keeps the tables in fp32 and is *bigger* (73.7 MiB) than the fp16 one (47.7 MiB), so use it for phones. It gives
the same logits as the C++ backend (diff 7e-6) in RAM and offloaded; on a desktop JVM, one thread, ~149 tok/s from RAM and ~128 offloaded (the source was a
copy in RAM, so this is the cost of the buffer switching, not of a record store). That is the 33M model's weights, not its other memory (K/V cache, activations),
and not a verdict on a handset: it still has to fit the heap of the phone. **Shards**, below, spread the layers over several devices.

### Shards

A heap belongs to one VM, so the MIDlets of a suite share it and splitting a model inside one phone gains nothing. Split it over
**several VMs** instead, each holding the weights of a few layers in its own RAM, the hidden state travelling between them as bytes:

```bash
python chat.py model.srs --backend javashards --shards 3 --export phones/      # --provision keeps the weights out of the JARs
# phones/shard0 .. shardN-1   one MIDlet each:  V0idShardN.jar / .jad     phones/client   the chat screen + tokenizer: V0idClient.jar
# phones/desktop/run-local.sh the same shards as plain Java processes on a PC (BASE_PORT=...); phones/provision.py sends weights
```

Each shard listens on the port in its JAD (`Shard-Listen`) and connects to the next one (`Shard-Next`, a `socket://host:port` URL
or anything else the Generic Connection Framework opens); the client points at the first (`Shard-First`). The split never cuts a
`kv_from` group, the first shard holds the token tables, the last one the head. Weights come from the JAR, from the record store
(RMS, loaded whole into RAM at start), or are sent once to a waiting shard (`--provision`, `python provision.py HOST PORT FILE`) and
kept in RMS, so the JAR can stay small. Verified: the model split over separate JVM processes chained over TCP matches PyTorch on every
layer layout (also with offloaded weights), the exported desktop runner serves it, and **two shard MIDlets and the client run in three MicroEmulator
instances talking over sockets** (`tests/test_java.py`): about 11 tok/s for the pocket model, a token crossing every link twice. Not verified: real
phones, Bluetooth links.

![two shards and a client in three emulators](assets/phone-shards.png)

## In a web page

![the v0id-chat element in a page](assets/web-chat.png)

```bash
python chat.py model.srs --backend wasm --export site/model     # v0id.wasm, weights.bin, tokenizer.json, the JavaScript, a demo page
```

```html
<script type="module" src="/model/v0id-chat.js"></script>
<v0id-chat src="/model/"></v0id-chat>
```

The weights are fetched once and used in place from the WebAssembly memory; the tokenizer, the chat prompt and the sampler are
plain JavaScript (`v0text.js`), so the page needs nothing else. For your own interface use `loadModel(url)` from `v0id.js`:
`const m = await loadModel('/model/'); await m.chat([{ text: 'hello' }], { onText, effort: 'off' })`. The box has a selector for how much the model thinks before it answers
(`effort` attribute: off, low, high, xhigh): the thinking shows live in a block that folds when the answer starts, and a tool call is shown as a chip. `python serve.py` in the export folder serves it with the two headers that let a page share memory between threads
(`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`); with them the model runs on up to 8
Web Workers (about 2.7× the decode speed of one thread), without them, on any static server, it quietly stays on one. `node cli.mjs FOLDER --message "hello"` runs the same code
without a browser.

## An OpenAI-compatible server

```bash
python serve.py model.srs --port 8000 --api-key SECRET         # --backend cpp (default) | zig | cuda | go; --effort high to let it think by default
curl localhost:8000/v1/chat/completions -H 'Authorization: Bearer SECRET' -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user", "content": "hello"}], "stream": true}'
```

`/v1/chat/completions` (streaming too), `/v1/completions`, `/v1/models`, `/health`. Any OpenAI client works with `base_url="http://HOST:8000/v1"`:
tools in, `tool_calls` out, the thinking as `reasoning_content`, `reasoning_effort`, stop strings, `include_usage`. It listens on every interface by
default, which is what makes it reachable from other machines: set `--api-key` (or `$V0ID_API_KEY`), or `--host 127.0.0.1` for this machine only. Details and limits (one
request at a time, no images) are in [docs/guide.md](docs/guide.md). Not to be confused with the `serve.py` in a web export, a static file server.

## Embedding the exported model

```c
#include "v0id.h"                       /* void* v0id_create(const uint8_t* weights, int threads);
                                           void  v0id_forward(void* ctx, const int32_t* ids, int n, int pos0,
                                                              int want_logits, float* logits);
                                           void  v0id_destroy(void* ctx);                                  */
void* ctx = v0id_create(weights_bin_bytes, 8);
v0id_forward(ctx, prompt_ids, n, 0, 1, logits);       /* logits[V0ID_VOCAB] after the last prompt token */
v0id_forward(ctx, &next_id, 1, n, 1, logits);         /* the KV cache is addressed by position          */
```

The same weights and the same call sequence work from any language with a C FFI (checked here from
C, from plain `ctypes` and from PHP's FFI; the CUDA library takes `(weights, bytes, device)` instead of `threads`, see
the generated header). Tokenization is up to the host: `tokenizer.json` is a standard Hugging Face
tokenizers file.

## Backends and speed

`chat.py` reads the bundle's `config.json`; `dynamik/<backend>.py` writes source specialized for it
and compiles it into `.v0id_kernels/` next to the bundle.

| backend | status | how it computes | decode tok/s | prefill tok/s | hardware |
|---|---|---|---:|---:|---|
| `cpp` | works | AVX2/FMA, own thread pool with spin barriers, software prefetch | **4600** (1 thread: 2100) | 30 000 (1 thread: 12 500) | i5-14600KF, 8 threads |
| `zig` | works | the same design in Zig: `@Vector`, comptime sizes, NVFP4 by integer arithmetic | **4600** (1 thread: 2100) | 30 000 (1 thread: 12 500) | i5-14600KF, 8 threads |
| `cuda` | works | warp-per-row kernels on the same formats | 730 (launch-bound) | 23 000 | Tesla P4 |
| `go` | works | plain Go: no cgo, no assembly, rows decoded on the fly, goroutine pool; exports as a Go module | **1250** (1 thread: 395) | 6000 (1 thread: 1570) | i5-14600KF, 8 goroutines |
| `java` | works | Java SE 8+: no native code, a thread pool, f32/f16 matrices optionally expanded; the Vector API for the dot product when the JDK has it; exports as sources + a chat program | **1040** (1 thread: 216); with Vector API **1540** (1 thread: 323) | 4300 (Vector API: 7900) | i5-14600KF, 8 threads, JDK 17 |
| `javame` | works (in an emulator, not on a phone) | the same kernels in the CLDC 1.1 subset, one thread, weights in RAM or offloaded to the record store; builds a preverified MIDlet | pocket model in MicroEmulator: ~1580 (RAM), ~1400 (offloaded), 11 over two shard emulators and sockets; 33M model on a desktop JVM: ~135 | | desktop JVM (not a phone), see the section on feature phones |
| `wasm` | works | the Zig kernels as WebAssembly SIMD128, loaded by `<v0id-chat>`; Web Workers on shared memory when the page is cross-origin isolated, one thread otherwise | **3760** (1 thread: 1420; fp16: 560, NVFP4: 520, 1 thread) | 17 700 (1 thread: 5700) | Node 24 (V8), i5-14600KF, 8 workers |
| `php` + OpenBLAS | works | PHP kernels, matrix products through FFI to OpenBLAS | 430 | 560 | i5-14600KF, main + 2 worker processes |
| `php` + system BLAS | works | the same through the stock netlib `libblas` | 275 | 310 | i5-14600KF, main + 4 worker processes |
| `php`, pure loops | works | no FFI at all, opcache JIT | 69 | 65 | i5-14600KF, main + 4 worker processes |
| `rust` | open | write it: generator + `primitives/rust/` | | | |

Measured with the 33M model (`v0id-33m`), batch 1, greedy, fp32 weights, on an Intel Core i5-14600KF (6
performance + 8 efficiency cores, 20 threads, up to 5.3 GHz) and a Tesla P4. Decode is tokens generated per second after a
64-token prompt, prefill is prompt tokens per second for a 256-token prompt (PHP: 32 tokens); `chat.py MODEL.srs --bench` reproduces
the first two. PHP cannot share memory between threads, so its parallelism is worker processes forked after the weights load (shared copy-on-write) that take the experts of an MoE layer and slices of the vocabulary product; a token is a chain of ~90 small dependent operations, so that is worth +20-70 %, not a multiple (with one process: 360 / 198 / 41). Its OpenBLAS was the one shipped with scipy (`V0ID_BLAS=/path/to/libscipy_openblas*.so`; an installed `libopenblas.so.0` is picked up automatically). Real chat is a little slower because sampling runs in numpy (~40 µs per token). An NVFP4
bundle is 74 MiB against 93 MiB in fp32 for the same model. Every backend matches the PyTorch model to float32
rounding (fp16 weights ~1e-3; NVFP4 computed on the packed codes agrees with the quantization-aware forward
to 1e-6).

## Make it yours

- **Tune a kernel.** Edit a file in `primitives/<language>/`; the cache key includes their text, so the
  next run rebuilds. `pytest tests` compares the result with PyTorch.
- **Add a language.** Write `dynamik/<name>.py` (emit source from the config and the weight layout,
  compile, return a `Session` with `_forward`) and its primitives; add the name to `BACKENDS` in
  `tests/test_runtime.py`. `dynamik/cpp.py` and `dynamik/zig.py` are two complete examples of the same
  generator.
- **Add a layer type or a feature.** `models/` holds the PyTorch definition and the config schema; the
  backends consume the resolved config, so a new layer type is one definition plus one emitter per
  backend.

## Contributing

Pull requests are welcome and get merged as fast as time allows. The bar is simple: what you write
has to work and has to be fast. A new kernel, a faster version of an existing one, a backend in
another language, a layer type or a sampling/tokenization kernel all qualify when `pytest tests`
passes against the PyTorch model and the benchmark (`chat.py MODEL.srs --bench`) shows it is not
slower than what it replaces.

## Layout

```
train.py        --pt / --sft training
pack.py         checkpoint -> .srs
chat.py         chat, completion, benchmark, export
models/         the architecture: config, layers, RoPE/YaRN, PLE; configs/*.yaml
training/       data, optimizers, NVFP4 QAT
dynamik/        generators (cpp zig cuda php rust), weight layout, session, export
primitives/     hand-written kernels: cpp/ zig/ cuda/ php/ rust/
tests/          pytest: every backend against the PyTorch model
docs/           guide.md, config.md
```

Tests: `pytest` (329 tests, about a minute: they run on 4 workers through pytest-xdist, `-n 0` for one process); **`pytest --midlet`** runs the 4 that build a Java ME MIDlet (ProGuard, tools from Maven Central) or run it in MicroEmulator on virtual displays, in one process, and the default run leaves them out; **`pytest --changed`** runs
only what the files you touched need (`--changed origin/main` before a pull request; rules in `tests/changed.py`, so a change to `primitives/go`
is a few seconds of Go tests, a change to `text/js` the JavaScript ones; shared code runs everything, docs nothing); with
`CUDA_VISIBLE_DEVICES=<gpu>` also the CUDA backend and NVFP4 QAT (needs mlops-optimizers and nvfp4effma). Every backend is
checked against the PyTorch model on every layer layout; a new backend joins by adding its name to `BACKENDS` in
`tests/test_runtime.py`, and a new language port of the text layer by reading `tests/text_fixtures.py`. Kernel builds take a
file lock (`dynamik/build.py`), so any number of workers may ask for the same kernels at once.

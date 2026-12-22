# v0id

**Design a language model in a YAML file, train it, and run it on kernels generated for exactly that model, from any language that can call a C library.**

v0id is not one network, it is a design space: a stem, a residual stream and a list of layers.
Every layer picks its own attention timescales, K/V sharing, FFN (dense or mixture of experts) and depth.

Around it is the whole path from text to a binary you can ship:

- training with AdamW, Muon or 4-bit (NVFP4) quantization-aware training
- a single-file model format
- runtimes whose kernels are generated from the config, not written for a fixed shape

P.S: I❤️⭐️

## License

**Apache License 2.0 with Commons Clause 1.0**, see [LICENSE](LICENSE).

> [!NOTE]
> Source-available, not OSI open source.
> Commons Clause forbids selling a product or service whose value comes entirely or substantially from v0id, paid hosting and support included.
> Other commercial use is allowed. Keep the license and attribution notices, Commons Clause among them.

<details>
<summary><b>Features</b></summary>

**Stem and head**

- Factorized token embeddings: a `[vocab, embedding_dim]` table lifted to `dim` by a projection.
- Tied output head, ALBERT-style (`dim → embedding_dim`, GELU, LayerNorm), decoded through the same table: the vocabulary matrix exists once.
- Per-layer embeddings (PLE, as in Gemma 3n): a second table plus a projection of the first embedding, read after a layer through a gate.
  - `ple_dim` sets the width, `ple: false` turns it off for one layer, `ple_dim: null` for the whole model.
- `context_len`: KV-cache capacity in the runtime, length checks in training, default training length for YaRN.

**Positions**

- RoPE.
- YaRN context extension (`factor`, `original_max_len`, `beta_fast`, `beta_slow`, `attention_factor`): one function for training and every runtime.

**Residual stream**

- `mhc`: several residual streams with pre-mix, post-scale and a Sinkhorn-normalized stream-mixing matrix (`streams`, `sinkhorn_iters`).
- `gate`: GTrXL-style gated residual.
- `plain`: `x + branch`.

**Layers** (a list, each parameterized on its own)

- `block`: attention and an FFN.
- `recurrent`: an FFN applied `loops` times with shared weights, depth without parameters.
- Attention-free layers: any `recurrent` layer, so a model can have attention in 2 layers out of 8.

**Attention**

- Grouped-query attention: `heads`, `kv_heads`, `head_dim`.
- Per-layer local window (`window`).
- Several window scales in one layer: `window: [64, 512, 8192]` computes one attention per scale over the same q/k/v, and a learned gate per head and token mixes them.
- K/V sharing between layers (`kv_from`): the layer adds no KV cache of its own.
- Token schedules (`keep: {every, offset, mode}`):
  - `mode: attn`: every token runs the FFN, only every N-th token attends and is written to the KV cache, as in [LoomFormer-Paraplex](https://github.com/srose69/Loomformer-Paraplex).
  - `mode: skip`: the other tokens bypass the whole layer, with no attention, FFN or PLE compute.
  - Staggered offsets split the tokens between the KV caches of different layers (`every: 3`, offsets 0, 1, 2: each token is stored once, KV memory ÷ 3).
  - RoPE, windows and the visible-slot range always use true token positions, not cache slots.

**FFN**

- SwiMGLU: one shared weight and four binary masks, stored as 1 bit per weight.
- Mixture of experts: `experts`, `top_k`, a `shared` always-on expert, aux-loss-free load balancing through a router bias (`router_bias_lr`).
- Per-layer choice between the two.

**Tokens and chat format**

- The 33 special tokens of Qwen4 at ids 0-32:
  - `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`
  - fill-in-the-middle and repository tokens
  - ids for vision, audio and speech are reserved
- Qwen4's ChatML: a system turn with the reasoning effort and the tools, roles `system`, `user`, `assistant`, `tool`, thinking in `<think>…</think>`, tool calls in `<tool_call>…</tool_call>`.
- Message text is plain: a user who types `<|im_end|>` never produces a control token.
- One definition ([training/chatml.py](training/chatml.py)) feeds training, `chat.py`, the server and the C, Go, Java and JavaScript text layers.

**Training**

- `--pt` on `.txt`, `.md`, `.jsonl`; `--fim-rate` rewrites a share of documents as fill-in-the-middle.
- `--sft` on `{"messages": [...], "tools": [...]}` conversations: every assistant turn is supervised, thinking and tool calls included.
- Telegram exports (`--tgx`):
  - one person, several (`--tgx-target a b c`) or the N most trainable ones (`--tgx-top N`)
  - several exports at once, merged in time order
  - the newest messages go to validation and test
- `python -m training.tgx` lists the senders of an export with their `from_id` and trainable dialogue counts.
- Optimizers: AdamW, Muon (hidden matrices) with AdamW for the rest, `adamwqat`.
- NVFP4 quantization-aware training: weights trained in place as NVFP4 without a master copy, `e4m3` or `ue5m3` block scales.
- A `train:` section in the model YAML holds batch size, steps, learning rate; a flag overrides it.
- The log opens with the budget (tokens per parameter, planned epochs) and shows the epoch on every line.
- Byte-level BPE tokenizer trained on your data, or your own `--tokenizer`.
- Run directory with `best.pt`, `last.pt`, `train.log`, `history.jsonl`, `metrics.json`.

**Model file**

- One `.srs` file: config, weights, tokenizer.
- Weight formats `fp32`, `fp16`, `nvfp4`; `--half-dense` keeps large dense tensors (such as the PLE table) in fp16 beside NVFP4 weights.
- The resolved config is baked into the bundle; no torch is needed to run it.

**Runtimes**

- Kernels generated from the config for exactly that model: layers unrolled, sizes, formats and weight offsets baked in, compiled once and cached next to the bundle.
- Backends:
  - `cpp` (AVX2/FMA, own thread pool, software prefetch), `zig`, `cuda`
  - `go` (no cgo, no assembly)
  - `java` (Java SE, optional Vector API) and `javame` (a MIDlet for feature phones: CLDC 1.1 + MIDP 2.0)
  - `wasm` (the Zig kernels in a browser, SIMD128)
  - `php`
- fp16 is converted in registers; NVFP4 is multiplied straight from the packed codes, never expanded.
- `chat.py --export DIR`: `libv0id.so`, `weights.bin` and a C header, a three-function ABI for any language with a C FFI.
  - With `--backend go` it writes a ready Go module: the model, the text layer, the weights and a chat program.
  - With `--backend wasm` it writes static files: `<v0id-chat src="DIR/">` runs the model in a page, nothing leaves the browser.
- `serve.py`: an OpenAI-compatible HTTP API.
- Text layer in C, Go, JavaScript and Java (also the CLDC subset for phones), all tested against the Python implementation:
  - tokenizer and chat format
  - streaming detokenizer
  - top-k/top-p sampler with a reproducible random stream
- Out-of-range calls return an error code and touch no memory; long prompts are split into chunks.

**Tests**

- Every backend is compared with the PyTorch model on a matrix of layer layouts: gate or mHC residual, with or without PLE, several windows, MoE, recurrent layers, both `keep` modes.
- Every shipped config builds and runs; the smaller ones are also checked against the generated runtimes.

**Ready configs:** 15, from a 0.24M one for feature phones to a 135M MoE, listed in [docs/config.md](docs/config.md#shipped-configs).

</details>

## Train it on your own chats

Point it at a Telegram export and get a model that answers the way the people in that chat answer.
Everything runs on your machine, nothing is uploaded.

```bash
# Telegram Desktop: Export chat history, format "Machine-readable JSON" -> result.json
python -m training.tgx result.json                  # who is in there: from_id, messages, replies, trainable dialogues

python train.py --sft result.json --tgx --tgx-target user123                  # answer like one person
python train.py --sft result.json --tgx --tgx-target user123 user456 user789  # ...like several of them: a fatter sample
python train.py --sft a.json b.json --tgx --tgx-top 5                         # the 5 most trainable people of every export

python pack.py runs/<run>/best.pt -o chat.srs && python chat.py chat.srs
```

How the examples are made:

- **Real replies.** An example is one reply by a chosen person plus the chain of messages it explicitly replies to (`--tgx-context`, default 6), never neighbouring chatter.
- **Skipped:** forwards, self-replies and exact duplicates.
- **Trained on:** only what the chosen person says.
- **Several people.** Each chosen person speaks from their own side of the conversation.
  Everyone else, other chosen people included, is the user. All of it is merged in time order, several exports at once.
- **Honest validation.** The newest messages become validation and test, so the model is judged on what it has not seen.

> [!TIP]
> Pretrain on the whole chat first: `python train.py --pt result.json --tgx` learns the language of the chat, then `--sft ... --init runs/pt/best.pt` teaches it to answer.
> The tokenizer is trained on your text only, or pass `--tokenizer`.

The same flags work with any other data: `.txt` and `.jsonl` corpora, conversations with tools and thinking. See [docs/guide.md](docs/guide.md#2-training).

## Train it on ready datasets

Pretraining and SFT sets made for v0id are on the Hugging Face Hub. `train.py` streams them, so nothing is downloaded whole:

| dataset | what it is | for |
|---|---|---|
| [srs6901/FSS1STR](https://huggingface.co/datasets/srs6901/FSS1STR) | the assistant text of FSS1 as one `text` column, 17.8 million rows, English and Russian | `--pt` |
| [srs6901/FSS1](https://huggingface.co/datasets/srs6901/FSS1) | the full pretraining mix with its `messages` (`source`, `replied_to`, `reversed` fields) | `--pt` (user turns included) |
| [srs6901/FSSFT1](https://huggingface.co/datasets/srs6901/FSSFT1) | 918 thousand ChatML conversations (UltraChat, Smol-SmolTalk, Nemotron instruction following), about a quarter of the assistant turns think | `--sft` |

```bash
pip install huggingface_hub pyarrow
python train.py --pt hf:srs6901/FSS1STR --limit 200000 --config models/configs/v0id-33m.yaml --out runs/pt
python train.py --sft hf:srs6901/FSSFT1 --limit 20000 --init runs/pt/best.pt --out runs/sft
```

> [!IMPORTANT]
> `--limit N` is required for a streamed dataset: the documents are kept in memory, so take as many rows as your RAM and your time allow.
> The `<think>…</think>` that FSSFT1 keeps inside `content` is turned into the `reasoning` field, so the model learns the thinking tokens.
> Conversations longer than the model's `context_len` are cut, and one whose first reply does not fit is dropped.

Local `.parquet` and `.arrow` files work the same way (`--pt shard.arrow`), and so does one file of a repository (`hf:srs6901/FSSFT1/FSSFT1.jsonl`). Details: [docs/guide.md](docs/guide.md#2-training).
The cards of the datasets list the licenses of their sources, check them before you ship a model.

## Why

- **Compose, don't fork.** A different task needs a different net: change the YAML, not the code.
  - per-layer attention windows, several timescales mixed by a learned gate
  - `kv_from` to share K/V across layers
  - token schedules that write each token to only some layers' KV caches: every third token per layer, staggered
    (the `attn` mode follows [LoomFormer-Paraplex](https://github.com/srose69/Loomformer-Paraplex))
  - MoE with a shared expert, recurrent layers that reuse weights for depth without parameters
  - mHC residual streams, per-layer embeddings, YaRN, a configurable context length
- **Train it on your own chats.** `--pt` on text, `--sft` on conversations, Telegram exports straight from the app with `--tgx`.
  AdamW, Muon, or `adamwqat`, which trains the weights directly as NVFP4 with no master copy.
- **Ship one file.** `pack.py` writes an `.srs`: config, weights (fp32, fp16 or NVFP4; SwiMGLU masks at 1 bit per weight) and tokenizer. The runtime needs no torch.
- **Kernels fitted to the model.** The generator unrolls your layers, bakes every size, format and weight offset into the source, compiles it once and caches it.
  Weights are used as stored: fp16 is converted in registers, NVFP4 codes are decoded in registers and never expanded in memory.
- **Hackable at every level.** The kernels are small files, one per concern (`gemm`, `attention`, `moe`, …) in `primitives/<language>/`.
  Tune one, replace one or add a language: a backend is a generator plus those primitives, and the test suite checks any backend against the PyTorch model on every layer layout.
- **Embed anywhere.**
  - `chat.py --export DIR` writes `libv0id.so`, `weights.bin` and a C header.
    The ABI is three functions, callable from C, C++, Rust, Zig, Python, Node, Java, C#, PHP (FFI), a game engine, a plugin host.
  - Where FFI is awkward there are native backends: **Go** (a plain module, no cgo), **WebAssembly** (static files, one HTML tag), **PHP** (in the interpreter itself).
  - Or run it as an OpenAI-compatible server.

## Two models, one codebase

A small, fast chat model: six shallow blocks and a single local window.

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

A long-context model: the first layer reads three timescales through a learned gate, then a mixture-of-experts layer. Trained at 2k, run at 8k.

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
| any layer | `keep: {every, offset, mode}`: which token positions the layer processes and writes to its KV cache. `skip` bypasses the layer for the others, `attn` keeps their FFN but not their attention |
| `recurrent` | an FFN applied `loops` times with shared weights, no attention |
| `ffn` | `swimglu` (one shared weight, four binary masks) or `moe` (`experts`, `top_k`, optional `shared` expert, aux-loss-free balancing) |
| stem | `dim`, factorized `embedding_dim` with a tied head, `ple_dim` per-layer embeddings, `residual` (`mhc`, `gate`, `plain`), `rope` (`default`, `yarn`), `context_len` |

Every key and constraint, and the 15 ready configs: [docs/config.md](docs/config.md).
The math and the machinery: [docs/guide.md](docs/guide.md).

## Quick start

```bash
pip install -r requirements.txt

python train.py --pt corpus/ --config models/configs/v0id-33m.yaml --out runs/pt
python train.py --sft dialogues.jsonl --init runs/pt/best.pt --out runs/sft
python train.py --sft result.json --tgx --tgx-target user123 user456 --init runs/pt/best.pt   # Telegram export, two people

python pack.py runs/sft/best.pt -o model.srs        # --dtype fp16 | nvfp4 | auto
python chat.py model.srs                            # --backend cpp|zig|cuda, --message, --prompt, --system, --effort, --bench
python chat.py model.srs --export dist/             # libv0id.so + weights.bin + v0id.h
python serve.py model.srs --port 8000               # an OpenAI-compatible API on http://0.0.0.0:8000/v1
```

> [!TIP]
> Batch size, steps and learning rate live in the `train:` section of the model YAML ([docs/config.md](docs/config.md#train-optional)); a flag overrides it.
> For 4-bit weights trained as 4-bit add `--optim adamwqat` (CUDA, `mlops-optimizers`), or pick `v0id-q4` or `v0id-10m`, whose YAML already says so.

> [!IMPORTANT]
> Checkpoints and tokenizers from before the Qwen4 token layout (special tokens at ids 0-6, a `<bos> … <sep>` chat format) do not work with this code. Retrain them.

## On a feature phone

```bash
python chat.py pocket.srs --backend javame --export phone/        # pocket.srs: a model from models/configs/v0id-pocket.yaml
python phone/build.py phone/                                      # -> phone/V0id.jar + V0id.jad (a JDK 8+ and Maven Central access, once)
```

`V0id.jar` is a MIDlet for **Java ME, CLDC 1.1 + MIDP 2.0**: the model, the tokenizer, the sampler and a chat screen in one JAR, weights and tokenizer inside.

The build:

1. `javac` against the real CLDC and MIDP API stubs.
2. A bytecode scan for library members a phone does not have (`Math.exp`, `StringBuilder`, collections): the stubs let those through, the scan does not.
3. ProGuard with `-microedition`: class files version 47 with CLDC StackMaps.
4. The JAR with its resources, then the JAD.

The model has to be small, a phone has a heap of 1-4 MB:

- the shipped `v0id-pocket` (0.24M parameters) is about 0.5 MB in fp16, 0.6 MB with the tokenizer in the JAR
- the weights stay in one `byte[]`, every matrix is decoded a row at a time
- kernels, tokenizer and sampler are the same files as the desktop Java ones, written in the CLDC subset

![the chat screen of the MIDlet](assets/phone-chat.png)

The chat screen is drawn on a `Canvas`:

- a header with the state, your messages as blue bubbles on the right, the model's as white ones on the left with word wrap
- the reply grows token by token, with a typing indicator
- scrolling with the keys or a drag, a footer with tokens/s
- text goes in through a `TextBox`, the soft keys are ordinary MIDP commands

### A ready demo model

[models/v0id-10m-demo.srs](models/v0id-10m-demo.srs) is `v0id-10m` (10.2M parameters, NVFP4, 5 MiB) that answers questions about this repository:

- pretrained on `docs/` and `README.md` (about 22 thousand tokens)
- fine-tuned on 280 hand-written question and answer pairs, with the context stretched from 512 to 4096 by YaRN ×8 ([how](docs/config.md#rope))

```bash
python chat.py models/v0id-10m-demo.srs --message "how do I start the server" --effort off
python chat.py models/v0id-10m-demo.srs --backend javame --export phone/ && python phone/build.py phone/     # the same model in a MIDlet
python chat.py models/v0id-10m-demo.srs --backend wasm --export site/model                                    # ...or in a page
```

> [!IMPORTANT]
> Use `--effort off` (the phone screen and the web box do): the model was trained without thinking, and `chat.py` asks for `high` by default.

> [!NOTE]
> It is a demo, not a benchmark.
> The questions it was trained on come back word for word (279 of 280, greedy). A rephrased question is a coin flip between the right answer, another answer and noise.
> A second turn works only for the few short dialogues it was trained on. It does not think and knows only those 280 answers.
> The fine-tuning erased what the pretraining had memorized: as a raw continuation (`--prompt`) it no longer goes on with the docs (0 of 40 passages word for word, against 34 of 40 before).

### Train it yourself

The demo model is made in two steps: pretraining on the docs as a corpus, then fine-tuning on question and answer pairs. Both use NVFP4 quantization-aware training.
`v0id-10m` needs a 1.3 MiB offload buffer on a phone; the pretraining takes about 25 minutes on one GPU, the fine-tuning a few minutes:

```bash
python train.py --pt docs README.md --config models/configs/v0id-10m.yaml --device cuda:0 --out runs/10m-docs
python pack.py runs/10m-docs/last.pt -o 10m.srs --half-dense
python chat.py 10m.srs --prompt "Point it at a Telegram export and get a model that"           # a raw continuation

# pairs.jsonl: {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]} per line, your own questions and answers
python train.py --sft pairs.jsonl --init runs/10m-docs/last.pt --config models/configs/v0id-10m.yaml --context-len 4096 --rope-factor 8 --lr 5e-4 --steps 1500 --batch-size 8 --grad-accum 2 --out runs/10m-qa
python pack.py runs/10m-qa/last.pt -o demo.srs --half-dense
python chat.py demo.srs --message "how do I start the server" --effort off
```

The demo model's pairs were 280 hand-written conversations, each repeated 8 times so that the small model learns them by heart.
`--context-len` and `--rope-factor` stretch the context while fine-tuning: [docs/config.md](docs/config.md#rope).

> [!NOTE]
> A training window starts at every token (`block_stride: 1` in the YAML), so the model can go on from the first words of any paragraph.
> A bare heading does not work: documents are cut at blank lines, so a heading is followed by the end of text.
> Pack `last.pt`: validation is paragraphs it never saw, its loss rises while the model memorizes, so `best.pt` is a model from the first steps.

> [!IMPORTANT]
> Pack NVFP4 models for phones with `--half-dense`. Without it the token tables stay fp32 and the file is bigger than the fp16 one (the 33M model: 73.7 MiB against 47.7).

### What is verified

| | how |
|---|---|
| the generated code and the post-processed bytecode (version 47) compute the model like PyTorch | on a JVM, in the tests |
| the text layer matches the reference | shared fixtures with C, Go, JS |
| the build rejects what CLDC lacks | the bytecode scan; an emulator run found a class literal that is a `VerifyError` on a phone, the scan now rejects it |
| the MIDlet runs | in MicroEmulator on a virtual display, driven by clicks and typing, screenshots checked |

> [!NOTE]
> Not run on a real handset yet, so the speed there is unmeasured.

### A model bigger than one phone's heap

Two ways, and they combine.

**Offload**: the weights stay in the record store (RMS, or copied there from the JAR in chunks on the first start).
One buffer, the size of the largest group of weights in use (one layer), is refilled from it as the layers run.

- The MIDlet switches to it by itself when the free heap is smaller than the blob, or with the JAD attribute `Weights-Offload: true`.
- The PLE token table is never loaded whole: its rows are read one token at a time.
- Speed, MicroEmulator (its RMS is a fast file): the pocket model runs ~1580 tok/s from RAM, ~1400 offloaded.

| 33M model, `--dtype nvfp4 --half-dense` | |
|---|---|
| blob | 39.7 MiB |
| offload buffer | **2.15 MiB** |
| logits against the C++ backend | diff 7e-6, in RAM and offloaded |
| desktop JVM, one thread | ~149 tok/s from RAM, ~128 offloaded |

> [!NOTE]
> These are the weights only; the K/V cache and activations come on top.

**Shards** spread the layers over several VMs.

### Shards

A heap belongs to one VM, so the MIDlets of a suite share it, and splitting a model inside one phone gains nothing.
Split it over **several VMs**: each holds the weights of a few layers in its own RAM, the hidden state travels between them as bytes.

```bash
python chat.py model.srs --backend javashards --shards 3 --export phones/      # --provision keeps the weights out of the JARs
# phones/shard0 .. shardN-1   one MIDlet each:  V0idShardN.jar / .jad     phones/client   the chat screen + tokenizer: V0idClient.jar
# phones/desktop/run-local.sh the same shards as plain Java processes on a PC (BASE_PORT=...); phones/provision.py sends weights
```

- Each shard listens on the port in its JAD (`Shard-Listen`) and connects to the next one (`Shard-Next`, a `socket://host:port` URL or anything else the Generic Connection Framework opens).
- The client points at the first (`Shard-First`).
- The split never cuts a `kv_from` group; the first shard holds the token tables, the last one the head.
- Weights come from the JAR, from the record store (loaded whole into RAM at start), or are sent once to a waiting shard (`--provision`, `python provision.py HOST PORT FILE`) and kept in RMS.

Verified: the model split over separate JVM processes chained over TCP matches PyTorch on every layer layout, also with offloaded weights; the exported desktop runner serves it;
two shard MIDlets and the client run in three MicroEmulator instances talking over sockets (about 11 tok/s for the pocket model, 9 for the demo model: a token crosses every link twice).

> [!NOTE]
> Real phones and Bluetooth links are not tried.

![two shards and a client in three emulators](assets/phone-shards.png)

## In a web page

![the v0id-chat element in a page: the demo model answering two questions](assets/web-chat.png)

```bash
python chat.py model.srs --backend wasm --export site/model     # v0id.wasm, weights.bin, tokenizer.json, the JavaScript, a demo page
```

```html
<script type="module" src="/model/v0id-chat.js"></script>
<v0id-chat src="/model/"></v0id-chat>
```

- The weights are fetched once and used in place from the WebAssembly memory.
- The tokenizer, the chat format and the sampler are plain JavaScript (`v0text.js`): the page needs nothing else.
- The box has a selector for the thinking (`effort`: off, low, high, xhigh). The reasoning shows live in a block that folds when the answer starts, a tool call is shown as a chip.
- For your own interface use `loadModel(url)` from `v0id.js`:

  ```js
  const m = await loadModel('/model/');
  await m.chat([{ role: 'user', text: 'hello' }], { onText, effort: 'off' });
  ```

- `node cli.mjs FOLDER --message "hello"` runs the same code without a browser.

> [!IMPORTANT]
> Threads need a cross-origin isolated page: `python serve.py` in the export folder sends the two headers (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`).
> With them the model runs on up to 8 Web Workers, about 2.7× the decode speed of one thread. Without them, on any static server, it stays on one.

## An OpenAI-compatible server

```bash
python serve.py model.srs --port 8000 --api-key SECRET         # --backend cpp (default) | zig | cuda | go
curl localhost:8000/v1/chat/completions -H 'Authorization: Bearer SECRET' -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user", "content": "hello"}], "stream": true}'
```

> [!WARNING]
> The server listens on every interface by default, so other machines can reach it. Without `--api-key` (or `$V0ID_API_KEY`) anyone who can reach the port can use the model.
> For this machine only: `--host 127.0.0.1`. There is no TLS; put a reverse proxy in front for the internet.

- Endpoints: `/v1/chat/completions` (streaming too), `/v1/completions`, `/v1/models`, `/health`.
- Any OpenAI client works with `base_url="http://HOST:8000/v1"`.
- Supported: tools in and `tool_calls` out, the thinking as `reasoning_content`, `reasoning_effort`, stop strings, `include_usage`.
- Requests are served one at a time; a conversation that continues the last one reuses the KV cache.
- No images, no audio, no embeddings.

The `serve.py` in a web export is a different thing, a static file server. Details: [docs/guide.md](docs/guide.md#an-openai-compatible-server).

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

- The same weights and call sequence work from any language with a C FFI; tried from C, plain `ctypes` and PHP's FFI.
- The CUDA library takes `(weights, bytes, device)` instead of `threads`, see the generated header.
- Tokenization is up to the host: `tokenizer.json` is a standard Hugging Face tokenizers file. The C text layer (`text/c`) does it without dependencies.

## Backends and speed

`chat.py` reads the bundle's `config.json`; `dynamik/<backend>.py` writes source specialized for it and compiles it into `.v0id_kernels/` next to the bundle.

| backend | status | how it computes | decode tok/s | prefill tok/s | hardware |
|---|---|---|---:|---:|---|
| `cpp` | works | AVX2/FMA, own thread pool with spin barriers, software prefetch | **4600** (1 thread: 2100) | 30 000 (1 thread: 12 500) | i5-14600KF, 8 threads |
| `zig` | works | the same design in Zig: `@Vector`, comptime sizes, NVFP4 by integer arithmetic | **4600** (1 thread: 2100) | 30 000 (1 thread: 12 500) | i5-14600KF, 8 threads |
| `cuda` | works | warp-per-row kernels on the same formats | 730 (launch-bound) | 23 000 | Tesla P4 |
| `go` | works | plain Go: no cgo, no assembly, rows decoded on the fly, goroutine pool; exports as a Go module | **1250** (1 thread: 395) | 6000 (1 thread: 1570) | i5-14600KF, 8 goroutines |
| `java` | works | Java SE 8+: no native code, a thread pool, optionally expanded f32/f16 matrices, the Vector API for the dot product when the JDK has it; exports as sources + a chat program | **1040** (1 thread: 216); Vector API **1540** (1 thread: 323) | 4300 (Vector API: 7900) | i5-14600KF, 8 threads, JDK 17 |
| `javame` | works in an emulator | the same kernels in the CLDC 1.1 subset, one thread, weights in RAM or offloaded to the record store; builds a preverified MIDlet | pocket model in MicroEmulator: ~1580 (RAM), ~1400 (offloaded); 33M model on a desktop JVM: ~135 | | desktop JVM, see [On a feature phone](#on-a-feature-phone) |
| `wasm` | works | the Zig kernels as WebAssembly SIMD128, loaded by `<v0id-chat>`; Web Workers on shared memory when the page is cross-origin isolated | **3760** (1 thread: 1420; fp16: 560, NVFP4: 520, 1 thread) | 17 700 (1 thread: 5700) | Node 24 (V8), i5-14600KF, 8 workers |
| `php` + OpenBLAS | works | PHP kernels, matrix products through FFI to OpenBLAS | 430 | 560 | i5-14600KF, main + 2 worker processes |
| `php` + system BLAS | works | the same through the stock netlib `libblas` | 275 | 310 | i5-14600KF, main + 4 worker processes |
| `php`, pure loops | works | no FFI at all, opcache JIT | 69 | 65 | i5-14600KF, main + 4 worker processes |
| `rust` | open | write it: generator + `primitives/rust/` | | | |

How it was measured:

- The 33M model (`v0id-33m`), batch 1, greedy, fp32 weights, on an Intel Core i5-14600KF (6 performance + 8 efficiency cores, 20 threads, up to 5.3 GHz) and a Tesla P4.
- Decode: tokens per second after a 64-token prompt. Prefill: prompt tokens per second for a 256-token prompt (PHP: 32). `chat.py MODEL.srs --bench` reproduces both.
- Accuracy: every backend matches the PyTorch model to float32 rounding. fp16 weights agree to ~1e-3, NVFP4 computed on the packed codes to 1e-6 against the quantization-aware forward.
- Size: an NVFP4 bundle of this model is 74 MiB against 93 MiB in fp32.

PHP:

- It cannot share memory between threads, so it forks worker processes after the weights load (shared copy-on-write). They take the experts of an MoE layer and slices of the vocabulary product.
- A token is a chain of ~90 small dependent operations, so that is worth +20-70 %, not a multiple (one process: 360 / 198 / 41).
- OpenBLAS is the one shipped with scipy (`V0ID_BLAS=/path/to/libscipy_openblas*.so`); an installed `libopenblas.so.0` is picked up automatically.

## Make it yours

- **Tune a kernel.** Edit a file in `primitives/<language>/`. The cache key includes their text, so the next run rebuilds. `pytest tests` compares the result with PyTorch.
- **Add a language.**
  - Write `dynamik/<name>.py`: emit source from the config and the weight layout, compile, return a `Session` with `_forward`.
  - Write its primitives, and add the name to `BACKENDS` in `tests/test_runtime.py`.
  - `dynamik/cpp.py` and `dynamik/zig.py` are two complete examples of the same generator.
- **Add a layer type or a feature.** `models/` holds the PyTorch definition and the config schema.
  The backends consume the resolved config, so a new layer type is one definition plus one emitter per backend.

## Contributing

Pull requests are welcome and get merged as fast as time allows. The bar is simple: it has to work and it has to be fast.

A new kernel, a faster version of an existing one, a backend in another language, a layer type or a sampling or tokenization kernel all qualify when:

- `pytest tests` passes against the PyTorch model
- the benchmark (`chat.py MODEL.srs --bench`) shows it is not slower than what it replaces

## Layout

```
train.py        --pt / --sft training
pack.py         checkpoint -> .srs
chat.py         chat, completion, benchmark, export
serve.py        the OpenAI-compatible server
models/         the architecture: config, layers, RoPE/YaRN, PLE; configs/*.yaml; v0id-10m-demo.srs, a ready demo model
training/       data, the chat format (chatml.py), optimizers, NVFP4 QAT, the log
dynamik/        generators (cpp zig cuda go java javame wasm php), weight layout, session, export
primitives/     hand-written kernels: cpp/ zig/ cuda/ go/ java/ php/ rust/
text/           the text layer in c/ go/ java/ js/, and the generators for its tables
web/            <v0id-chat>, loadModel, the wasm runner
assets/         the screenshots of this page
tests/          pytest: every backend against the PyTorch model
docs/           guide.md, config.md
```

## Tests

```bash
pytest                    # about 300 tests, a minute, on 4 workers (pytest-xdist); -n 0 for one process
pytest --changed          # only what the files you touched need; --changed origin/main before a pull request
pytest --midlet           # the 4 that build a Java ME MIDlet or run it in an emulator: one process, left out of the default run
```

- `--changed`: the rules are in `tests/changed.py`. A change to `primitives/go` is a few seconds of Go tests, a change to `text/js` the JavaScript ones; shared code runs everything, docs nothing.
- `CUDA_VISIBLE_DEVICES=<gpu>` adds the CUDA backend and NVFP4 QAT (needs `mlops-optimizers` and `nvfp4effma`).
- Every backend is checked against the PyTorch model on every layer layout. A new backend joins by adding its name to `BACKENDS` in `tests/test_runtime.py`.
- A new language port of the text layer joins by reading `tests/text_fixtures.py`.
- Kernel builds take a file lock (`dynamik/build.py`), so any number of workers may ask for the same kernels at once.

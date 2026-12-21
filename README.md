# v0id

**Design your own small language model in a YAML file, train it, and run it on kernels that are
generated for exactly that model, from any language that can call a C library.**

v0id is not one network. It is a design space: a stem, a residual stream and a list of layers, where
every layer chooses its own attention timescales, K/V sharing, FFN (dense or mixture-of-experts)
and depth. Around it sits the full path from text to a binary you can ship: training with Muon or
4-bit (NVFP4) quantization-aware training, a single-file model format, and runtimes whose
kernels are produced from the config, not written for a fixed shape.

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
  ABI is three functions. Call it from C, C++, Rust, Go, Zig, Python, Node, Java, C#, PHP (through FFI), a game engine, a
  plugin host: anything that can load a shared library. The library is the forward pass and the KV
  cache and nothing else: no Python, no framework, no runtime dependency for that part. Tokenization,
  detokenization and sampling stay with the host (`tokenizer.json` is a standard Hugging Face file,
  sampling is a few lines over the returned logits) unless you write a kernel for them, which would
  make a great contribution.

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

Every key and constraint, and thirteen ready configs (from a 1M nano to a 135M MoE, a KV split three ways, sparse
attention, depth by looping, NVFP4-shaped): [docs/config.md](docs/config.md). The math and the machinery:
[docs/guide.md](docs/guide.md).

## Quick start

```bash
pip install -r requirements.txt

python train.py --pt corpus/ --config models/configs/v0id-33m.yaml --out runs/pt
python train.py --sft dialogues.jsonl --init runs/pt/best.pt --out runs/sft
python train.py --sft result.json --tgx --tgx-target user123 user456 --init runs/pt/best.pt   # Telegram export, two people
# 4-bit weights, trained as 4-bit: add  --optim adamwqat   (mlops-optimizers, CUDA)

python pack.py runs/sft/best.pt -o model.srs        # --dtype fp16 | nvfp4 | auto
python chat.py model.srs                            # --backend cpp|zig|cuda, --message, --prompt, --bench
python chat.py model.srs --export dist/             # libv0id.so + weights.bin + v0id.h
```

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

Tests: `pytest tests`; with `CUDA_VISIBLE_DEVICES=<gpu>` also the CUDA backend and NVFP4 QAT (needs
mlops-optimizers and nvfp4effma).

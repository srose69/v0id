# Guide

How v0id works, from the math to the generated kernels. Every config key is in [config.md](config.md).

## 1. The model

```
token ids ─ embedding [vocab, E] ─ embedding_proj ─▶ x₀ [dim]
                  │                                   │
                  └── tied head ◀─ ALBERT head ◀─ final RMSNorm ◀─ read-out ◀─ layers
x₀ ─ PLE bank ─▶ one vector per PLE layer ───────────────────────▶ read after each layer
```

**Stem.** A `[vocab, embedding_dim]` table and a linear lift to `dim`. The head is
`dim → embedding_dim`, GELU (tanh), LayerNorm, then the same table transposed plus a bias, so the
vocabulary matrix exists once.

**Per-layer embeddings (PLE)**, as in Gemma 3n: a second table `[vocab, L·ple_dim]` and a projection of
the first embedding. `ple_in = (RMSNorm(proj(e)/√dim) + √ple_dim · lookup) / √2`, one `ple_dim` vector
per PLE layer. After a layer its state is updated by `x += RMSNorm(out_proj(gelu(gate(x)) ⊙ ple_in))`
(on every stream under mHC).

**Residual.** `mhc` (arXiv:2512.24880) keeps `streams` copies of the state. Before a sublayer they are
mixed into one input with weights `pre`; after it the branch is added with weights `post` while a
Sinkhorn-normalized `streams × streams` matrix mixes the streams; all three come from the RMS-normalized
flattened state. `gate` is `x + σ(Wx + b) ⊙ branch` (bias starts at −2), `plain` is `x + branch`.

**Layers.**
`block` = attention sublayer, FFN sublayer, optional PLE read, each as `x ← residual(x, branch(norm(pre(x))))`.
`recurrent` = the FFN sublayer repeated `loops` times with the same weights and PLE read.

* *Attention* is local grouped-query attention with RoPE or YaRN on queries and keys. A layer with
  `window: [w₁, …, wₙ]` computes n softmax attentions that share q/k/v and differ only in the mask
  (key `p` visible to query `t` iff `0 ≤ t − p < wᵢ`); a gate `softmax(W_g x + b_g)` per head and token
  mixes their outputs. With `kv_from`, keys and values are the ones an earlier layer computed (RoPE
  already applied), so a stack can attend in many layers while storing K/V once.
* *Token schedules* (`keep`): a layer with `every: N, offset: k` works on the positions `p % N == k`. In `skip`
  mode the other tokens bypass the layer entirely, in `attn` mode they only skip its attention sublayer. The
  layer's K/V cache holds only the selected tokens, in slot `(p - k) / N`, and every position-dependent part
  (RoPE, the window, the slot range a query reads) is computed from true positions. Training gathers the
  selected rows, runs the layer on them and scatters the result back; the runtimes do the same with a compact
  copy of the live state, which also makes `skip` layers cheaper in compute, not only in KV memory.
* *RoPE / YaRN* (arXiv:2309.00071): dimension `i` rotates `rᵢ` times over `original_max_len`; frequencies
  with `rᵢ > beta_fast` are kept, those with `rᵢ < beta_slow` are divided by `factor`, a linear ramp
  blends the rest, and cos/sin are scaled by `0.1 ln(factor) + 1` (so logits scale by its square). The
  same function (`models/rope.py`, numpy only) feeds training and every runtime.
* *SwiMGLU* (arXiv:2506.23225): one `W`, four binary masks `Mₘ`,
  `out = down(Σₘ silu(x(Mₘ⊙W)ᵀ) ⊙ x((1−Mₘ)⊙W)ᵀ)`. The second factor is `xWᵀ − gateₘ`, so one pass over
  `W` yields the full projection and the four masked ones. Masks are `mask_logits ≥ 0` with a
  straight-through gradient.
* *MoE* (arXiv:2408.15664): `s = σ(router(x))`; the `top_k` of `s + bias` are selected; their outputs are
  combined with `s` renormalized over the selected experts; the bias moves by `router_bias_lr` against the
  load of the previous step (no auxiliary loss). Padding tokens are not routed.

## 2. Training

`python train.py (--pt PATH... | --sft PATH...) [--config YAML | --init CKPT]`

| source | format |
|---|---|
| `--pt` `.txt` / `.md` | documents separated by blank lines |
| `--pt` `.jsonl` | `{"text": "..."}` per line |
| `--sft` `.jsonl` | `{"messages": [{"role": "user"/"assistant", "content": "..."}, …]}`, last = assistant |
| `.parquet`, `.arrow` | the same columns as the `.jsonl` (`text`, or `messages`, `tools`, `reasoning_effort`); only those columns are read. Arrow is what `datasets` writes (an IPC stream, or a file) |
| `hf:owner/name` | a dataset streamed from the Hugging Face Hub: its `.jsonl` files, else `.arrow`, else `.parquet`, one after another |
| `hf:owner/name/FILE` | one file of a dataset repository |
| `--tgx` | Telegram Desktop JSON export(s) for either mode |

A directory is walked for all of these. `--limit N` takes the first N rows of every `.jsonl`, table or `hf:` source; a streamed dataset needs it
(`train.py` keeps the documents in memory, and `hf:srs6901/FSS1STR` has 17.7 million rows). `--text-column` names the text column of a table (default `text`).
The Hub is read with range requests through `huggingface_hub` (`pip install huggingface_hub`; `HF_TOKEN` or `huggingface-cli login` for a private dataset),
so a limit stops the download. Parquet is read by row groups: a file written as one huge row group (`FSSFT1.parquet`: all 918k rows, 6 GB uncompressed)
cannot be streamed, which is why a repository is read through its `.jsonl` when it has one.
An assistant `content` of the form `<think>reasoning</think>answer` (how FSSFT1 keeps the thinking) becomes the `reasoning` field; other messages are used as they are.

With `--tgx`, `--pt` uses every text message (chronological, duplicates dropped); `--sft` needs
`--tgx-target FROM_ID [FROM_ID ...]` (the senders to imitate) and/or `--tgx-top N` (the N people with the most
trainable dialogues in each export, channels excluded) and trains on each of their replies together with the
chain of messages it replies to (`--tgx-context`, default 6). Each chosen person is the assistant in their own
examples and a user in everyone else's; the dialogues of all of them and of all given exports are merged in time
order before the chronological split. `python -m training.tgx EXPORT.json` lists the senders of an export
(`from_id`, name, message and reply counts, the dialogues each would yield) and prints the commands.

*Splits*: PT keeps the last 2% of documents for validation; SFT is 85/7.5/7.5 in source order. The
tokenizer (byte-level BPE, `--vocab-size`) is trained on the training split only, or given with
`--tokenizer`; `--init` reuses the checkpoint's. It has the **33 special tokens of Qwen4** as ids 0–32 (below).
PT documents are `text <|endoftext|>`; `--fim-rate R` rewrites a share R of them as fill-in-the-middle
(`<|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>middle<|endoftext|>`, a random split). SFT
rows are whole conversations in Qwen4's ChatML (next section), cut at `context_len`, and **every assistant turn is
supervised** (its thinking, answer, tool calls and `<|im_end|>`). `--block-size` defaults to the length the model is
trained at (YaRN `original_max_len`, else `min(512, context_len)`); `--context-tokens` (default
`min(384, context_len/2)`) is the prompt cap `chat.py` uses.

*The special tokens and the chat format* (`training/chatml.py` is the one place that defines them; `text/gen_specials.py` writes
the ids and format strings into the C, Go, Java and JavaScript text layers, and a test fails when they are stale):
`<|endoftext|>` (padding and the end of a document), `<|im_start|>`, `<|im_end|>` (the end of a reply), `<think>` `</think>`,
`<tool_call>` `</tool_call>`, `<tool_response>` `</tool_response>`, the code ones `<|fim_prefix|> <|fim_middle|> <|fim_suffix|>
<|fim_pad|> <|repo_name|> <|file_sep|>`, and ids reserved for vision (`<|vision_start|> <|vision_end|> <|vision_pad|> <|image_pad|>
<|video_pad|> <|object_ref_*|> <|box_*|> <|quad_*|>`) and audio/speech (`<|audio_*|> <tts_*>`), which the text model never uses or emits.
A conversation is

```
<|im_start|>system\nReasoning effort is set to high.[\n\n# Tools ...]<|im_end|>\n        always first; the effort is xhigh|high|low|off
<|im_start|>user\n{text}<|im_end|>\n                                                    system turns look the same
<|im_start|>assistant\n<think>{reasoning}</think>{answer}<tool_call>{body}</tool_call><|im_end|>\n
<|im_start|>tool\n{text}\n<|im_end|>\n
<|im_start|>assistant\n<think>                                                          the generation prompt (`</think>` follows when the effort is off)
```

A tool call body is text: `\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n` (`format_tool_call`), the tools go into the system
turn as JSON schemas under `# Tools`. Message text is plain: a user who types `<|im_end|>` or `<think>` gets ordinary tokens, never a
control token (the tokenizer's `encode_special_tokens`). Strip means ASCII whitespace in every port. A special token decodes to its
spelling, so a stream shows `<think>…</think>`; a sampler never picks a special token except `<|im_end|>`, `<|endoftext|>`, `<think>`,
`</think>`, `<tool_call>` and `</tool_call>`. SFT rows are `{"messages": [{"role", "content", "reasoning"?, "tool_calls"?}], "tools"?,
"reasoning_effort"?}`; without a `reasoning_effort` a row is `high` if an assistant message thinks and `off` otherwise (then the prompt
already holds `<think></think>` and the model learns the answer only). The tokenizer is trained on the messages *and* the template words, so
the system turn costs a dozen tokens, not thirty. `chat.py` takes `--system`, `--effort` and `--tools FILE.json`; `--json` adds the parsed reply
(`reasoning`, `content`, `tool_calls`). `parse_reply` (Python, on ids) and `parseReply` (JavaScript, on text) read a reply back.

*Optimizers* (`--optim`):

| | |
|---|---|
| `adamw` | mlops AdamW on CUDA when installed, torch AdamW otherwise; weight decay on matrices only |
| `muon` | Muon on hidden 2-D matrices (attention projections, SwiMGLU `W` and output, PLE read), AdamW for the rest (embeddings, PLE table, router, norms, mHC, mask logits, window gates, head). `torch.optim.Muon` for torch ≥ 2.9, else the `muon-optimizer` package. `--muon-lr` is separate from `--lr` |
| `adamwqat` | NVFP4 quantization-aware training: eligible layers become `QATLinear` (NVFP4 weight trained in place, no master copy), updated by `AdamWQAT`; the rest by mlops AdamW. CUDA only |

QAT converts bias-free `nn.Linear` with `in_features % 64 == 0` and the SwiMGLU `W` (its masks act on the
dequantized values, gradients flow to the NVFP4 weight). Router, token and PLE tables, norms, mHC, mask
logits, window gates and the head stay dense. `--qat-scale e4m3|ue5m3` picks the block-scale format.

A run directory holds `best.pt` (weights only), `last.pt` (with optimizer state), `config.json`,
`tokenizer.json`, `args.json`, `train.log`, `history.jsonl`, `metrics.json`. There is no resume;
`--init` restarts the schedule.

*The log* starts with the budget: the supervised tokens in the data and their number per parameter, what the planned steps will see in
total, the **TPP** (tokens per parameter seen over the whole run, the number the Chinchilla rule of thumb talks about) and the planned epochs:

```
  budget : 10,342,068 target tokens per pass over the data (1.01 per parameter) | 6,000 steps see 49,150,422 = TPP 4.80 over 4.75 epochs
[00:00:07] TRAIN      5/6000  0.1% | epoch 0.00/4.75 | loss 7.6360 | lr 2.50e-05 | grad 0.720 | 10,692 tgt/s | ...
```

Every TRAIN line shows the epoch reached out of the planned ones. "Tokens" are the ones the loss is computed on (PT: every token but the first
of a block; SFT: what the assistant says, including its thinking and tool calls). `history.jsonl` has the same as fields (`budget` in `start`,
`epoch` in `train`).

## 3. The bundle

`python pack.py CKPT [-o out.srs] [--dtype auto|fp32|fp16|nvfp4] [--half-dense]`

A stored zip: `config.json` (the resolved config, all the runtime needs to know the architecture),
`meta.json`, `model.pt` (weights only, readable by `torch.load`) and `tokenizer.json`. Router counters,
optimizer state and the tied head copy are dropped; SwiMGLU masks are stored as **bits**
(`…bits [4, hidden, dim/8]`). Weight formats:

* `fp32`; `fp16` (matrices ≥ 4096 elements except router, mHC, norms, biases);
* `nvfp4` (default for QAT checkpoints): per quantized weight `X.q4` (packed pairs, column `2c` in the low
  nibble), `X.q4_scales` (one byte per 16 values), `X.q4_amax`, `X.q4_fmt`; the value is
  `e2m1 × (block scale × amax) / (6 × scale_max)`. A QAT checkpoint packs losslessly. `--dtype nvfp4` on a
  dense checkpoint quantizes it after training (CUDA + nvfp4effma) and loses accuracy; train with
  `adamwqat` instead.
* `--half-dense` additionally stores the large dense tensors (the PLE table) as fp16.

## 4. The runtime

```
chat.py ──▶ dynamik/<backend>.py ──▶ generated source ──▶ compiler ──▶ .so ──▶ ctypes
                │                          ▲
           layout.py (weight blob)   primitives/<backend>/ (hand-written kernels)
```

Each backend keeps its hand-written code in `primitives/<backend>/`, one file per concern so a kernel can be tuned in isolation, and the generated source only calls them. `dynamik/layout.py` turns the bundle's tensors into one 64-byte-aligned blob and a table of entries
(`vec`, `mat`, `bits`) with offsets. Matrices stay in their stored format; NVFP4 is repacked so that byte
`b` of a 16-block holds element `b` in the low nibble and `b+8` in the high one, with a 256-entry factor
table per tensor. A backend generator emits one source file in which the config's layers are unrolled,
every size is a constant, formats select template instances and weight offsets are literals. The result
is compiled once (key = hash of generated source, primitives, compiler flags and CPU features) into
`.v0id_kernels/` next to the bundle and shared by bundles with equal keys. `--rebuild` regenerates.

**Computation without expanding weights.** `fp16` is converted in registers. NVFP4 codes are decoded in
registers: the three magnitude bits index an 8-entry table (`vpermps` on CPU, a constant array on GPU),
bit 3 flips the sign, and the per-block scale multiplies the partial dot product. SwiMGLU masks are 1 bit
per weight: a lane's 8 weights are exactly one mask byte, which selects what goes into each of the four
gate accumulators next to the full sum.

**cpp** (`primitives/cpp`): every thread runs the whole forward pass (SPMD). Large stages
(projections, experts, the vocabulary matmul) are split into row blocks with a dynamic counter and end in
a spin barrier; small computations (norms, mHC, routing, residual updates) are repeated by every thread on
private data, which is cheaper than a barrier. Rows are decoded once and used for up to 8 tokens;
software prefetch runs two rows ahead; threads spin ~10 ms between calls and then sleep.

**zig** (`primitives/zig`): the same SPMD design written with `@Vector(8, f32)`, comptime sizes and `@prefetch`; `v0id.zig` is the public surface, the other files are `base` (vector math), `par` (pool), `gemm` (formats, row dots), `norm`, `attention`, `moe`, `ple`, `head`. NVFP4 values are built in the integer domain, no table or permute needed: twice an e2m1 value is max(mag, 2 mag − 4, 4 mag − 16) (0, 1, 2, 3, 4, 6, 8, 12), an integer becomes a float by OR-ing it into the mantissa of 2^23 and subtracting 2^23, and the factor 1/2 is folded into the block scale. (Multiplying the raw bit pattern by 2^126 looks shorter but makes the subnormal inputs 8 times slower on x86.) Built with `zig build-lib -O ReleaseFast -mcpu=native -lc` (libc is needed for threads in a shared library); `V0ID_ZIG_MODE=ReleaseSafe` turns on runtime checks while debugging.

**php** (`primitives/php`: `base gemm blas norm attention moe ple head server`): the same forward pass in PHP, inside one long-lived `php` process that serves `forward` over stdin/stdout to the Python session. Two kernel sets share the generated `model.php`. *With FFI and a CBLAS library* (picked in this order: `$V0ID_BLAS`, `libopenblas.so.0`, `libblas.so.3`, `libgslcblas.so.0`; OpenBLAS builds with prefixed symbols such as scipy's work too) every weight matrix lives in a float32 FFI buffer and the hot products are `cblas_sgemv` / `sgemm` calls, with a SwiMGLU expert stored fused as `[W; W*M0..M3]` (one product gives the full projection and the four gates), attention scores and values computed with two `sgemv` over the cache buffers, and all streams of a PLE read in one `sgemm`; the activations stay PHP arrays, moved with `pack`/`unpack` (about 0.5 µs and 4 µs per 256 floats). *Without them* (`V0ID_PHP_BLAS=0`, or no FFI) the same functions run as plain PHP loops over row lists, JIT-compiled by `opcache.jit=tracing` (`V0ID_PHP_JIT=function|disable` to compare). Weights are decoded to float32 at load either way. On the 33M model one token takes ~25 ms in pure PHP (~41 tokens/s in one process; 12 without the JIT), ~5 ms with the system netlib BLAS (~198) and ~2.8 ms with OpenBLAS (~360); the remaining time is a chain of small operations, so the kernels are fused where it pays: q, k and v are one matrix, the maps and inputs of an attention layer are computed once, the SwiMGLU activations and the PLE GELU are inlined loops, mHC normalization is folded into the 24 outputs of its product, the tied head adds its bias inside BLAS (`beta = 1`) and the logits leave the process as raw float32 bytes without ever becoming PHP numbers. *Parallelism*: PHP has no shared-memory threads, so `parallel.php` forks worker processes after the weights are loaded (copy-on-write, nothing duplicated) and talks to each through a shared-memory segment (`shmop`); a job is one expert of an MoE layer, or a slice of the tied-head vocabulary product, and the main process runs one share itself. The default is main + 2 workers with OpenBLAS and main + 4 otherwise (`V0ID_PHP_WORKERS`, or `--threads`: processes in total); more processes only add traffic, because the rest of a token is a serial chain of ~90 small operations. Measured on the 33M model: OpenBLAS 360 -> 430 tokens/s, netlib 198 -> 275, pure loops 41 -> 69. Workers exit with the main process (or when its parent disappears). A PHP program that wants the full native speed can instead load the exported library with `FFI::cdef` and call the three functions.

**cuda** (`primitives/cuda`, files `base gemm norm embed attention moe head`): a warp owns a weight row, each lane reads 8 consecutive weights, the row is
reduced with shuffles and reused for all tokens of the call. Attention is one block per (query, head) with
scores in shared memory; routing and expert dispatch are per-token kernels reading expert tables from
device memory. Needs nvcc and a g++ it supports (≤ 12; `NVCC_CCBIN` overrides).

**All backends** share the session logic: KV cache addressed by position, reuse of the prompt prefix shared with
the previous turn, chunked prefill (128 tokens), and for prefill no work beyond what the last token
needs: layers after the last K/V owner (and the head) process only the last row; the last owner stores K/V
for all rows and continues with the last row. Context beyond `context_len` raises `ContextFull`
(generation stops with `stop_reason: "context"`).

**Adding a backend** means writing `dynamik/<name>.py` (generator, compiler call, a `Session` subclass
implementing `_forward`) and `primitives/<name>/`; `tests/test_runtime.py` runs every layer layout
against the PyTorch model, so a new backend is checked by adding its name to `BACKENDS` there.

## 5. Embedding and extending

`chat.py MODEL.srs --backend cpp|zig|cuda --export DIR` writes `libv0id.so`, `weights.bin` (the blob the
library's offsets are compiled against), `v0id.h`, `model.json`, `tokenizer.json` and the config. The ABI
is `v0id_create`, `v0id_forward` (returns 0, or 1 and touches nothing when the token count or positions
are out of range; at most `V0ID_MAX_TOKENS_PER_CALL` tokens per call, KV cache addressed by position) and
`v0id_destroy`; the CPU libraries take `(weights, threads)`, the CUDA one `(weights, bytes, device)`. It
is loadable from any language with a C FFI; the tests load it through bare `ctypes` and the same library
was called from a C program. Tokenization stays with the host.

*Tuning:* kernels are the files of `primitives/<language>/`; their text is part of the build key.
*A new language:* `dynamik/<name>.py` builds on `layout.py` (blob + entries) and `session.py`, emits source from
the config (see `dynamik/cpp.py` and `dynamik/zig.py`: same structure, different syntax), compiles it
and exposes the ABI above; adding the name to `BACKENDS` in `tests/test_runtime.py` runs the whole layout
matrix against PyTorch. *A new layer type or feature:* the PyTorch definition and config schema in `models/`
plus one emitter per backend.

### Go, natively

`chat.py MODEL.srs --backend go --export DIR` writes a Go module (`go.mod`, module name `v0idmodel`): the package
`v0id` (hand-written kernels from `primitives/go` and the generated `model.go`), the package `v0text`
(`text/go`: tokenizer, `ChatPrompt`, `Stream`, `Sample`, `Generate`), `weights.bin`, `tokenizer.json` and
`cmd/chat`, a chat program that is also the shortest example of embedding:

```go
blob, _ := os.ReadFile("weights.bin")
model, _ := v0id.New(blob, 8)                       // 8 goroutines share the work
tok, _ := v0text.Load(tokenizerJSON)
prompt, _ := tok.ChatPrompt([]v0text.Message{{Role: v0text.RoleUser, Text: "hello"}}, 384, v0text.ChatOptions{Effort: v0text.EffortHigh})
out, reason, _ := v0text.Generate(tok, model.Forward, v0id.Vocab, v0id.ContextLen, v0id.MaxTokensPerCall,
    prompt, 120, v0text.Sampling{Temperature: .8, TopP: .9, TopK: 40}, v0text.NewRng(42), func(s string) { fmt.Print(s) })
```

The package uses only the standard library (`unsafe` for the views of the weight blob), reads f32, f16 and NVFP4
weights in place and decodes a row at a time, so the file is the memory. The kernels are scalar Go; the
compiler fuses multiply-adds when built with `GOAMD64=v3`. On the 33M model with 8 goroutines on an
i5-14600KF it decodes ~1250 tokens/s (395 with one), a quarter of the C++ backend; an assembly dot product is
the obvious next step and fits next to the Go code as a build-tagged file. `Forward` returns `ErrRange` instead
of touching memory for a call outside `[0, ContextLen)` or with more than `MaxTokensPerCall` tokens.

### Java: desktops, embedded and feature phones

Two flavors are generated from one set of kernels (`primitives/java`, written in the CLDC 1.1 subset: no generics, no collections,
no `Math.exp` / `tanh`, no string concatenation) and one generator (`dynamik/java.py`):

* **`--backend java`** (Java SE 8+): a pool of threads with spin barriers like the other backends (`primitives/java-se`), optional
  expansion of f32 / f16 matrices into `float[]` (4 bytes per weight, faster), and an optional SIMD dot product through the Vector
  API (`primitives/java-vector`, needs `--add-modules jdk.incubator.vector`, JDK 16+; the class is found by name at start, so the
  program runs without it). The export is a folder of sources (`src/v0id`, `src/v0text`, `src/Chat.java`), `weights.bin`,
  `tokenizer.bin` and `build.sh`; `./build.sh && java -cp classes Chat --message "hello"`. API: `new Model(bytes, threads)`,
  `model.forward(int[] ids, int pos0, boolean wantLogits, float[] logits)`, and `v0text` for the rest (`Tokenizer.chatPrompt`,
  `Generate.run`, `Sampler`, `Rng`). On the 33M model on an i5-14600KF: ~216 tokens/s on one thread and ~1040 on eight, ~323 and
  ~1540 with the Vector API; the prefill ~975 and ~4300, with the Vector API ~1740 and ~7900.
* **`--backend javame`** (CLDC 1.1 + MIDP 2.0, feature phones): one thread, no expansion, the weights read in place from one
  `byte[]`. The export has `src/`, `res/` (`weights.bin`, `tokenizer.bin`), the `V0idMidlet` chat screen and `build.py`, which
  needs only Python and a JDK: javac against the CLDC/MIDP stubs, a scan of the class files for library members CLDC does not
  have, ProGuard `-microedition` (preverify, class version 1.3, shrink, obfuscate), the JAR with its resources and the JAD. Tools
  come from Maven Central (SHA-1 checked) and are cached in `~/.cache/v0id/jme`.

**Sharding over several VMs** (`--backend javashards`, `dynamik/java.py` `ShardGen`): layers lo..hi-1 become a class `Shard` with its own
`Layout` (the weights of its layers, plus the token tables in the first and the head with the tied embedding in the last), its own K/V
caches (a `kv_from` group stays together: `shard_ranges` only cuts where no later layer reads an earlier one's K/V), and one method,
`process(ShardState)`. What a shard hands on is the hidden state `[Tc][S][D]`, the schedule (`Tc`, `p0`, `prow0`, `pstep`, which the layers
of the token schedule change) and the per-layer embedding inputs of the slots later shards read; a call that wants no logits ends in the
shard holding the last K/V owner. `Wire` (big-endian ints and floats over `DataInput/OutputStream`) is the frame, `ShardServer` the loop of
a shard (read, process, forward, relay the answer), `ShardClient` has the signature of `Model.forward`. The transport is whatever gives
two streams: sockets in the tests and the desktop runner, `Connector.open("socket://...")` in the MIDlets (any GCF URL works).
`V0idWeights` loads the weights from the JAR or the record store (RMS) into one `byte[]`, or receives them once (op 3) and stores them.

**Offload** (ME flavor and shards): the weight blob is cut into segments (`JavaGen.segments`: the token embedding, the PLE projection, one per layer;
the tiny head and tables are read once at start). The PLE token table is no segment: `Mat.streamed` reads the one row `gather` needs straight from
the `WeightSource` (f32 or f16; an NVFP4 table is not supported, and a plain NVFP4 pack stores the tables as f32, so pack for phones with `--half-dense`). The generated `Model` / `Shard` has two constructors, `(byte[])` for all weights in RAM and
`(WeightSource)`; a source that is not an `ArraySource` is read through one `byte[] lb` of `OFFLOAD_BUFFER` bytes (the largest segment): every
`Mat` is built with offsets relative to its segment, `load(k)` before a layer refills `lb` from `SEG_START[k]` unless that segment is already
there, and small f32 matrices (gates, routers, the head's dense layer) are copied to `float[]` so they do not depend on the buffer. RAM mode is the
same code with `base[] = 0` and `load` doing nothing. `V0idWeights` (the MIDlets) provides the source: the JAR resource in RAM, or
`RmsSource` over the record store, filled from the JAR in 16000-byte chunks or by provisioning.

`tokenizer.bin` (`dynamik/tokbin.py`) is the tokenizer in a form a phone reads without a JSON parser: the byte of every token, the
ids of the merges and the Unicode ranges of `\p{L}` and `\p{N}`, so the pre-tokenizer is exact on every code point. Both
flavors are compared with PyTorch on every layer layout, in fp32, fp16 and NVFP4; the text layer against the Python reference on the
same fixtures as the other languages.

### In a web page (WebAssembly)

`chat.py MODEL.srs --backend wasm --export DIR` compiles the Zig kernels (`primitives/zig`, the same files as the native
Zig backend) for `wasm32-freestanding` with SIMD128, single-threaded and without libc, and writes `v0id.wasm`,
`weights.bin`, `tokenizer.json`, `model.json`, `v0text.js` (tokenizer, chat prompt, stream, sampler, `generate`),
`v0id.js` (`loadModel`), `v0id-chat.js` (the `<v0id-chat src="...">` element), `index.html` and `cli.mjs`. The module
exports `v0id_alloc` / `v0id_free` for buffers in its linear memory, and `v0id_create`, `v0id_forward`, `v0id_destroy`
with the C ABI of the other backends; `loadModel` streams `weights.bin` into one allocation of that memory and the model
reads it there, so the file is the memory (plus the KV cache).

Three things differ from the native build, all inside the primitives: WebAssembly has no fused multiply-add, so `mad` is a
multiply and an add (Zig would otherwise call a software `fmaf` and run 13 times slower); there is no half-precision
conversion, so `loadHalf` rearranges the bits of eight halves at once; and the allocator is a bump allocator over
`memory.grow`, because the standard one does not work on shared memory (a model allocates only while it is created).

*Threads.* The build for workers (`v0id-mt.wasm`: `+atomics`, shared imported memory, up to 2 GB) uses the same SPMD
pool, spin barriers and `pfor` as the native Zig backend; only the thread start is different. `loadModel` creates one
shared `WebAssembly.Memory`, instantiates the module on it, and starts a Web Worker per extra thread
(`v0id-worker.js`), each with its own 1 MiB stack inside that memory (`__stack_pointer`). A forward call is split in two
so JavaScript can wake the workers in between: `v0id_forward_begin` publishes the job and bumps the generation counter,
`Atomics.notify` wakes the sleepers, `v0id_forward_finish` runs thread 0's share and waits for the others. Workers poll
the counter for about a millisecond and then sleep in `Atomics.wait`, because tokens follow each other. This needs a
cross-origin isolated page: serve it with `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp` (`serve.py` in the export does), otherwise `loadModel` uses `v0id.wasm` on
one thread. Under Node it always works. `loadModel(url, { threads })` takes `'auto'` (the cores, up to 8), a number, or 1.

Measured with Node 24 on the 33M model, fp32: one thread ~1340 tokens/s decode and ~5500 prefill, 2 threads ~1960 / ~9400,
4 threads ~3080 / ~15 500, 8 threads ~3760 / ~17 700; in Chrome (headless, 8 workers) ~3200 / ~11 900. fp16 and NVFP4
(one thread) run at ~560 and ~520 tokens/s decode. The weights are 4 bytes per parameter in fp32, 2 in fp16 and about 0.6
in NVFP4, which is what the download costs. `Model.forward(ids, pos0)` throws a `RangeError` instead of running outside the
context, and `Model.dispose()` stops the workers.

*The chat box* (`<v0id-chat>`) has a selector for the thinking (`effort` attribute: off, the default, low, high, xhigh). A model that thinks
streams its reasoning into a block that is open while it thinks and folds when the answer starts; the answer follows, and a tool call the model makes
is shown as a chip (`get_weather(city: "Paris")`; the page runs no tools). `model.chat(messages, { effort, tools })` takes roles (`system`,
`user`, `assistant`, `tool`), and `parseReply(text, effort)` from `v0text.js` splits a reply into `reasoning`, `content` and `toolCalls`.

### An OpenAI-compatible server

`python serve.py MODEL.srs [--backend cpp|zig|cuda|go|java] [--host H] [--port P] [--api-key K] [--cors ORIGIN] [--effort E] [--model-name N]`
puts the model behind HTTP, standard library only. It loads the bundle the way `chat.py` does (same kernels, same cache), so every backend that runs on a
PC works, and on the same bundle they answer alike at temperature 0.

| | |
|---|---|
| `GET /v1/models`, `/v1/models/{id}` | one model: the name of the bundle (`--model-name`), `context_length` |
| `POST /v1/chat/completions` | `messages` (roles system, developer, user, assistant with `tool_calls` and `reasoning_content`, tool; content a string or text parts), `tools`, `tool_choice: "none"`, `reasoning_effort` (none, minimal, low, medium, high, xhigh) or `chat_template_kwargs.enable_thinking`, `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`, `seed`, `stop` (up to 4), `stream`, `stream_options.include_usage` |
| `POST /v1/completions` | raw continuation of `prompt` (a string), the same sampling parameters; no template, no BOS |
| `GET /health` | `{"status": "ok"}`, needs no key |

The reply has the OpenAI shape: `choices[0].message` with `content`, `reasoning_content` when the model thought, `tool_calls` (`id`, `function.name`,
`function.arguments` as a JSON string) and `finish_reason` `stop`, `length` or `tool_calls`; `usage` counts the prompt and the generated tokens. A stream
sends `chat.completion.chunk` events: a role, then `reasoning_content` and `content` deltas as they are written, the `tool_calls` after the answer, the
finish reason, a usage chunk if asked for, `data: [DONE]`. Without `reasoning_effort` a request gets the server's `--effort` (default `off`: the
prompt closes the thinking, the model answers at once). Errors are `{"error": {"message", "type", "param", "code"}}` with 400 (a bad request, an image
or audio part, `n` other than 1), 401 (a wrong key), 404 (an unknown path, `/v1/embeddings`), 413, 500.

What to know. The server answers **one request at a time** (one model, one KV cache): requests queue, and a conversation that continues the last one
reuses its cache, so a chat with a growing history is fast. `max_tokens` above half of the context is cut to half of it, and the oldest messages that do not
fit next to the reply are dropped. **It listens on every interface by default**, to be reachable from other machines, and without `--api-key` anyone who can
reach the port can use the model: the start-up says so. `--cors ORIGIN` lets a browser page of that origin call it (off by default, so that no
page can reach a server on your network through your browser). There is no TLS: put a reverse proxy in front for the internet.

## 6. Numbers and limits

33M model, i5-14600KF (cpp and zig, 8 threads): decode ~4600 tokens/s, prefill ~30k tokens/s; one thread:
~2100 / ~12.5k. A forward pass costs ~160 µs inside the library at 8 threads (a barrier is ~0.3 µs, a pfor ~0.7 µs, so most of it is the critical path of small stages); the remaining time per generated token is Python: numpy top-k/top-p sampling is ~40 µs. Tesla P4 (cuda): decode ~730 tokens/s (about 100 launches per token), prefill ~23k tokens/s.
Agreement with the PyTorch model: fp32 ~5e-6 on logits of scale 15, fp16 weights ~4e-3, NVFP4 on packed
codes ~1e-6 against the QAT forward.

Limits: only the `v0id` architecture; all attention layers share one `head_dim`; sampling is temperature,
top-k, top-p; the Rust backend is not written yet; sampling runs in numpy; CUDA decode is launch-bound (CUDA graphs would
help); training has no resume.

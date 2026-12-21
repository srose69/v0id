# v0id

v0id is a family of small causal language models defined by a per-layer YAML config, plus the
tooling around it: PT/SFT training (`train.py`), packing into one `.srs` file (`pack.py`), a chat
runtime (`chat.py`) whose kernels are generated for the exact model, and tests. A config
chooses the stem, the residual stream, RoPE/YaRN, the context length and a list of layers; the
shipped configs are two points in that space ([v0id-33m](models/configs/v0id-33m.yaml),
[v0id-test](models/configs/v0id-test.yaml)).

```
train.py        --pt / --sft training
pack.py         checkpoint -> .srs (config + weights + tokenizer)
chat.py         chat / completion; generates and compiles kernels for the bundle's config
models/         the architecture: config.py layers.py v0id.py rope.py ple.py, configs/*.yaml
training/       data, optimizers, NVFP4 QAT, logging
dynamik/        kernel generators: cpp.py cuda.py rust.py (+ layout.py weight blob, session.py)
primitives/     hand-written kernels the generators compose: cpp/ cuda/ rust/
tests/          pytest
docs/           guide.md (how everything works), config.md (every key)
```

## Quick start

```bash
pip install -r requirements.txt

python train.py --pt corpus/ --config models/configs/v0id-33m.yaml --out runs/pt
python train.py --sft dialogues.jsonl --init runs/pt/best.pt --out runs/sft
python train.py --sft result.json --tgx --tgx-target user123 --init runs/pt/best.pt   # Telegram export

python pack.py runs/sft/best.pt -o model.srs        # --dtype fp16 | nvfp4 | auto
python chat.py model.srs                            # --backend cpp|cuda, --message, --prompt, --bench
```

`--optim adamw|muon|adamwqat`: `adamwqat` trains the linear layers as NVFP4 in place
([mlops-optimizers](https://github.com/srose69/mlops)); `pack.py` then stores NVFP4 and the runtime
computes on the packed codes without expanding them.

## Architecture

```
ids ─ factorized embedding [vocab, E] ─ lift to dim ─▶ residual stream(s) ─▶ layers ─▶ read-out ─▶ ALBERT head (tied to the table)
        └─ per-layer embeddings (PLE): one vector per layer, read after the layer
```

A model is a stem plus a list of layers; every layer is one of two types and is parameterized
independently:

| layer `type` | contents | per-layer parameters |
|---|---|---|
| `block` | attention, then an FFN | `attn`, `ffn`, `ple` |
| `recurrent` | an FFN applied `loops` times with shared weights, no attention | `ffn`, `loops`, `ple` |

**`attn`** is local grouped-query attention, configured per layer:

| key | meaning |
|---|---|
| `heads`, `kv_heads`, `head_dim` | GQA shape (`kv_heads` divides `heads`; `head_dim` is the same in all layers) |
| `window` | the attention span in tokens, **per layer**. A list, e.g. `[64, 512, 2048]`, gives one attention per timescale over the same q/k/v, mixed per head and token by a learned softmax gate (initialised uniform) |
| `kv_from` | index of an earlier layer whose K/V this layer reuses: no k/v projections, no KV cache of its own |

**`ffn`**

| `kind` | parameters | |
|---|---|---|
| `swimglu` | `hidden` | one SwiMGLU: shared `W`, four binary masks, output projection |
| `moe` | `hidden`, `experts`, `top_k`, `shared`, `router_bias_lr` | `experts` SwiMGLUs; a sigmoid router picks `top_k` per token with an aux-loss-free balancing bias; `shared: true` adds an always-on expert |

**Stem and residual**: `dim`, `embedding_dim`, `ple_dim` (null disables PLE) and
`residual`: `mhc` (`streams` parallel streams mixed by Sinkhorn-normalized matrices), `gate`
(GTrXL output gate) or `plain`.

**Context**: `context_len` is the number of positions the model is meant to handle (KV capacity in
the runtime, the training-length default for YaRN). `rope` is `default` or `yarn`
(`factor`, `original_max_len` — default `context_len / factor` —, `beta_fast`, `beta_slow`,
`attention_factor`).

```yaml
context_len: 2048
dim: 256
embedding_dim: 64
ple_dim: 256
rope: {type: yarn, factor: 4.0}          # trained at 512, usable up to 2048
residual: {type: mhc, streams: 4, sinkhorn_iters: 20}
layers:
  - type: block
    attn: {heads: 4, kv_heads: 2, head_dim: 64, window: [128, 2048]}   # two timescales, gated
    ffn:  {kind: moe, hidden: 256, experts: 16, top_k: 4}
  - type: block
    attn: {heads: 4, kv_heads: 2, head_dim: 64, window: 2048, kv_from: 0}
    ffn:  {kind: swimglu, hidden: 256}
  - type: recurrent
    ffn:  {kind: swimglu, hidden: 256}
    loops: 2
```

Every key, default and constraint: [docs/config.md](docs/config.md). The math of each part and how
training, packing and the runtime work: [docs/guide.md](docs/guide.md).

## Runtime backends

`chat.py` reads `config.json` from the bundle and `dynamik/<backend>.py` writes source specialized
for it (layers unrolled, every size a constant, weight offsets baked in), compiles it once and
caches it in `.v0id_kernels/` next to the bundle.

| backend | status | notes |
|---|---|---|
| `cpp` | works | AVX2/FMA, own thread pool with spin barriers, software prefetch, reads NVFP4 / fp16 / fp32 and 1-bit masks directly |
| `cuda` | works | warp-per-row kernels reading the same formats; nvcc with g++ ≤ 12 |
| `rust` | planned | |

33M config, i5-14600KF, 8 threads: ~5000 tokens/s decode (0.2 ms/token), ~30k tokens/s prefill;
Tesla P4: ~730 tokens/s decode (launch-bound), ~23k tokens/s prefill. All backends agree with the
PyTorch model to float32 rounding (fp16 weights ~1e-3, NVFP4 computed on the packed codes: 1e-6
against the QAT forward).

## Tests

```bash
pytest tests                                       # CPU
CUDA_VISIBLE_DEVICES=1 pytest tests                # + CUDA, NVFP4 QAT (needs mlops-optimizers, nvfp4effma)
```

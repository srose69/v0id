# Config reference

`load_config(path | yaml text | dict)` in `models/config.py` builds a `ModelConfig`; unknown keys
and invalid values raise `ValueError` naming the key. `config_to_dict` gives the resolved form
that checkpoints and `.srs` bundles store (`config.json`).

## Top level

| key | default | |
|---|---|---|
| `arch` | `v0id` | the only architecture |
| `name` | `v0id` | shown in logs and bundles |
| `vocab_size` | 16384 | `train.py` overrides it with the tokenizer's size |
| `dim` | 256 | residual width |
| `embedding_dim` | 64 | token table width (≤ `dim`); `embedding_proj` lifts it to `dim`; the output head decodes back through the same table |
| `ple_dim` | 256 | per-layer embedding width, `null` disables PLE |
| `norm_eps` | 1e-6 | RMSNorm / LayerNorm epsilon |
| `context_len` | 2048 | positions the model is meant to handle: KV-cache capacity in the runtime (`ContextFull` beyond it), `train.py` checks block and prompt+reply lengths against it, and it sets YaRN's default training length |
| `rope` | see below | |
| `residual` | see below | |
| `layers` | required | non-empty list |

## `rope`

| key | default | |
|---|---|---|
| `type` | `default` | `default` or `yarn` |
| `theta` | 10000 | base |
| `factor` | 1.0 | yarn: extension factor, ≥ 1 (1 equals `default`) |
| `original_max_len` | null | yarn: length the model is trained at; null resolves to `context_len / factor` when the config is loaded (the resolved value is what checkpoints store) |
| `beta_fast`, `beta_slow` | 32, 1 | yarn: ramp bounds in rotations over `original_max_len`, `beta_fast > beta_slow > 0` |
| `attention_factor` | null | yarn: cos/sin multiplier; null = `0.1 ln(factor) + 1` |

YaRN follows arXiv:2309.00071 and the formulas of transformers' `_compute_yarn_parameters`:
dimension `i` has `r_i` rotations over `original_max_len`; `r_i > beta_fast` keeps the original
frequency, `r_i < beta_slow` divides it by `factor`, between the two a linear ramp blends them.
The multiplier is applied to cos and sin, so attention logits scale by its square.

*Stretching a trained model.* `train.py --init CKPT --context-len 4096 --rope-factor 8` fine-tunes a checkpoint with a longer context: the flags replace `context_len` and
`rope.factor` of the checkpoint's config (the model needs `rope: {type: yarn}`), and `original_max_len` stays `context_len / factor`, the length it was trained at (512 here).
Choose the two so that this ratio does not change, or the positions are rescaled wrongly. The RoPE tables of the checkpoint are not loaded, they follow the new config.

## `residual`

| `type` | keys | state |
|---|---|---|
| `mhc` | `streams` (≥ 2, default 4), `sinkhorn_iters` (default 20) | `[batch, seq, streams, dim]`; per sublayer a pre-mix, a post-scale and a doubly-stochastic stream-mixing matrix computed from the normalized state (arXiv:2512.24880); read out by a learned sigmoid mix before the final norm |
| `gate` | | `[batch, seq, dim]`, `x + sigmoid(Wx + b) * branch`, bias starts at -2 |
| `plain` | | `x + branch` |

## `layers[]`

| key | default | |
|---|---|---|
| `type` | `block` | `block` or `recurrent` |
| `attn` | | required for `block`, forbidden for `recurrent` |
| `ffn` | | |
| `loops` | 1 | `recurrent` only, ≥ 1; the same weights, residual and PLE read every loop |
| `ple` | true | read the per-layer embedding after the layer (ignored when `ple_dim` is null) |
| `keep` | null | token schedule, see below; null = every token |

### `keep`: which tokens a layer sees

`keep: {every: N, offset: k, mode: skip | attn}` selects the tokens at positions `p` with `p % N == k` (positions
count from the start of the sequence or prompt). Layers can use different offsets, so a token can be kept by one
layer and not by another: `every: 3` with offsets 0, 1, 2 on three layers writes each token to exactly one of
the three KV caches (KV memory ÷ 3). RoPE and windows keep using the true positions.

| `mode` | unselected tokens | selected tokens | KV |
|---|---|---|---|
| `skip` (default) | bypass the whole layer unchanged: no attention, no FFN, no PLE read, no compute | the normal layer, attending only to selected earlier tokens (and themselves) | only selected tokens are written, `context_len / N` slots |
| `attn` (block only) | skip the attention sublayer, still run the FFN and PLE read | attention, FFN, PLE | only selected tokens are written, `context_len / N` slots |

`attn` is the sparse-KV schedule of [LoomFormer-Paraplex](https://github.com/srose69/Loomformer-Paraplex)
(`attn_token_stride` with a `staggered` offset per layer). A `kv_from` layer has its own `keep` for its queries
but reads the source layer's slots, so a selected query at a position the source did not keep attends to the
source's earlier kept tokens only; a query with no visible key gets a zero attention output. A schedule changes
what the network computes: train with it, do not switch it on for a dense checkpoint.

### `attn`

| key | default | |
|---|---|---|
| `kind` | `gqa` | |
| `heads` | 4 | |
| `kv_heads` | 2 | divides `heads` |
| `head_dim` | 64 | even, identical in all layers; `heads * head_dim` need not equal `dim` |
| `window` | 2048 | span in tokens, current token included; **one size or a list of distinct sizes** (up to 8 on cuda). A list gives one softmax attention per window over the same q/k/v and RoPE; a learned per-head, per-token softmax gate (`window_gate`, dim → heads × windows, zero-initialised = uniform mix) combines them, so heads can read several timescales. Windows longer than the sequence behave as full causal attention |
| `kv_from` | null | earlier layer index that owns K/V (a layer that itself has `kv_from` cannot be a source); `kv_heads` and `head_dim` must match the source |

K/V of a layer with `kv_from: j` are the keys and values layer `j` computed (RoPE applied);
only the queries differ. In the runtime this layer adds no KV cache.

### `ffn`

| key | default | used by |
|---|---|---|
| `kind` | `swimglu` | `swimglu` or `moe` |
| `hidden` | 256 | both |
| `experts` | 16 | `moe` |
| `top_k` | 4 | `moe`, `1 ≤ top_k ≤ experts` |
| `shared` | false | `moe`: one extra SwiMGLU applied to every token |
| `router_bias_lr` | 0.001 | `moe`: step of the balancing bias after each optimizer step |

Parameter counts per SwiMGLU: `W` `hidden*dim`, four masks `4*hidden*dim`, output `dim*hidden`.
Masks are `mask_logits >= 0` in the forward pass (straight-through gradient); the runtime stores
and uses them as exact 0/1.

## `train` (optional)

Training settings that belong to a model live next to it, so a run is reproducible from one file. `train.py` reads them as the
defaults of its flags; a flag on the command line wins, and `load_config` ignores the section (it is not part of the model, so it is
not stored in checkpoints or bundles). The device, `--out`, the data, `--init` and `--tokenizer` stay flags.

| key | flag | |
|---|---|---|
| `optim` | `--optim` | `adamw`, `muon`, `adamwqat` (NVFP4 quantization-aware training) |
| `steps`, `warmup` | `--steps`, `--warmup` | optimizer steps; linear warmup, `0 <= warmup < steps` |
| `batch_size`, `grad_accum` | `--batch-size`, `--grad-accum` | microbatch in blocks, and how many microbatches make one optimizer step |
| `block_size`, `context_tokens` | `--block-size`, `--context-tokens` | `--pt` window / `--sft` prompt cap, in tokens (defaults: derived from the model) |
| `lr`, `muon_lr`, `weight_decay`, `clip` | the same | |
| `qat_scale` | `--qat-scale` | `ue5m3` or `e4m3` (adamwqat) |
| `validation_fraction`, `eval_every`, `eval_examples`, `patience` | the same | `eval_examples: 0` = the whole validation set |
| `log_every`, `seed`, `threads` | the same | |

An unknown key is an error. Every shipped config has one; except in `v0id-10m` (measured in short runs) and `v0id-test` (a smoke run), the values
are starting points that were not tuned.

## `train` (optional)

Training settings next to the architecture, so one file says how a model is meant to be trained. The section is not part of the model: `load_config`
drops it, it is not stored in checkpoints or bundles, and every other tool ignores it. `train.py` reads it as the **defaults** of its flags, and a flag on the
command line wins (`--config X.yaml --steps 500`). A key that is not a training flag is an error, so a typo does not silently fall back to a default.

| key | flag | default |
|---|---|---|
| `optim` | `--optim` | `adamw` (`muon`, `adamwqat` = NVFP4 QAT) |
| `steps`, `warmup` | `--steps`, `--warmup` | 10000, 200 |
| `batch_size`, `grad_accum` | `--batch-size`, `--grad-accum` | 4, 4 (the microbatch and the number of microbatches per optimizer step) |
| `block_size`, `block_stride`, `context_tokens` | `--block-size`, `--block-stride`, `--context-tokens` | `--pt` window (default: the length the model trains at), a window every `block_stride` tokens (default: the window size, no overlap; a small stride suits a small corpus), `--sft` prompt cap |
| `lr`, `muon_lr`, `weight_decay`, `clip`, `qat_scale` | the same | 1e-3 (1e-4 with `--init`), 0.02, 0.01, 1.0, per optimizer |
| `validation_fraction`, `eval_every`, `eval_examples`, `patience` | the same | 0.02, 250, 256 (0 = all), 8 |
| `log_every`, `seed`, `threads` | the same | 25, 42, 2 |
| `fim_rate` | `--fim-rate` | 0 (`--pt`: the share of documents rewritten as fill-in-the-middle) |

The device, the output folder, the data (`--pt`, `--sft`, `--limit`, `--text-column`), `--init`, `--tokenizer` and `--vocab-size` stay flags: they belong to a machine or a run, not to a model.
Every shipped config has a section. Only `v0id-10m` and `v0id-pocket` have been run with theirs; the others are starting points (the defaults written out,
with a smaller microbatch and a lower learning rate for the 100M+ models), not tuned values.

## Constraints that matter

* all attention layers share one `head_dim`;
* `kv_from` points backwards at a layer with its own K/V;
* the C++ and CUDA backends need `dim`, `embedding_dim`, `ple_dim`, `heads * head_dim` and every
  `ffn.hidden` to be multiples of 16 and `head_dim` a multiple of 8 (the generators say so
  before compiling); CUDA also needs windows ≤ 12000 keys and ≤ 32 routed experts;
* for NVFP4 QAT a layer is quantized only if its input width is a multiple of 64
  (`dim`, `embedding_dim`, `heads * head_dim`, `hidden`, `ple_dim`, whichever feeds the matrix);
  other matrices stay dense;
* `dim` and the SwiMGLU mask layout store masks as bits, so `dim` must be a multiple of 8.

## Shipped configs

All in `models/configs/`; `tests/test_configs.py` builds every one and checks the generated runtimes against PyTorch on
the smaller ones. `vocab_size` is replaced by the tokenizer's size when `train.py` builds the tokenizer.

| config | params | what it is |
|---|---|---|
| `v0id-nano` | 1.2M | smallest useful model: plain residual, no PLE, shared K/V, a looped FFN for depth |
| `v0id-10m` | 10M | every feature in one model, shaped for NVFP4 QAT: mHC, YaRN, PLE, MoE with and without a shared expert, 1-3 attention spans, shared K/V, `keep` in both modes, a looped tail |
| `v0id-chat-14m` | 14M | conversation: gate residual, PLE, K/V shared in pairs, three attention spans |
| `v0id-33m` | 33M | the reference model: MoE + shared expert, mHC, YaRN, a recurrent tail |
| `v0id-q4` | 19M | every matrix width a multiple of 64, made for `--optim adamwqat` |
| `v0id-long-8k` | 19M | three gated timescales (64 / 512 / 8192) in the first layer, YaRN ×4 |
| `v0id-kv-split-3` | 13M | `keep: every 3, offsets 0/1/2, skip`: each token in one of three KV caches |
| `v0id-sparse-attn` | 14M | LoomFormer-style `keep: every 2, mode attn`, alternating offsets |
| `v0id-loop-deep` | 13M | two attention layers around an MoE FFN applied 12 times |
| `v0id-thin-deep` | 22M | 16 narrow blocks, K/V shared in pairs |
| `v0id-attn-light` | 28M | attention in 2 of 8 layers, FFN-only recurrent layers between |
| `v0id-base-100m` | 103M | general base model: MoE every third block, K/V sharing, YaRN to 8k |
| `v0id-moe-wide` | 135M | 16 experts, top-2, shared experts, mHC, YaRN ×2 |
| `v0id-pocket` | 0.24M | for feature phones (Java ME): 2k vocabulary, 3 layers, about 0.5 MB in fp16; see the README |
| `v0id-test` | 0.17M | every feature at toy size; the tests and smoke runs load it |

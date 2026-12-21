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

* `v0id-33m.yaml`: the 33M model: four layers (MoE, MoE + shared expert, dense with K/V from layer 1,
  recurrent × 2), mHC with four streams, YaRN ×4 over a 2048 context.
* `v0id-test.yaml`: ~0.3M parameters with every feature at toy size (a gated two-timescale layer, MoE
  with a shared expert, K/V sharing, a recurrent layer, mHC with two streams, YaRN); the tests and smoke
  runs load it.

"""v0id: a small causal LM assembled from a per-layer YAML config.

Stem: factorized token table (embedding_dim -> dim), Gemma-3n per-layer embeddings,
mHC / gated / plain residual streams. Layers: ``block`` (local GQA + SwiMGLU or routed MoE)
or ``recurrent`` (attention-free SwiMGLU looped). Head: ALBERT-style, tied to the token table.
Forward always recomputes the supplied prefix; ``attention_padding_mask`` is True for valid
tokens (padding queries produce logits but are not routed).
"""
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig, load_config
from .hyper_connections import HyperConnectionHead
from .layers import AttnLayer, RMSNorm, RecurrentLayer, RoutedMoE
from .ple import PerLayerEmbeddingBank


class AlbertPredictionHead(nn.Module):
    """H -> E, GELU, LayerNorm, tied E -> vocabulary."""
    def __init__(self, c, embedding):
        super().__init__()
        self.dense = nn.Linear(c.dim, c.embedding_dim)
        self.norm = nn.LayerNorm(c.embedding_dim, eps=c.norm_eps)
        self.decoder = nn.Linear(c.embedding_dim, c.vocab_size)
        self.decoder.weight = embedding.weight

    def forward(self, hidden):
        return self.decoder(self.norm(F.gelu(self.dense(hidden), approximate='tanh')))


class V0ID(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config if isinstance(config, ModelConfig) else load_config(config)
        self.embedding = nn.Embedding(c.vocab_size, c.embedding_dim)
        self.embedding_proj = nn.Linear(c.embedding_dim, c.dim, bias=False)
        ple_layers = c.ple_layers
        self.ple_index = {layer: slot for slot, layer in enumerate(ple_layers)}
        for i, layer in enumerate(c.layers):
            cls = AttnLayer if layer.type == 'block' else RecurrentLayer
            self.add_module(f'block{i + 1}', cls(c, layer, i in self.ple_index))
        self.ple = (PerLayerEmbeddingBank(c.vocab_size, c.dim, c.ple_dim, c.norm_eps, len(ple_layers))
                    if ple_layers else None)
        self.hc_head = (HyperConnectionHead(c.dim, c.residual.streams, c.norm_eps)
                        if c.residual.type == 'mhc' else nn.Identity())
        self.final_norm = RMSNorm(c.dim, c.norm_eps)
        self.head = AlbertPredictionHead(c, self.embedding)
        self.apply(self._init_weights)
        for module in self.modules():
            if getattr(module, 'window_gate', None) is not None:   # start as a uniform mix of timescales
                nn.init.zeros_(module.window_gate.weight)
                nn.init.zeros_(module.window_gate.bias)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, 'bias', None) is not None:
                nn.init.zeros_(module.bias)

    @property
    def blocks(self):
        return [getattr(self, f'block{i + 1}') for i in range(len(self.config.layers))]

    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, RoutedMoE)]

    def update_router_bias(self):
        for moe in self.moe_layers():
            moe.update_router_bias()

    def router_stats(self):
        return {f'block{i + 1}': b.ffn.stats() for i, b in enumerate(self.blocks)
                if isinstance(b.ffn, RoutedMoE)}

    @staticmethod
    def empty_kv(x, attn):
        none = x.new_zeros(x.shape[0], attn.kv_heads, 0, attn.head_dim)
        return none, none, torch.zeros(0, dtype=torch.long, device=x.device), None

    def forward(self, input_ids, attention_padding_mask=None):
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError('input_ids must be nonempty [batch, sequence]')
        c = self.config
        original = self.embedding_proj(self.embedding(input_ids))
        x = original
        if c.residual.type == 'mhc':
            x = original.unsqueeze(-2).expand(*original.shape[:-1], c.residual.streams,
                                              original.shape[-1]).contiguous()
        payloads = self.ple(original, input_ids).unbind(-2) if self.ple is not None else ()
        kvs = {}
        for i, (layer, block) in enumerate(zip(c.layers, self.blocks)):
            shared = kvs.get(layer.attn.kv_from) if layer.attn and layer.attn.kv_from is not None else None
            payload = payloads[self.ple_index[i]] if i in self.ple_index else None
            every, offset = c.schedule(i)
            mode = c.keep_mode(i)
            idx = torch.arange(offset, input_ids.shape[1], every, device=input_ids.device) if mode else None
            kv = None
            if mode is None:
                x, kv = block(x, kv=shared, attention_padding_mask=attention_padding_mask, per_layer_input=payload)
            elif mode == 'attn':
                # every token runs the FFN; only the selected ones do attention and write K/V
                x, kv = block(x, kv=shared, attention_padding_mask=attention_padding_mask, per_layer_input=payload,
                              length=input_ids.shape[1], attn_rows=idx)
            elif idx.numel():
                # skip: the layer processes only the selected positions; the others never reach it
                valid = None if attention_padding_mask is None else attention_padding_mask.index_select(1, idx)
                rows, kv = block(x.index_select(1, idx), kv=shared, attention_padding_mask=valid,
                                 per_layer_input=None if payload is None else payload.index_select(1, idx),
                                 positions=idx, length=input_ids.shape[1])
                x = x.index_copy(1, idx, rows)
            if layer.attn and layer.attn.kv_from is None:
                kvs[i] = kv if kv is not None else self.empty_kv(x, layer.attn)
        return self.head(self.final_norm(self.hc_head(x)))

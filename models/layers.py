"""v0id building blocks. Parameter names are stable: checkpoints store them."""
import torch
from torch import nn
from torch.nn import functional as F

from .hyper_connections import ManifoldHyperConnection
from .ple import PerLayerEmbeddingRead
from .rope import cos_sin_table, inv_freq_and_scale


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.weight


class GatedResidual(nn.Module):
    """GTrXL output gate: x + sigmoid(W x + b) * branch. ``enabled=False`` is a plain residual."""
    def __init__(self, dim, enabled=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dim)) if enabled else None
        self.bias = nn.Parameter(torch.full((dim,), -2.)) if enabled else None

    def prepare(self, x):
        return x, x

    def merge(self, branch, state):
        if self.weight is None:
            return state + branch
        gain = F.linear(state, self.weight, self.bias).sigmoid()
        return state + gain.to(branch.dtype) * branch


def residual_connection(c):
    r = c.residual
    if r.type == 'mhc':
        return ManifoldHyperConnection(c.dim, r.streams, r.sinkhorn_iters, c.norm_eps)
    return GatedResidual(c.dim, r.type == 'gate')


class SwiMGLU(nn.Module):
    """MGLU_m(x) = sum_i SiLU(x (M_i * W)) * (x ((1 - M_i) * W)): one shared W, four binary
    complementary masks (straight-through estimator), one output projection.
    https://arxiv.org/html/2506.23225v1"""
    def __init__(self, dim, hidden, masks=4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden, dim))
        self.mask_logits = nn.Parameter(torch.empty(masks, hidden, dim))
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        nn.init.normal_(self.weight, std=0.02)
        nn.init.normal_(self.mask_logits, std=0.25)

    def binary_masks(self):
        soft = self.mask_logits.sigmoid()
        hard = (self.mask_logits >= 0).to(soft.dtype)
        return hard + (soft - soft.detach())  # exactly binary forward, sigmoid surrogate backward

    def dense_weight(self, dtype):
        """W as a dense tensor; an NVFP4 QAT layer (training.qat) replaces ``weight`` by ``qat_weight``."""
        qat = getattr(self, 'qat_weight', None)
        return self.weight if qat is None else qat.dequantized(dtype)

    def forward(self, x):
        weight = self.dense_weight(x.dtype)
        full = F.linear(x, weight)
        total = torch.zeros_like(full)
        for mask in self.binary_masks():
            gate = F.linear(x, weight * mask)
            total = total + F.silu(gate) * (full - gate)
        return self.down_proj(total)


class RoutedMoE(nn.Module):
    """Sigmoid-affinity top-k routing with an aux-loss-free selection bias
    (https://arxiv.org/html/2408.15664): top-k on affinity + bias, combine with the normalized
    ORIGINAL affinities. Call update_router_bias() after optimizer.step()."""
    def __init__(self, dim, ffn):
        super().__init__()
        self.router = nn.Linear(dim, ffn.experts, bias=False)
        self.experts = nn.ModuleList([SwiMGLU(dim, ffn.hidden) for _ in range(ffn.experts)])
        self.shared_expert = SwiMGLU(dim, ffn.hidden) if ffn.shared else None
        self.top_k = ffn.top_k
        self.bias_rate = ffn.router_bias_lr
        self.register_buffer('selection_bias', torch.zeros(ffn.experts))
        self.register_buffer('assignment_counts', torch.zeros(ffn.experts, dtype=torch.long))
        self.register_buffer('last_counts', torch.zeros(ffn.experts, dtype=torch.long))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))

    def routing(self, x):
        scores = self.router(x).sigmoid()
        indices = torch.topk(scores + self.selection_bias, self.top_k, dim=-1).indices
        selected = scores.gather(-1, indices)
        return indices, selected / selected.sum(-1, keepdim=True).clamp_min(1e-9)

    def forward(self, x, valid_tokens=None):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        valid = None if valid_tokens is None else valid_tokens.reshape(-1).bool()
        if valid is not None:
            flat = flat[valid]
            if flat.numel() == 0:
                return x * 0
        indices, weights = self.routing(flat)
        if self.training:
            with torch.no_grad():
                self.assignment_counts.add_(torch.bincount(indices.reshape(-1),
                                            minlength=len(self.experts)))
        out = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token, slot = torch.where(indices == expert_id)
            if token.numel():
                out = out.index_add(0, token, expert(flat[token]) * weights[token, slot, None])
        if self.shared_expert is not None:
            out = out + self.shared_expert(flat)
        if valid is not None:
            expanded = torch.zeros(shape[0] * shape[1], shape[-1], device=x.device, dtype=x.dtype)
            out = expanded.index_copy(0, valid.nonzero().squeeze(-1), out)
        return out.reshape(shape)

    @torch.no_grad()
    def update_router_bias(self):
        if not self.training or self.assignment_counts.sum().item() == 0:
            return
        counts = self.assignment_counts.float()
        self.selection_bias.add_(self.bias_rate * (counts.mean() - counts).sign())
        self.last_counts.copy_(self.assignment_counts)
        self.assignment_counts.zero_()
        self.num_updates.add_(1)

    def stats(self):
        return {'bias': self.selection_bias.detach().cpu().tolist(),
                'pending_counts': self.assignment_counts.detach().cpu().tolist(),
                'last_counts': self.last_counts.detach().cpu().tolist(),
                'updates': int(self.num_updates.item())}


def local_causal_mask(length, window, device=None):
    positions = torch.arange(length, device=device)
    distance = positions[:, None] - positions[None, :]
    return (distance >= 0) & (distance < window)  # window includes the current token


class LocalGQA(nn.Module):
    """Grouped-query attention over a local causal window. With ``kv_from`` it owns no k/v
    projections and attends over the K/V of an earlier layer."""
    def __init__(self, dim, attn, rope, reuse_kv=False):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = attn.heads, attn.kv_heads, attn.head_dim
        self.windows, self.reuse_kv = attn.windows, reuse_kv
        self.q_proj = nn.Linear(dim, attn.heads * attn.head_dim, bias=False)
        if not reuse_kv:
            self.k_proj = nn.Linear(dim, attn.kv_heads * attn.head_dim, bias=False)
            self.v_proj = nn.Linear(dim, attn.kv_heads * attn.head_dim, bias=False)
        self.o_proj = nn.Linear(attn.heads * attn.head_dim, dim, bias=False)
        # several windows = several timescales: per head and token a softmax gate mixes them
        self.window_gate = nn.Linear(dim, attn.heads * len(self.windows)) if len(self.windows) > 1 else None
        inv_freq, self.rope_scale = inv_freq_and_scale(attn.head_dim, rope)
        self.register_buffer('inv_freq', torch.from_numpy(inv_freq))
        self._rope = rope
        self._tables = {}
        self.last_kv_ptrs = None  # integer diagnostics only

    def rope(self, x, positions, length):
        """x [B, heads, rows, hd]; positions [rows] absolute token positions (< length)."""
        key = (x.device, x.dtype)
        cached = self._tables.get(key)
        if cached is None or cached[0].shape[0] < length:
            with torch.inference_mode(False), torch.no_grad():   # the cache must outlive inference_mode
                angles = torch.arange(max(length, 64), device=x.device, dtype=torch.float32)[:, None] \
                    * self.inv_freq.float()[None, :]
                cached = self._tables[key] = ((angles.cos() * self.rope_scale).to(x.dtype),
                                              (angles.sin() * self.rope_scale).to(x.dtype))
        cos, sin = cached[0][positions], cached[1][positions]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    def forward(self, x, kv=None, attention_padding_mask=None, positions=None, length=None):
        """x [B, rows, dim]: the rows this layer processes, at absolute token `positions` (default 0..rows-1;
        `length` is the full sequence length). K/V returned as (k, v, key positions, key validity) so that a
        kv_from layer, which may process other rows, can mask by position."""
        batch, rows, _ = x.shape
        if positions is None:
            positions = torch.arange(rows, device=x.device)
        length = length or rows
        q = self.rope(self.q_proj(x).view(batch, rows, self.n_heads, self.head_dim).transpose(1, 2), positions, length)
        if self.reuse_kv:
            if kv is None:
                raise ValueError('this layer needs the K/V of its kv_from layer')
            k, v, key_pos, key_valid = kv
        else:
            if kv is not None:
                raise ValueError('only kv_from layers accept cross-layer K/V')
            k = self.rope(self.k_proj(x).view(batch, rows, self.n_kv_heads, self.head_dim).transpose(1, 2), positions, length)
            v = self.v_proj(x).view(batch, rows, self.n_kv_heads, self.head_dim).transpose(1, 2)
            key_pos, key_valid = positions, attention_padding_mask
        self.last_kv_ptrs = (k.data_ptr(), v.data_ptr())
        if attention_padding_mask is not None and attention_padding_mask.shape != (batch, rows):
            raise ValueError('attention_padding_mask must be [batch, rows], True=valid')
        keys = k.shape[2]
        if keys == 0:                      # nothing to attend to: the attention contributes zero
            return self.o_proj(torch.zeros_like(q).transpose(1, 2).contiguous().view(batch, rows, -1)), (k, v, key_pos, key_valid)
        repeats = self.n_heads // self.n_kv_heads
        expanded_k, expanded_v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        branches = []
        distance = positions[:, None] - key_pos[None, :]
        for window in self.windows:
            allowed = ((distance >= 0) & (distance < window))[None, None]
            if key_valid is not None:
                allowed = allowed & key_valid[:, None, None, :].bool()
            has_keys = allowed.any(-1, keepdim=True)          # rows without any visible key attend to nothing
            allowed = allowed | (~has_keys & (torch.arange(keys, device=x.device) == 0))
            branch = F.scaled_dot_product_attention(q, expanded_k, expanded_v, attn_mask=allowed, dropout_p=0.0)
            branches.append(branch * has_keys.to(branch.dtype))
        attended = branches[0]
        if self.window_gate is not None:
            gate = self.window_gate(x).view(batch, rows, self.n_heads, len(self.windows)).softmax(-1)
            attended = sum(gate[..., i].transpose(1, 2).unsqueeze(-1) * b for i, b in enumerate(branches))
        return self.o_proj(attended.transpose(1, 2).contiguous().view(batch, rows, -1)), (k, v, key_pos, key_valid)


def make_ffn(c, ffn):
    return RoutedMoE(c.dim, ffn) if ffn.kind == 'moe' else SwiMGLU(c.dim, ffn.hidden)


class AttnLayer(nn.Module):
    def __init__(self, c, layer, with_ple):
        super().__init__()
        self.attn_norm = RMSNorm(c.dim, c.norm_eps)
        self.attn = LocalGQA(c.dim, layer.attn, c.rope, reuse_kv=layer.attn.kv_from is not None)
        self.ffn_norm = RMSNorm(c.dim, c.norm_eps)
        self.ffn = make_ffn(c, layer.ffn)
        self.attn_residual = residual_connection(c)
        self.ffn_residual = residual_connection(c)
        self.ple_read = PerLayerEmbeddingRead(c.dim, c.ple_dim, c.norm_eps) if with_ple else None

    def forward(self, x, kv=None, attention_padding_mask=None, per_layer_input=None, positions=None, length=None,
                attn_rows=None):
        """attn_rows: indices of the tokens that do attention (keep.mode 'attn'); the others skip that sublayer
        and still run the FFN. Otherwise attention covers every row of x (at `positions`, if given)."""
        if attn_rows is None:
            layer_input, state = self.attn_residual.prepare(x)
            out, kv = self.attn(self.attn_norm(layer_input), kv, attention_padding_mask, positions, length)
            x = self.attn_residual.merge(out, state)
        elif attn_rows.numel() == 0:
            kv = None                       # no selected token in this sequence: the attention sublayer is skipped
        else:
            valid = None if attention_padding_mask is None else attention_padding_mask.index_select(1, attn_rows)
            selected = x.index_select(1, attn_rows)
            layer_input, state = self.attn_residual.prepare(selected)
            out, kv = self.attn(self.attn_norm(layer_input), kv, valid, attn_rows, length)
            x = x.index_copy(1, attn_rows, self.attn_residual.merge(out, state))
        layer_input, state = self.ffn_residual.prepare(x)
        normed = self.ffn_norm(layer_input)
        ffn_out = (self.ffn(normed, valid_tokens=attention_padding_mask)
                   if isinstance(self.ffn, RoutedMoE) else self.ffn(normed))
        x = self.ffn_residual.merge(ffn_out, state)
        if self.ple_read is not None:
            x = x + self.ple_read(x, per_layer_input)
        return x, kv


class RecurrentLayer(nn.Module):
    """Attention-free: one SwiMGLU (or MoE) with shared weights applied ``loops`` times."""
    def __init__(self, c, layer, with_ple):
        super().__init__()
        self.norm = RMSNorm(c.dim, c.norm_eps)
        self.ffn = make_ffn(c, layer.ffn)
        self.loops = layer.loops
        self.residual = residual_connection(c)
        self.ple_read = PerLayerEmbeddingRead(c.dim, c.ple_dim, c.norm_eps) if with_ple else None

    def forward(self, x, kv=None, attention_padding_mask=None, per_layer_input=None, positions=None, length=None):
        for _ in range(self.loops):
            layer_input, state = self.residual.prepare(x)
            normed = self.norm(layer_input)
            out = (self.ffn(normed, valid_tokens=attention_padding_mask)
                   if isinstance(self.ffn, RoutedMoE) else self.ffn(normed))
            x = self.residual.merge(out, state)
            if self.ple_read is not None:
                x = x + self.ple_read(x, per_layer_input)
        return x, None

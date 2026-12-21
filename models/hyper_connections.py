"""FP32 PyTorch reference mHC, following DeepSeek arXiv:2512.24880, Eqs. 3/7/8.

Residual tensors are [..., streams, dim]. Mixing matrices index [input, output],
matching DeepSeek TileKernels' mhc_post_ref; they are transposed for matmul.
No fused kernels, shifted pre-mixing, quantization or distributed execution.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def normalized_flatten(x, eps):
    flat = x.float().flatten(-2)
    return flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)


def sinkhorn(logits, iterations=20, eps=1e-6):
    """DeepSeek's stabilized positive row/column normalization, approximately DS."""
    if iterations < 1 or logits.shape[-2] != logits.shape[-1]:
        raise ValueError('Sinkhorn requires a square matrix and positive iteration count')
    matrix = logits.float().softmax(-1) + eps
    matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    return matrix


class ManifoldHyperConnection(nn.Module):
    def __init__(self, dim, streams=4, iterations=20, eps=1e-6):
        super().__init__()
        if dim < 1 or streams < 2 or iterations < 1 or eps <= 0:
            raise ValueError('Invalid mHC dimensions, iterations or epsilon')
        self.dim, self.streams = dim, streams
        self.iterations, self.eps = iterations, eps
        width = streams * dim
        self.weight = nn.Parameter(torch.empty(streams * (streams + 2), width))
        self.alpha = nn.Parameter(torch.full((3,), .01))
        self.bias = nn.Parameter(torch.zeros(streams * (streams + 2)))
        nn.init.normal_(self.weight, std=1 / math.sqrt(width))
        with torch.no_grad():
            # DeepInfer's pre/post/res initialization values: 3 / 0 / 3.
            self.bias[:streams].fill_(3.)
            self.bias[2 * streams:].view(streams, streams).copy_(3 * torch.eye(streams))

    def mappings(self, x):
        if x.shape[-2:] != (self.streams, self.dim):
            raise ValueError('mHC input must end in [streams, dim]')
        with torch.autocast(device_type=x.device.type, enabled=False):
            dynamic = F.linear(normalized_flatten(x, self.eps), self.weight.float())
            n = self.streams
            pre = (self.alpha[0].float() * dynamic[..., :n] + self.bias[:n].float()).sigmoid()
            post = 2 * (self.alpha[1].float() * dynamic[..., n:2*n]
                        + self.bias[n:2*n].float()).sigmoid()
            residual = (self.alpha[2].float() * dynamic[..., 2*n:]
                        + self.bias[2*n:].float()).unflatten(-1, (n, n))
            residual = sinkhorn(residual, self.iterations)
        return pre, post, residual

    def prepare(self, x):
        pre, post, residual = self.mappings(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            layer_input = (pre.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)
        return layer_input, (x, post, residual)

    def merge(self, branch, state):
        return self(state, branch)

    def forward(self, state, branch):
        x, post, residual = state
        with torch.autocast(device_type=x.device.type, enabled=False):
            mixed = residual.transpose(-1, -2) @ x.float()
            update = post.unsqueeze(-1) * branch.float().unsqueeze(-2)
            return (mixed + update).to(x.dtype)


class HyperConnectionHead(nn.Module):
    """DeepSeek-style dynamic sigmoid readout, before the existing final RMSNorm."""
    def __init__(self, dim, streams=4, eps=1e-6):
        super().__init__()
        self.dim, self.streams, self.eps = dim, streams, eps
        self.weight = nn.Parameter(torch.empty(streams, streams * dim))
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.bias = nn.Parameter(torch.full((streams,), 3.))
        nn.init.normal_(self.weight, std=1 / math.sqrt(streams * dim))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(normalized_flatten(x, self.eps), self.weight.float())
            pre = (self.alpha.float() * logits + self.bias.float()).sigmoid()
            return (pre.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)

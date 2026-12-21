"""RoPE frequencies: plain, or YaRN (Peng et al., arXiv:2309.00071).

YaRN blends, per frequency, the original (extrapolated) and the position-interpolated
(1/factor) frequency with a linear ramp over rotation counts between ``beta_slow`` and
``beta_fast`` within ``original_max_len``, and multiplies cos/sin by
``attention_factor`` (default ``0.1 ln(factor) + 1``). Same equations as
transformers' ``_compute_yarn_parameters``. Frequencies are rotated in interleaved pairs.
"""
import math

import numpy as np


def _correction_dim(rotations, dim, theta, max_len):
    return dim * math.log(max_len / (rotations * 2 * math.pi)) / (2 * math.log(theta))


def inv_freq_and_scale(head_dim, rope):
    """-> (float32 inv_freq [head_dim/2], cos/sin multiplier)."""
    exponent = np.arange(0, head_dim, 2, dtype=np.float64) / head_dim
    extrapolated = 1.0 / rope.theta ** exponent
    if rope.type == 'default':
        return extrapolated.astype(np.float32), 1.0
    interpolated = extrapolated / rope.factor
    low = max(math.floor(_correction_dim(rope.beta_fast, head_dim, rope.theta, rope.original_max_len)), 0)
    high = min(math.ceil(_correction_dim(rope.beta_slow, head_dim, rope.theta, rope.original_max_len)),
               head_dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(head_dim // 2, dtype=np.float64) - low) / (high - low), 0, 1)
    keep_original = 1 - ramp
    inv_freq = interpolated * (1 - keep_original) + extrapolated * keep_original
    scale = rope.attention_factor
    if scale is None:
        scale = 0.1 * math.log(rope.factor) + 1.0 if rope.factor > 1 else 1.0
    return inv_freq.astype(np.float32), float(scale)


def cos_sin_table(head_dim, rope, length):
    """float32 [length, head_dim/2] cos and sin, attention factor applied."""
    inv_freq, scale = inv_freq_and_scale(head_dim, rope)
    angles = np.outer(np.arange(length, dtype=np.float32), inv_freq)
    return (np.cos(angles) * np.float32(scale)).astype(np.float32), \
           (np.sin(angles) * np.float32(scale)).astype(np.float32)

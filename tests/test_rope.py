import math

import numpy as np

from models.config import RopeConfig
from models.rope import cos_sin_table, inv_freq_and_scale


def test_default_rope_is_the_geometric_series():
    freq, scale = inv_freq_and_scale(8, RopeConfig(theta=100.))
    assert scale == 1.0
    np.testing.assert_allclose(freq, 100. ** (-np.arange(0, 8, 2) / 8), rtol=1e-6)


def test_yarn_without_extension_is_plain_rope():
    freq, scale = inv_freq_and_scale(64, RopeConfig(type='yarn', factor=1.0, original_max_len=2048))
    np.testing.assert_array_equal(freq, inv_freq_and_scale(64, RopeConfig())[0])
    assert scale == 1.0


def test_yarn_interpolates_slow_dimensions_only():
    rope = RopeConfig(type='yarn', factor=4.0, original_max_len=512)
    plain, _ = inv_freq_and_scale(64, RopeConfig())
    freq, scale = inv_freq_and_scale(64, rope)
    assert freq[0] == plain[0]                                   # fastest rotation: untouched
    np.testing.assert_allclose(freq[-1], plain[-1] / 4, rtol=1e-6)  # slowest: position-interpolated
    ratio = freq / plain
    assert np.all(np.diff(ratio) <= 1e-7) and 1 / 4 - 1e-6 <= ratio.min() and ratio.max() <= 1
    assert math.isclose(scale, 0.1 * math.log(4) + 1)
    assert inv_freq_and_scale(64, RopeConfig(type='yarn', factor=4.0, original_max_len=512, attention_factor=1.3))[1] == 1.3

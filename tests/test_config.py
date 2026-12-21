import pytest

from models import config_from_dict, config_to_dict, load_config
from .conftest import ROOT, small_config


def raw(**patch):
    base = config_to_dict(small_config())
    base.update(patch)
    return base


def test_default_yaml_loads_and_round_trips():
    cfg = load_config(ROOT / 'models/configs/v0id-33m.yaml')
    assert [l.type for l in cfg.layers] == ['block', 'block', 'block', 'recurrent']
    assert cfg.layers[2].attn.kv_from == 1 and cfg.layers[3].loops == 2
    assert cfg.ple_layers == [0, 1, 2, 3]
    assert config_from_dict(config_to_dict(cfg)) == cfg


@pytest.mark.parametrize('mutate, message', [
    (lambda d: d['layers'][0]['attn'].update(kv_from=0), 'earlier layer'),
    (lambda d: d['layers'][1]['attn'].update(kv_from=1), 'earlier layer'),
    (lambda d: d['layers'][1]['attn'].update(kv_heads=2), 'must match layer'),
    (lambda d: d['layers'][0]['ffn'].update(top_k=9), 'top_k'),
    (lambda d: d['layers'][2].update(attn=dict(heads=2, kv_heads=1, head_dim=32, window=8)), 'no attention'),
    (lambda d: d['layers'][1]['attn'].update(head_dim=16), 'head_dim'),
    (lambda d: d['layers'][0]['attn'].update(kv_heads=3), 'divide'),
    (lambda d: d['layers'][0].update(loops=3), 'loops'),
    (lambda d: d['residual'].update(streams=1), 'streams'),
    (lambda d: d['rope'].update(type='ntk'), 'rope.type'),
    (lambda d: d['layers'][0]['ffn'].update(kind='dense'), 'ffn.kind'),
])
def test_invalid_configs_are_rejected(mutate, message):
    data = raw()
    mutate(data)
    with pytest.raises(ValueError, match=message):
        config_from_dict(data)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match='unknown keys'):
        config_from_dict(raw(heads=4))


def test_context_length_and_yarn_original_length():
    cfg = small_config()
    assert cfg.context_len == 64 and cfg.rope.original_max_len == 32     # context_len / factor
    cfg = small_config(context_len=96, rope={'type': 'yarn', 'factor': 3.0})
    assert cfg.rope.original_max_len == 32
    assert small_config(rope={'type': 'yarn', 'factor': 2.0, 'original_max_len': 40}).rope.original_max_len == 40
    with pytest.raises(ValueError, match='context_len'):
        small_config(context_len=0)


def test_window_is_a_size_or_a_list_of_timescales():
    cfg = small_config()
    assert cfg.layers[0].attn.windows == [4, 16] and cfg.layers[1].attn.windows == [8]
    assert cfg.max_window == 16
    for bad in ([], [8, 8], [4, 0]):
        data = raw()
        data['layers'][0]['attn']['window'] = bad
        with pytest.raises(ValueError, match='window'):
            config_from_dict(data)


def test_keep_schedule_is_validated():
    data = raw()
    data['layers'][0]['keep'] = {'every': 3, 'offset': 2}
    assert config_from_dict(data).schedule(0) == (3, 2) and config_from_dict(data).schedule(1) == (1, 0)
    for keep in ({'every': 0}, {'every': 3, 'offset': 3}, {'every': 2, 'offset': -1}):
        data['layers'][0]['keep'] = keep
        with pytest.raises(ValueError, match='keep'):
            config_from_dict(data)

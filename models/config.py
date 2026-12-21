"""v0id model configuration: a YAML file describing the stem and a list of layers.

``load_config`` accepts a path, a YAML string or a dict. ``config_to_dict`` returns the
fully-resolved JSON-serializable form that is stored in checkpoints and in .srs bundles
(``config.json``), so the runtime never needs the YAML file.
"""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional, Union

import yaml


@dataclass
class RopeConfig:
    type: str = 'default'            # default | yarn
    theta: float = 10000.0
    factor: float = 1.0              # yarn: context extension factor
    original_max_len: Optional[int] = None   # yarn: length the model is trained at; null = context_len / factor
    beta_fast: float = 32.0          # yarn ramp: dims rotating faster than this are not interpolated
    beta_slow: float = 1.0           # yarn ramp: dims rotating slower than this are fully interpolated
    attention_factor: Optional[float] = None   # yarn: cos/sin multiplier; default 0.1 ln(factor) + 1


@dataclass
class ResidualConfig:
    type: str = 'mhc'                # mhc | gate | plain
    streams: int = 4                 # mhc only
    sinkhorn_iters: int = 20         # mhc only


@dataclass
class AttnConfig:
    kind: str = 'gqa'
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 64
    window: Union[int, List[int]] = 2048   # local causal window(s), current token included; a list
    #                                  gives one attention per window, mixed per head by a learned gate
    kv_from: Optional[int] = None    # reuse K/V of this earlier layer (0-based); no k/v projections


    @property
    def windows(self):
        return [self.window] if isinstance(self.window, int) else list(self.window)


@dataclass
class FfnConfig:
    kind: str = 'swimglu'            # swimglu | moe
    hidden: int = 256
    experts: int = 16                # moe
    top_k: int = 4                   # moe
    shared: bool = False             # moe: add one always-on expert
    router_bias_lr: float = 0.001    # moe: aux-loss-free balancing step


@dataclass
class KeepConfig:
    every: int = 1                   # selected tokens: positions p with p % every == offset
    offset: int = 0                  # stagger layers by giving them different offsets
    mode: str = 'skip'               # skip: unselected tokens bypass the whole layer (no compute, no KV write)
    #                                  attn: every token runs the FFN, only selected tokens do attention and write KV


@dataclass
class LayerConfig:
    type: str = 'block'              # block (attention + ffn) | recurrent (ffn applied `loops` times)
    attn: Optional[AttnConfig] = None
    ffn: FfnConfig = field(default_factory=FfnConfig)
    loops: int = 1                   # recurrent
    ple: bool = True                 # read the per-layer embedding after this layer
    keep: Optional[KeepConfig] = None  # which token positions this layer processes; null = all


@dataclass
class ModelConfig:
    arch: str = 'v0id'
    name: str = 'v0id'
    vocab_size: int = 16384
    dim: int = 256
    embedding_dim: int = 64          # factorized input table; the output head is tied to it
    norm_eps: float = 1e-6
    context_len: int = 2048          # positions the model is meant to handle (KV capacity, yarn default)
    ple_dim: Optional[int] = 256     # per-layer embedding width; null disables PLE
    rope: RopeConfig = field(default_factory=RopeConfig)
    residual: ResidualConfig = field(default_factory=ResidualConfig)
    layers: List[LayerConfig] = field(default_factory=list)

    @property
    def ple_layers(self):
        return [i for i, layer in enumerate(self.layers) if layer.ple and self.ple_dim]

    def schedule(self, i):
        """(every, offset) of layer i: positions p with p % every == offset are the selected tokens."""
        keep = self.layers[i].keep
        return (keep.every, keep.offset) if keep else (1, 0)

    def keep_mode(self, i):
        keep = self.layers[i].keep
        return keep.mode if keep and keep.every > 1 else None

    @property
    def head_dim(self):
        return next(layer.attn.head_dim for layer in self.layers if layer.attn)

    @property
    def max_window(self):
        return max((w for layer in self.layers if layer.attn for w in layer.attn.windows), default=0)


def _build(cls, data, where):
    if isinstance(data, cls):
        return data
    data = {} if data is None else dict(data)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'{where}: unknown keys {sorted(unknown)}; allowed: {sorted(known)}')
    return cls(**data)


def _layer(data, index):
    where = f'layers[{index}]'
    data = dict(data)
    kind = data.get('type', 'block')
    if kind not in ('block', 'recurrent'):
        raise ValueError(f'{where}: type must be block or recurrent, got {kind!r}')
    if kind == 'recurrent' and data.get('attn') is not None:
        raise ValueError(f'{where}: a recurrent layer has no attention')
    attn = data.pop('attn', None)
    ffn = data.pop('ffn', None)
    keep = data.pop('keep', None)
    layer = _build(LayerConfig, data, where)
    layer.attn = None if attn is None else _build(AttnConfig, attn, where + '.attn')
    layer.ffn = _build(FfnConfig, ffn, where + '.ffn')
    layer.keep = None if keep is None else _build(KeepConfig, keep, where + '.keep')
    return layer


def config_from_dict(data):
    data = dict(data)
    layers = data.pop('layers', None)
    if not layers:
        raise ValueError('config needs a non-empty layers list')
    rope = _build(RopeConfig, data.pop('rope', None), 'rope')
    residual = _build(ResidualConfig, data.pop('residual', None), 'residual')
    cfg = _build(ModelConfig, data, 'config')
    cfg.rope, cfg.residual = rope, residual
    cfg.layers = [_layer(layer, i) for i, layer in enumerate(layers)]
    if cfg.rope.type == 'yarn' and cfg.rope.original_max_len is None and isinstance(cfg.context_len, int):
        cfg.rope.original_max_len = max(1, int(cfg.context_len / cfg.rope.factor))
    validate(cfg)
    return cfg


def config_to_dict(cfg):
    return asdict(cfg)


def _read(source):
    if isinstance(source, ModelConfig):
        return config_to_dict(source)
    if isinstance(source, dict):
        return dict(source)
    text = Path(source).read_text(encoding='utf-8') if Path(str(source)).suffix in (
        '.yaml', '.yml', '.json') and Path(source).exists() else str(source)
    return yaml.safe_load(text)


def load_config(source, **overrides):
    """source: path to .yaml/.json, YAML text, dict or ModelConfig. Top-level overrides win.
    The optional `train:` section is not part of the model: see train_section()."""
    data = _read(source)
    data.pop('train', None)
    data.update(overrides)
    return config_from_dict(data)


def train_section(source):
    """The `train:` section of a model YAML (batch size, learning rate, steps...): defaults for train.py, which command-line flags override."""
    data = _read(source)
    section = data.get('train') or {}
    if not isinstance(section, dict):
        raise ValueError('train: must be a mapping')
    return dict(section)


def _positive(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')


def validate(c):
    if c.arch != 'v0id':
        raise ValueError(f'unknown arch {c.arch!r}; this code implements v0id')
    for name in ('vocab_size', 'dim', 'embedding_dim', 'context_len'):
        _positive(getattr(c, name), name)
    if c.embedding_dim > c.dim:
        raise ValueError('embedding_dim must not exceed dim')
    if c.norm_eps <= 0:
        raise ValueError('norm_eps must be positive')
    if c.ple_dim is not None:
        _positive(c.ple_dim, 'ple_dim')
    r = c.rope
    if r.type not in ('default', 'yarn'):
        raise ValueError(f'rope.type must be default or yarn, got {r.type!r}')
    if r.theta <= 0 or r.factor < 1 or (r.original_max_len is not None and r.original_max_len < 1):
        raise ValueError('rope needs theta > 0, factor >= 1 and original_max_len >= 1')
    if r.type == 'yarn' and not r.beta_fast > r.beta_slow > 0:
        raise ValueError('yarn needs beta_fast > beta_slow > 0')
    res = c.residual
    if res.type not in ('mhc', 'gate', 'plain'):
        raise ValueError(f'residual.type must be mhc, gate or plain, got {res.type!r}')
    if res.type == 'mhc':
        _positive(res.sinkhorn_iters, 'residual.sinkhorn_iters')
        if res.streams < 2:
            raise ValueError('mhc needs residual.streams >= 2')
    owners, head_dims = set(), set()
    for i, layer in enumerate(c.layers):
        where = f'layers[{i}]'
        f = layer.ffn
        if f.kind not in ('swimglu', 'moe'):
            raise ValueError(f'{where}.ffn.kind must be swimglu or moe, got {f.kind!r}')
        _positive(f.hidden, where + '.ffn.hidden')
        if f.kind == 'moe':
            _positive(f.experts, where + '.ffn.experts')
            if not 1 <= f.top_k <= f.experts:
                raise ValueError(f'{where}.ffn.top_k must be in [1, experts]')
            if f.router_bias_lr < 0:
                raise ValueError(f'{where}.ffn.router_bias_lr must be >= 0')
        if layer.keep is not None:
            _positive(layer.keep.every, where + '.keep.every')
            if not isinstance(layer.keep.offset, int) or not 0 <= layer.keep.offset < layer.keep.every:
                raise ValueError(f'{where}.keep.offset must be in [0, every)')
            if layer.keep.mode not in ('skip', 'attn'):
                raise ValueError(f"{where}.keep.mode must be 'skip' or 'attn'")
            if layer.keep.mode == 'attn' and layer.type != 'block':
                raise ValueError(f"{where}: keep.mode 'attn' needs attention, so a block layer")
        if layer.type == 'recurrent':
            _positive(layer.loops, where + '.loops')
        elif layer.loops != 1:
            raise ValueError(f'{where}: loops only applies to recurrent layers')
        if layer.type == 'block':
            a = layer.attn
            if a is None:
                raise ValueError(f'{where}: a block layer needs attn')
            if a.kind != 'gqa':
                raise ValueError(f'{where}.attn.kind must be gqa, got {a.kind!r}')
            for name in ('heads', 'kv_heads', 'head_dim'):
                _positive(getattr(a, name), f'{where}.attn.{name}')
            if not a.windows or len(set(a.windows)) != len(a.windows):
                raise ValueError(f'{where}.attn.window must be one size or a list of distinct sizes')
            for w in a.windows:
                _positive(w, f'{where}.attn.window')
            if a.heads % a.kv_heads or a.head_dim % 2:
                raise ValueError(f'{where}.attn: kv_heads must divide heads and head_dim must be even')
            head_dims.add(a.head_dim)
            if a.kv_from is None:
                owners.add(i)
            else:
                src = a.kv_from
                if src not in owners:
                    raise ValueError(f'{where}.attn.kv_from={src} must name an earlier layer with its own K/V')
                s = c.layers[src].attn
                if (s.kv_heads, s.head_dim) != (a.kv_heads, a.head_dim):
                    raise ValueError(f'{where}.attn: kv_heads and head_dim must match layer {src}')
    if len(head_dims) > 1:
        raise ValueError('all attention layers must share one head_dim (one RoPE table)')

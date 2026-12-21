"""Model registry. ``build_model`` takes a config path, dict or ModelConfig.
Torch is imported lazily so the config and RoPE helpers work in torch-free runtimes."""
from .config import ModelConfig, config_from_dict, config_to_dict, load_config


def build_model(source, **overrides):
    from .v0id import V0ID
    return V0ID(load_config(source, **overrides))


def __getattr__(name):
    if name == 'V0ID':
        from .v0id import V0ID
        return V0ID
    raise AttributeError(name)

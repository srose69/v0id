"""NVFP4 quantization-aware training with mlops.optim (QATLinear + AdamWQAT).

Eligible layers are bias-free ``nn.Linear`` with ``in_features % 64 == 0`` and the SwiMGLU
shared weight (whose masks are applied to its dequantized values). Router, embeddings,
tied head, norms, mHC parameters and mask logits stay dense.
"""
from torch import nn

DEFAULT_EXCLUDE = ('router', 'head', 'embedding.')


def convert_to_qat(model, device, scale_dtype=None, act='exact', exclude=DEFAULT_EXCLUDE):
    from mlops.optim import QATLinear
    from models.layers import SwiMGLU
    converted = []
    for name, module in list(model.named_modules()):
        if isinstance(module, SwiMGLU):
            module.qat_weight = QATLinear(module.weight.shape[1], module.weight.shape[0],
                                          weight=module.weight.data, scale_dtype=scale_dtype,
                                          act=act, device=device)
            del module.weight
            converted.append(f'{name}.weight')
        for child_name, child in list(module.named_children()):
            full = f'{name}.{child_name}' if name else child_name
            if (type(child) is nn.Linear and child.bias is None and child.in_features % 64 == 0
                    and not any(part in full for part in exclude)):
                setattr(module, child_name, QATLinear(child.in_features, child.out_features,
                                                      weight=child.weight.data, scale_dtype=scale_dtype,
                                                      act=act, device=device))
                converted.append(full)
    return converted

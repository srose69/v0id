#!/usr/bin/env python3
"""Pack a checkpoint into an inference-only .srs bundle for chat.py.

  python pack.py runs/sft-.../best.pt                       # -> best.srs, fp32 (NVFP4 stays NVFP4)
  python pack.py best.pt -o model.srs --dtype fp16
  python pack.py best.pt --dtype nvfp4                       # post-training NVFP4 (needs CUDA)
  python pack.py qat.pt --half-dense                         # NVFP4 weights + fp16 PLE table

An .srs file is a stored zip: config.json (resolved model config, the runtime builds its
kernels from it), meta.json, model.pt (weights only, readable with torch.load) and
tokenizer.json. SwiMGLU masks are stored as 1 bit per weight; NVFP4 weights as packed
codes + block scales + amax (the runtime computes on them directly, same arithmetic as nvfp4effma).
"""
import argparse
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import torch
from tokenizers import Tokenizer

from models import build_model, config_to_dict, load_config
from models.rope import inv_freq_and_scale

SRS_FORMAT = 'srs-v3'
DROPPED = ('assignment_counts', 'last_counts', 'num_updates', 'qat_state', 'nvfp4_format')
STAY_FP32 = ('router', 'residual', 'hc_head', 'selection_bias', 'norm', 'alpha', 'bias')
QUANTIZABLE = re.compile(r'(\.(q_proj|k_proj|v_proj|o_proj|down_proj|gate|out_proj)\.weight'
                         r'|\.experts\.\d+\.weight|\.shared_expert\.weight|\.ffn\.weight'
                         r'|^ple\.embedding_proj\.weight|^embedding_proj\.weight)$')


def qat_logical_name(prefix):
    """Module prefix of a QATLinear buffer -> the weight name the dense model uses."""
    return (prefix[:-len('.qat_weight')] if prefix.endswith('.qat_weight') else prefix) + '.weight'


def quantized_tensor(data, scales, amax, ue5m3, scale_max, cols):
    rows = data.shape[0]
    blocks = cols // 16
    return {'q4': data.reshape(rows, -1)[:, :cols // 2].contiguous(),
            'q4_scales': scales.reshape(-1, scales.shape[-1])[:rows, :blocks].contiguous(),
            'q4_amax': amax.reshape(-1).float().contiguous(),
            'q4_fmt': torch.tensor([int(ue5m3), int(scale_max)], dtype=torch.int32)}


def pack_state(state, dtype, config, half_dense=False):
    packed, rows = {}, {}
    for name, tensor in state.items():
        prefix, _, leaf = name.rpartition('.')
        if leaf in DROPPED or leaf == 'inv_freq':
            continue
        if leaf == 'nvfp4_data':
            fmt = state[f'{prefix}.nvfp4_format'].tolist()
            data = tensor.cpu()
            scales = state[f'{prefix}.nvfp4_scales'].cpu()
            amax = state[f'{prefix}.nvfp4_amax'].cpu().view(torch.float32)
            parts = quantized_tensor(data, scales, amax, fmt[0], fmt[1], data.shape[1] * 2)
            rows[qat_logical_name(prefix)] = parts
            continue
        if leaf in ('nvfp4_scales', 'nvfp4_amax'):
            continue
        tensor = tensor.detach().cpu().contiguous()
        if leaf == 'mask_logits':   # 1 bit per weight: bit k % 8 of byte k // 8, [mask, row, K / 8]
            bits = np.packbits((tensor >= 0).numpy(), axis=-1, bitorder='little')
            packed[f'{prefix}.bits'] = torch.from_numpy(bits)
        else:
            packed[name] = tensor.clone()
    tied = packed.get('head.decoder.weight')
    if tied is not None and torch.equal(tied, packed['embedding.weight']):
        del packed['head.decoder.weight']  # tied to the input embedding

    if dtype == 'nvfp4':
        import nvfp4effma
        for name in [n for n in packed if QUANTIZABLE.search(n) and packed[n].ndim == 2
                     and packed[n].shape[1] % 64 == 0]:
            q = nvfp4effma.quantize(packed.pop(name).float().cuda())
            ue = q.ue5m3
            scale_max = q.scale_max or (114688 if ue else 448)
            rows[name] = quantized_tensor(q.data.cpu(), q.scales.view(torch.uint8).cpu(), q.global_scale.cpu(),
                                          ue, scale_max, q.cols)
    for name, parts in rows.items():
        if dtype in ('fp32', 'fp16'):  # explicit dense request for an NVFP4 checkpoint
            from dynamik.bundle import dequantize_nvfp4
            packed[name] = torch.from_numpy(dequantize_nvfp4(
                parts['q4'].numpy(), parts['q4_scales'].numpy(), parts['q4_amax'].numpy(),
                parts['q4_fmt'].tolist(), parts['q4'].shape[1] * 2))
        else:
            for suffix, tensor in parts.items():
                packed[name[:-len('weight')] + suffix] = tensor
    if dtype == 'fp16' or half_dense:
        for name, tensor in packed.items():
            if (tensor.dtype == torch.float32 and tensor.numel() >= 4096
                    and not any(part in name for part in STAY_FP32)):
                packed[name] = tensor.half()
    return packed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('-o', '--output', type=Path, help='default: CHECKPOINT with .srs suffix')
    parser.add_argument('--dtype', choices=('auto', 'fp32', 'fp16', 'nvfp4'), default='auto',
                        help='auto: NVFP4 for QAT checkpoints, fp32 otherwise')
    parser.add_argument('--half-dense', action='store_true',
                        help='also store the large dense tensors (PLE table, ...) as fp16 next to NVFP4 weights')
    parser.add_argument('--tokenizer', type=Path, help='override the tokenizer embedded in the checkpoint')
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_suffix('.srs')
    if output.exists():
        parser.error(f'refusing to overwrite {output}')

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    fmt = checkpoint.get('format')
    if fmt != 'v0id-ckpt-v1':
        parser.error(f'not a v0id checkpoint (format {fmt!r})')
    config = load_config(checkpoint['config'])
    state = checkpoint['state']
    is_qat = any(k.endswith('nvfp4_data') for k in state)
    dtype = args.dtype if args.dtype != 'auto' else ('nvfp4' if is_qat else 'fp32')
    tokenizer_json = args.tokenizer.read_text(encoding='utf-8') if args.tokenizer else checkpoint['tokenizer_json']
    if Tokenizer.from_str(tokenizer_json).get_vocab_size() != config.vocab_size:
        parser.error('tokenizer vocabulary does not match the model')
    if not is_qat:
        build_model(config).load_state_dict(state, strict=True)  # the weights fit the declared config
    expected = inv_freq_and_scale(config.head_dim, config.rope)[0] if config.max_window else None
    for name, tensor in state.items():
        if name.endswith('attn.inv_freq') and not np.allclose(tensor.numpy(), expected, rtol=1e-5):
            parser.error(f'{name} does not match the RoPE configuration')

    meta = {'format': SRS_FORMAT, 'name': config.name, 'source_format': fmt, 'stage': checkpoint.get('stage'),
            'step': checkpoint.get('step'), 'best_nll': checkpoint.get('best_nll', checkpoint.get('best_validation_nll')),
            'dtype': dtype, 'context_cap': checkpoint.get('context_cap'), 'reply_cap': checkpoint.get('reply_cap')}
    temporary = output.with_suffix('.pt.tmp')
    torch.save({'format': SRS_FORMAT, 'state': pack_state(state, dtype, config, args.half_dense)}, temporary)
    bundle_tmp = output.with_suffix('.srs.tmp')
    with zipfile.ZipFile(bundle_tmp, 'w', zipfile.ZIP_STORED) as bundle:
        bundle.writestr('meta.json', json.dumps(meta, indent=1))
        bundle.writestr('config.json', json.dumps(config_to_dict(config), indent=1))
        bundle.write(temporary, 'model.pt')
        bundle.writestr('tokenizer.json', tokenizer_json)
    temporary.unlink()
    bundle_tmp.rename(output)
    print(f'{output}: {output.stat().st_size / 2**20:.1f} MiB | {config.name} | {dtype} | '
          f'stage={meta["stage"]} step={meta["step"]}')


if __name__ == '__main__':
    main()

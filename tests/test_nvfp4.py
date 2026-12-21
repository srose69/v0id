"""NVFP4: the CPU decoder is bit-exact with nvfp4effma, and QAT-trained models pack losslessly.
Needs CUDA, mlops-optimizers and nvfp4effma (device: V0ID_TEST_DEVICE, default cuda)."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import dynamik
import pack
from dynamik.bundle import load_bundle, tensor
from models import config_from_dict
from models import build_model, config_to_dict
from .conftest import CUDA, ROOT, small_config

pytestmark = pytest.mark.skipif(not CUDA, reason='needs CUDA')
DEVICE = torch.device(os.environ.get('V0ID_TEST_DEVICE', 'cuda'))


def numpy_state(packed):
    return {k: v.numpy() for k, v in packed.items()}


@pytest.mark.parametrize('scale_dtype', ['ue5m3', 'e4m3'])
def test_decoder_equals_the_library(scale_dtype):
    from mlops.optim import QATLinear
    torch.manual_seed(0)
    layer = QATLinear(128, 48, init_std=.05, scale_dtype=scale_dtype, device=DEVICE)
    packed = pack.pack_state({f'x.{k}': v for k, v in layer.state_dict().items()}, 'nvfp4', None)
    assert set(packed) == {'x.q4', 'x.q4_scales', 'x.q4_amax', 'x.q4_fmt'}
    reference = layer.dequantized(torch.float32).detach().cpu().numpy()
    np.testing.assert_array_equal(tensor(numpy_state(packed), 'x.weight'), reference)


def qat_model(vocab_size, steps=3):
    from mlops.optim import AdamWQAT, AdamW, split_params
    from training.qat import convert_to_qat
    torch.manual_seed(0)
    model = build_model(small_config(vocab_size=vocab_size, dim=64, embedding_dim=64, ple_dim=64)).to(DEVICE)
    converted = convert_to_qat(model, DEVICE)
    dense, qat = split_params(model)
    optimizers = [AdamW(dense, lr=1e-3), AdamWQAT(qat, lr=1e-3)]
    for _ in range(steps):
        loss = model(torch.randint(7, vocab_size, (4, 16), device=DEVICE)).logsumexp(-1).mean()
        loss.backward()
        for o in optimizers:
            o.step()
            o.zero_grad()
        model.update_router_bias()
    return model.eval(), converted


def checkpoint_of(model, tokenizer, stage='pt'):
    return {'format': 'v0id-ckpt-v1', 'stage': stage, 'config': config_to_dict(model.config),
            'state': model.state_dict(), 'tokenizer_json': tokenizer.to_str(), 'step': 3}


def pack_cli(path, *args):
    done = subprocess.run([sys.executable, str(ROOT / 'pack.py'), str(path), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_qat_conversion_covers_the_documented_layers(tokenizer):
    _, converted = qat_model(tokenizer.get_vocab_size(), 0)
    assert 'block1.attn.q_proj' in converted and 'block1.ffn.experts.0.weight' in converted
    assert not any('router' in n or 'head' in n for n in converted)


def test_qat_model_packs_losslessly_and_runs_on_cpu(tmp_path, tokenizer):
    model, _ = qat_model(tokenizer.get_vocab_size())
    torch.save(checkpoint_of(model, tokenizer), tmp_path / 'q.pt')
    assert 'nvfp4' in pack_cli(tmp_path / 'q.pt')
    meta, cfg, state, _ = load_bundle(tmp_path / 'q.srs')
    assert meta['dtype'] == 'nvfp4' and any(k.endswith('.q4') for k in state)
    runtime = dynamik.create('cpp', config_from_dict(cfg), state, str(tmp_path / 'q.srs'), threads=3)
    assert 'q4' in {e['fmt'] for e in runtime.layout.e.values() if e['t'] == 'mat'}   # computed on packed codes
    ids = torch.randint(7, tokenizer.get_vocab_size(), (1, 18))
    with torch.no_grad():
        expected = model(ids.to(DEVICE))[0].float().cpu().numpy()
    np.testing.assert_allclose(runtime.run(ids[0].tolist()), expected[-1], atol=1e-5)
    zig = dynamik.create('zig', config_from_dict(cfg), state, str(tmp_path / 'q.srs'), threads=3)
    np.testing.assert_allclose(zig.run(ids[0].tolist()), expected[-1], atol=1e-5)    # Zig reads the packed codes too
    go = dynamik.create('go', config_from_dict(cfg), state, str(tmp_path / 'q.srs'), threads=3)
    np.testing.assert_allclose(go.run(ids[0].tolist()), expected[-1], atol=1e-5)      # so does Go
    for flavor in ('java', 'javame'):                                                 # and Java, SE and ME
        java = dynamik.create(flavor, config_from_dict(cfg), state, str(tmp_path / 'q.srs'), threads=3)
        np.testing.assert_allclose(java.run(ids[0].tolist()), expected[-1], atol=1e-5)
    from .test_wasm import NODE, wasm_prefill
    if NODE:                                                                         # and WebAssembly, decoded with integer ops
        wasm = dynamik.create('wasm', config_from_dict(cfg), state, str(tmp_path / 'q.srs'))
        got = wasm_prefill(tmp_path / 'web', wasm, config_from_dict(cfg), meta, tokenizer.to_str(), ids[0].tolist())
        np.testing.assert_allclose(got, expected[-1], atol=1e-5)
    gpu = dynamik.create('cuda', config_from_dict(cfg), state, str(tmp_path / 'q.srs'), device=0)
    np.testing.assert_allclose(gpu.run(ids[0].tolist()), expected[-1], atol=1e-5)    # the same packed codes on the GPU


def test_post_training_quantization_packs_a_dense_checkpoint(tmp_path, tokenizer):
    model = build_model(small_config(vocab_size=tokenizer.get_vocab_size(), dim=64, embedding_dim=64, ple_dim=64))
    torch.save(checkpoint_of(model, tokenizer), tmp_path / 'd.pt')
    for dtype in ('fp32', 'nvfp4'):
        pack_cli(tmp_path / 'd.pt', '-o', str(tmp_path / f'{dtype}.srs'), '--dtype', dtype)
    assert (tmp_path / 'nvfp4.srs').stat().st_size < (tmp_path / 'fp32.srs').stat().st_size


def test_train_cli_with_adamwqat_then_pack_and_chat(tmp_path):
    import random
    import yaml
    rng = random.Random(0)
    words = 'alpha beta gamma delta epsilon zeta eta theta iota kappa'.split()
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('\n\n'.join(' '.join(rng.choice(words) for _ in range(30)) for _ in range(150)))
    config = tmp_path / 'c.yaml'
    config.write_text(yaml.safe_dump(config_to_dict(small_config(vocab_size=400, dim=64, embedding_dim=64, ple_dim=64))))
    done = subprocess.run([sys.executable, str(ROOT / 'train.py'), '--pt', str(corpus), '--config', str(config),
                           '--vocab-size', '400', '--optim', 'adamwqat', '--device', str(DEVICE), '--steps', '8',
                           '--warmup', '2', '--block-size', '32', '--eval-every', '4', '--log-every', '4',
                           '--batch-size', '4', '--grad-accum', '1', '--out', str(tmp_path / 'run')],
                          capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-1500:]
    assert 'NVFP4 QAT' in done.stdout
    assert 'nvfp4' in pack_cli(tmp_path / 'run' / 'best.pt', '-o', str(tmp_path / 'run.srs'))
    chat_run = subprocess.run([sys.executable, str(ROOT / 'chat.py'), str(tmp_path / 'run.srs'), '--prompt', 'alpha',
                               '--tokens', '5', '--temperature', '0'], capture_output=True, text=True,
                              env={**os.environ, 'V0ID_KERNEL_DIR': str(ROOT / 'tests' / '.kernels')})
    assert chat_run.returncode == 0, chat_run.stderr[-1500:]

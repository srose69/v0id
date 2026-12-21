"""pack.py + dynamik (C++ backend) + chat.py against the PyTorch model."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch

import chat
import dynamik
from dynamik.bundle import load_bundle, read_pt
from dynamik.session import ContextFull
from models import build_model, config_from_dict, config_to_dict
from training import data as D
from .conftest import CUDA, ROOT, small_config

BACKENDS = ['cpp', pytest.param('cuda', marks=pytest.mark.skipif(not CUDA, reason='needs CUDA'))]


def variant(name):
    data = config_to_dict(small_config())
    if name == 'gate-no-ple':
        data.update(residual={'type': 'gate'}, ple_dim=None)
    elif name == 'plain-recurrent-first':
        data['residual'] = {'type': 'plain'}
        data['layers'] = [data['layers'][2], data['layers'][0], data['layers'][1]]
        data['layers'][1]['attn']['kv_from'] = None
        data['layers'][2]['attn']['kv_from'] = 1
        data['layers'][2]['ple'] = False
    elif name == 'attention-free':
        data['layers'] = [data['layers'][2], dict(data['layers'][2], loops=1, ffn=data['layers'][0]['ffn'])]
    elif name == 'default-rope':
        data['rope'] = {'type': 'default'}
    elif name == 'three-timescales':
        data['layers'][0]['attn']['window'] = [2, 6, 40]
        data['layers'][1]['attn']['window'] = [3, 9]
    return data


@pytest.fixture(scope='module')
def tok():
    return D.train_tokenizer(['hello there my friend', 'hi how are you today', 'fine thanks and you'] * 6, 300)


def make_bundle(tmp_path, tok, data, dtype='auto', threads=3, backend='cpp'):
    data = dict(data, vocab_size=tok.get_vocab_size())
    torch.manual_seed(3)
    model = build_model(data)
    for moe in model.moe_layers():
        moe.selection_bias.copy_(torch.randn_like(moe.selection_bias) * .3)
    model.eval()
    torch.save({'format': 'v0id-ckpt-v1', 'stage': 'sft', 'config': config_to_dict(model.config),
                'state': model.state_dict(), 'step': 1, 'tokenizer_json': tok.to_str(),
                'context_cap': 40, 'reply_cap': 12}, tmp_path / 'm.pt')
    done = subprocess.run([sys.executable, str(ROOT / 'pack.py'), str(tmp_path / 'm.pt'), '-o',
                           str(tmp_path / 'm.srs'), '--dtype', dtype], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    meta, config, state, _ = load_bundle(tmp_path / 'm.srs')
    session = dynamik.create(backend, config_from_dict(config), state, str(tmp_path / 'm.srs'), threads=threads, device=0)
    return model, session, meta


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('name', ['default', 'gate-no-ple', 'plain-recurrent-first', 'attention-free',
                                  'default-rope', 'three-timescales'])
def test_generated_kernels_match_torch(tmp_path, tok, name, backend):
    model, session, _ = make_bundle(tmp_path, tok, variant(name), backend=backend)
    sequence = torch.randint(7, tok.get_vocab_size(), (1, 41), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(sequence)[0].numpy()
    ids = sequence[0].tolist()
    np.testing.assert_allclose(session.run(ids), expected[-1], atol=3e-5)          # whole-prompt prefill
    session.reset()
    session.run(ids[:9], False)
    session.run(ids[9:40], False)
    np.testing.assert_allclose(session.run(ids[40:]), expected[-1], atol=3e-5)      # chunked prefill
    session.reset()
    for i, token in enumerate(ids):                                                  # token by token
        np.testing.assert_allclose(session.run([token]), expected[i], atol=3e-5)


def test_result_does_not_depend_on_the_thread_count(tmp_path, tok):
    _, one, _ = make_bundle(tmp_path, tok, variant('default'), threads=1)
    ids = torch.randint(7, 250, (30,)).tolist()
    reference = one.run(ids)
    for threads in (2, 5):
        (tmp_path / str(threads)).mkdir()
        _, many, _ = make_bundle(tmp_path / str(threads), tok, variant('default'), threads=threads)
        np.testing.assert_allclose(many.run(ids), reference, atol=1e-6)


@pytest.mark.parametrize('backend', BACKENDS)
def test_prefix_cache_reuse_is_exact(tmp_path, tok, backend):
    model, session, _ = make_bundle(tmp_path, tok, variant('default'), backend=backend)
    first = torch.randint(7, 250, (18,)).tolist()
    second = first[:11] + torch.randint(7, 250, (6,)).tolist()
    session.prefill(first)
    logits, reused = session.prefill(second)
    assert reused == 11
    with torch.no_grad():
        np.testing.assert_allclose(logits, model(torch.tensor([second]))[0, -1].numpy(), atol=3e-5)


def test_context_length_is_enforced(tmp_path, tok):
    _, session, _ = make_bundle(tmp_path, tok, variant('default'))
    assert session.capacity == 64
    session.run(torch.randint(7, 250, (64,)).tolist(), False)
    with pytest.raises(ContextFull):
        session.run([7])


@pytest.mark.parametrize('backend', BACKENDS)
def test_chat_prompt_and_greedy_reply_match_torch(tmp_path, tok, backend):
    model, session, meta = make_bundle(tmp_path, tok, variant('default'), backend=backend)
    messages = [{'role': 'user', 'content': 'hello there my friend'},
                {'role': 'assistant', 'content': 'hi how are you'},
                {'role': 'user', 'content': 'fine thanks and you'}]
    prompt = chat.encode_prompt(messages, tok, meta['context_cap'])
    assert prompt == D.encode_prompt(messages, tok, meta['context_cap'])
    ids = list(prompt)
    for _ in range(10):                                  # reference decoding recomputes the full prefix
        with torch.no_grad():
            logits = model(torch.tensor([ids]))[0, -1].clone()
        logits[[i for i in range(7) if i != D.EOS]] = -float('inf')
        token = int(logits.argmax())
        if token == D.EOS:
            break
        ids.append(token)
    result = chat.generate(session, tok, prompt, 10, 0., 1., 0, np.random.default_rng(0))
    assert result['token_ids'] == ids[len(prompt):]


def test_fp16_bundle_is_smaller_and_close(tmp_path, tok):
    data = variant('default')
    for sub in ('a', 'b'):
        (tmp_path / sub).mkdir()
    _, full, _ = make_bundle(tmp_path / 'a', tok, data)
    _, half, meta = make_bundle(tmp_path / 'b', tok, data, 'fp16')
    assert meta['dtype'] == 'fp16'
    assert {e['fmt'] for e in half.layout.e.values() if e['t'] == 'mat'} == {'f16', 'f32'}   # read as stored
    ids = torch.randint(7, 250, (14,)).tolist()
    a, b = full.run(ids), half.run(ids)
    assert np.abs(a - b).max() < 5e-3 * max(1, np.abs(a).max())


def test_bundle_layout_and_generated_files(tmp_path, tok):
    _, session, _ = make_bundle(tmp_path, tok, variant('default'))
    with zipfile.ZipFile(tmp_path / 'm.srs') as bundle:
        assert sorted(bundle.namelist()) == ['config.json', 'meta.json', 'model.pt', 'tokenizer.json']
        config = json.loads(bundle.read('config.json'))
        state = read_pt(bundle.read('model.pt'))['state']
    assert config['layers'][1]['attn']['kv_from'] == 0 and config['layers'][0]['attn']['window'] == [4, 16]
    bits = state['block1.ffn.experts.0.bits']
    assert bits.dtype == np.uint8 and bits.shape == (4, 32, 64 // 8)       # one bit per weight
    assert not any(k.endswith(('.mask', '.mask_logits')) for k in state)
    generated = list(Path(session.lib._name).parent.glob('cpp_*.cpp'))
    assert generated and 'forward_thread' in generated[0].read_text() and 'Weights' in generated[0].read_text()


def test_runtime_does_not_import_torch():
    code = ('import sys, chat, dynamik, dynamik.cpp, models.rope, models.config;'
            'assert "torch" not in sys.modules and "numba" not in sys.modules, sorted(m for m in sys.modules if m in ("torch","numba"))')
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr

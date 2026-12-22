"""pack.py + dynamik (C++ backend) + chat.py against the PyTorch model."""
import json
import os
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

def _zig_available():
    try:
        from dynamik.zig import zig_command
        zig_command()
        return True
    except Exception:
        return False


def _php_available():
    try:
        from dynamik.php import php_command
        php_command()
        return True
    except Exception:
        return False


def _go_available():
    try:
        from dynamik.go import go_command
        go_command()
        return True
    except Exception:
        return False


def _java_available():
    try:
        from dynamik.java import javac_command
        javac_command()
        return True
    except Exception:
        return False


BACKENDS = ['cpp', pytest.param('zig', marks=pytest.mark.skipif(not _zig_available(), reason='needs zig (pip install ziglang)')),
            pytest.param('cuda', marks=pytest.mark.skipif(not CUDA, reason='needs CUDA')),
            pytest.param('php', marks=pytest.mark.skipif(not _php_available(), reason='needs php-cli')),
            pytest.param('go', marks=pytest.mark.skipif(not _go_available(), reason='needs go')),
            pytest.param('java', marks=pytest.mark.skipif(not _java_available(), reason='needs a JDK')),
            pytest.param('javame', marks=pytest.mark.skipif(not _java_available(), reason='needs a JDK'))]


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
    elif name.startswith('keep'):
        attn = lambda **kw: dict({'heads': 2, 'kv_heads': 1, 'head_dim': 32, 'window': 8}, **kw)
        mode = 'attn' if name == 'keep-attn' else 'skip'
        dense = {'kind': 'swimglu', 'hidden': 32}
        if name == 'keep-mixed':
            layers = [
                {'type': 'block', 'attn': attn(window=[4, 16]), 'ffn': data['layers'][0]['ffn'], 'keep': {'every': 2, 'offset': 1, 'mode': 'attn'}},
                {'type': 'block', 'attn': attn(), 'ffn': dense},                            # the last K/V owner is unscheduled
                {'type': 'block', 'attn': attn(kv_from=0), 'ffn': dense, 'keep': {'every': 3, 'offset': 2, 'mode': 'skip'}}]
        else:
            layers = [
                {'type': 'block', 'attn': attn(window=[4, 16]), 'ffn': data['layers'][0]['ffn'], 'keep': {'every': 3, 'offset': 0, 'mode': mode}},
                {'type': 'block', 'attn': attn(), 'ffn': dense, 'keep': {'every': 3, 'offset': 1, 'mode': mode}},   # last owner, scheduled
                {'type': 'block', 'attn': attn(kv_from=0), 'ffn': dense, 'keep': {'every': 2, 'offset': 0, 'mode': mode}},
                {'type': 'recurrent', 'ffn': dense, 'loops': 2, 'keep': {'every': 2, 'offset': 1, 'mode': 'skip'}}]
        data['layers'] = layers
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
                                  'default-rope', 'three-timescales', 'keep-skip', 'keep-attn', 'keep-mixed'])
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
    model, session, meta = make_bundle(tmp_path, tok, dict(variant('default'), context_len=256), backend=backend)     # room for the system turn
    messages = [{'role': 'user', 'content': 'hello there my friend'},
                {'role': 'assistant', 'content': 'hi how are you'},
                {'role': 'user', 'content': 'fine thanks and you'}]
    prompt = chat.encode_prompt(messages, tok, 200)
    assert prompt == D.encode_prompt(messages, tok, 200)
    ids = list(prompt)
    for _ in range(10):                                  # reference decoding recomputes the full prefix
        with torch.no_grad():
            logits = model(torch.tensor([ids]))[0, -1].clone()
        logits[chat.C.banned_ids()] = -float('inf')
        token = int(logits.argmax())
        if token in chat.C.STOP:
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


@pytest.mark.parametrize('backend', [BACKENDS[0], BACKENDS[1]])
def test_exported_library_runs_without_python_modules(tmp_path, tok, backend):
    """--export writes libv0id.so + weights.bin + v0id.h; bare ctypes (no v0id code) reproduces the logits."""
    import ctypes
    from dynamik.export import export_runtime
    _, session, meta = make_bundle(tmp_path, tok, variant('default'), backend=backend if isinstance(backend, str) else backend.values[0])
    ids = np.array(torch.randint(7, 250, (9,)).tolist(), np.int32)
    expected = session.run(ids.tolist())
    cfg = config_from_dict(load_bundle(tmp_path / 'm.srs')[1])
    export_runtime(session, cfg, meta, tok.to_str(), tmp_path / 'out', 'cpu')
    header = (tmp_path / 'out' / 'v0id.h').read_text()
    assert 'v0id_create' in header and f'V0ID_VOCAB {tok.get_vocab_size()}' in header and 'V0ID_CONTEXT_LEN 64' in header
    lib = ctypes.CDLL(str(tmp_path / 'out' / 'libv0id.so'))
    lib.v0id_create.restype = ctypes.c_void_p
    weights = np.fromfile(tmp_path / 'out' / 'weights.bin', np.uint8)
    ctx = ctypes.c_void_p(lib.v0id_create(weights.ctypes.data_as(ctypes.c_void_p), 2))
    logits = np.zeros(tok.get_vocab_size(), np.float32)
    lib.v0id_forward(ctx, ids.ctypes.data_as(ctypes.c_void_p), len(ids), 0, 1, logits.ctypes.data_as(ctypes.c_void_p))
    np.testing.assert_allclose(logits, expected, atol=1e-6)
    lib.v0id_destroy(ctx)


@pytest.mark.parametrize('backend', [BACKENDS[0], BACKENDS[1]])
def test_forward_rejects_out_of_range_calls_instead_of_corrupting_memory(tmp_path, tok, backend):
    model, session, _ = make_bundle(tmp_path, tok, variant('default'), backend=backend if isinstance(backend, str) else backend.values[0])
    long_prompt = torch.randint(7, 250, (60,)).tolist()
    ids = np.array(long_prompt, np.int32)
    assert session.lib.v0id_forward(session.ctx, ids.ctypes.data, 0, 0, 1, session.logits.ctypes.data) == 1       # no tokens
    assert session.lib.v0id_forward(session.ctx, ids.ctypes.data, 200, 0, 1, session.logits.ctypes.data) == 1     # > per-call limit
    assert session.lib.v0id_forward(session.ctx, ids.ctypes.data, 60, 10, 1, session.logits.ctypes.data) == 1     # beyond context_len 64
    with torch.no_grad():                      # and run() splits long inputs by itself
        np.testing.assert_allclose(session.run(long_prompt), model(torch.tensor([long_prompt]))[0, -1].numpy(), atol=3e-5)


@pytest.mark.skipif(not _php_available(), reason='needs php-cli')
def test_php_program_can_embed_the_exported_library_through_ffi(tmp_path, tok):
    import subprocess as sp
    from dynamik.export import export_runtime
    from dynamik.php import php_command
    check = sp.run([php_command(), '-d', 'ffi.enable=1', '-r', 'echo extension_loaded("FFI") ? "yes" : "no";'], capture_output=True, text=True)
    if check.stdout != 'yes':
        pytest.skip('php has no FFI extension')
    _, session, meta = make_bundle(tmp_path, tok, variant('default'), backend='cpp')
    ids = [2, 9, 10, 11, 12]
    expected = session.run(ids)
    export_runtime(session, config_from_dict(load_bundle(tmp_path / 'm.srs')[1]), meta, tok.to_str(), tmp_path / 'out', 'cpu')
    vocab = tok.get_vocab_size()
    (tmp_path / 'out' / 'embed.php').write_text(f"""<?php
$ffi = FFI::cdef('void* v0id_create(const uint8_t* w, int threads); int v0id_forward(void* c, const int32_t* ids, int n, int pos0, int want, float* logits);', __DIR__ . '/libv0id.so');
$bytes = file_get_contents(__DIR__ . '/weights.bin');
$w = FFI::new('uint8_t[' . strlen($bytes) . ']', false);
FFI::memcpy($w, $bytes, strlen($bytes));
$ctx = $ffi->v0id_create($w, 2);
$ids = FFI::new('int32_t[{len(ids)}]');
foreach ({ids!r} as $i => $id) {{ $ids[$i] = $id; }}
$logits = FFI::new('float[{vocab}]');
$ffi->v0id_forward($ctx, $ids, {len(ids)}, 0, 1, $logits);
$out = [];
for ($i = 0; $i < {vocab}; ++$i) {{ $out[] = $logits[$i]; }}
echo json_encode($out);
""".replace('[2, 9, 10, 11, 12]', '[2, 9, 10, 11, 12]'))
    done = sp.run([php_command(), '-d', 'ffi.enable=1', str(tmp_path / 'out' / 'embed.php')], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    np.testing.assert_allclose(json.loads(done.stdout), expected, atol=1e-6)


@pytest.mark.skipif(not _php_available(), reason='needs php-cli')
@pytest.mark.parametrize('name', ['default', 'keep-attn'])
def test_php_pure_loops_without_blas_agree_too(tmp_path, tok, name, monkeypatch):
    monkeypatch.setenv('V0ID_PHP_BLAS', '0')
    model, session, _ = make_bundle(tmp_path, tok, variant(name), backend='php')
    ids = torch.randint(7, tok.get_vocab_size(), (1, 37), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        expected = model(ids)[0].numpy()
    np.testing.assert_allclose(session.run(ids[0].tolist()), expected[-1], atol=3e-5)
    assert 'FFI' not in open(session.script).read()           # the pure-PHP kernels use no FFI at all


@pytest.mark.skipif(not _php_available(), reason='needs php-cli')
@pytest.mark.parametrize('blas', ['1', '0'])
def test_php_worker_processes_split_experts_and_the_vocabulary(tmp_path, tok, blas, monkeypatch):
    monkeypatch.setenv('V0ID_PHP_BLAS', blas)
    monkeypatch.setenv('V0ID_PHP_WORKERS', '3')
    model, session, _ = make_bundle(tmp_path, tok, variant('default'), backend='php')
    assert session.workers == 3
    ids = torch.randint(7, tok.get_vocab_size(), (1, 29), generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        expected = model(ids)[0].numpy()
    for i in range(29):                       # token by token: every MoE layer and the head go through the workers
        np.testing.assert_allclose(session.run([int(ids[0, i])]), expected[i], atol=3e-5)
    session.close()
    import subprocess as sp
    leftovers = sp.run(['pgrep', '-f', session.blob_path], capture_output=True, text=True).stdout.split()      # this session's own processes
    assert not leftovers, 'worker processes outlived the session'


@pytest.mark.skipif(not _go_available(), reason='needs go')
def test_exported_go_module_builds_and_generates_the_tokens_of_another_backend(tmp_path, tok):
    import subprocess as sp
    from chat import generate
    from dynamik.export import export_runtime
    from dynamik.go import go_command
    model, session, meta = make_bundle(tmp_path, tok, variant('default'), backend='go')
    export_runtime(session, config_from_dict(load_bundle(tmp_path / 'm.srs')[1]), meta, tok.to_str(), tmp_path / 'out', 'go')
    env = {**os.environ, 'GOFLAGS': '-mod=mod', 'GOTOOLCHAIN': 'local', 'CGO_ENABLED': '0'}
    built = sp.run([go_command(), 'build', '-o', 'chat.bin', './cmd/chat'], cwd=tmp_path / 'out', capture_output=True, text=True, env=env)
    assert built.returncode == 0, built.stderr
    (tmp_path / 'cpp').mkdir()
    _, reference, _ = make_bundle(tmp_path / 'cpp', tok, variant('default'), backend='cpp')
    prompt = tok.encode('hello there my friend', add_special_tokens=False).ids         # raw text: no BOS, there is none
    want = generate(reference, tok, prompt, 14, 0.0, 0.9, 40, np.random.default_rng(0))['token_ids']
    done = sp.run(['./chat.bin', '-prompt', 'hello there my friend', '-tokens', '14', '-temperature', '0', '-ids', '-threads', '2'],
                  cwd=tmp_path / 'out', capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().replace(' ', ',')) == want

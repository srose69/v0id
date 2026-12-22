"""The WebAssembly build of the kernels, run by Node through the same loader a page uses."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from chat import generate
from dynamik.bundle import load_bundle
from dynamik.export import export_runtime
from models import config_from_dict
from .test_runtime import make_bundle, tok, variant  # noqa: F401  (fixture and helpers)

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE, reason='needs node')

RUN = '''
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadModel } from './v0id.js';
const model = await loadModel(pathToFileURL(process.cwd() + '/').href, { threads: Number(process.argv[3] ?? 1), fetchFn: async (u) => new Response(fs.readFileSync(fileURLToPath(u))) });
const ids = JSON.parse(process.argv[2]);
const out = { prefill: Array.from(model.forward(ids, 0, true)), chunked: null, steps: [] };
model.forward(ids.slice(0, 9), 0, false);
model.forward(ids.slice(9, 40), 9, false);
out.chunked = Array.from(model.forward(ids.slice(40), 40, true));
for (let i = 0; i < ids.length; i++) out.steps.push(Array.from(model.forward([ids[i]], i, true)));
let range = false;
try { model.forward([1], model.contextLen, true); } catch (e) { range = e instanceof RangeError; }
out.range = range;
out.threads = model.threads;
model.dispose();
process.stdout.write(JSON.stringify(out) + '\\n', () => process.exit(0));
'''


PREFILL = RUN.split('const out =')[0] + 'const logits = JSON.stringify(Array.from(model.forward(ids, 0, true)));\nmodel.dispose();\nprocess.stdout.write(logits + "\\n", () => process.exit(0));'


@pytest.mark.parametrize('name', ['default', 'gate-no-ple', 'plain-recurrent-first', 'attention-free', 'default-rope', 'three-timescales',
                                  'keep-skip', 'keep-attn', 'keep-mixed'])
def test_wasm_kernels_match_torch(tmp_path, tok, name):  # noqa: F811
    model, built, meta = make_bundle(tmp_path, tok, variant(name), backend='wasm')
    out = tmp_path / 'web'
    export_runtime(built, config_from_dict(load_bundle(tmp_path / 'm.srs')[1]), meta, tok.to_str(), out, 'wasm')
    sequence = torch.randint(7, tok.get_vocab_size(), (1, 41), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(sequence)[0].numpy()
    (out / 'run.mjs').write_text(RUN)
    for threads in (1, 4):                                                    # one thread, and Web Workers on shared memory
        done = subprocess.run([NODE, 'run.mjs', json.dumps(sequence[0].tolist()), str(threads)], cwd=out, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        got = json.loads(done.stdout)
        assert got['threads'] == threads
        np.testing.assert_allclose(got['prefill'], expected[-1], atol=3e-5)
        np.testing.assert_allclose(got['chunked'], expected[-1], atol=3e-5)
        for i in range(41):
            np.testing.assert_allclose(got['steps'][i], expected[i], atol=3e-5)
        assert got['range'] is True                                           # a call past the context is refused, not executed


def test_web_export_is_a_folder_of_static_files_that_generates_like_another_backend(tmp_path, tok):  # noqa: F811
    _, built, meta = make_bundle(tmp_path, tok, variant('default'), backend='wasm')
    out = tmp_path / 'web'
    export_runtime(built, config_from_dict(load_bundle(tmp_path / 'm.srs')[1]), meta, tok.to_str(), out, 'wasm')
    assert {p.name for p in out.iterdir()} == {'v0id.wasm', 'weights.bin', 'tokenizer.json', 'model.json', 'v0text.js', 'v0id.js',
                                               'v0id-chat.js', 'index.html', 'cli.mjs', 'v0id-worker.js', 'v0id-mt.wasm', 'serve.py'}
    assert json.loads((out / 'model.json').read_text())['weights_bytes'] == (out / 'weights.bin').stat().st_size
    (tmp_path / 'cpp').mkdir()
    _, reference, _ = make_bundle(tmp_path / 'cpp', tok, variant('default'), backend='cpp')
    prompt = tok.encode('hello there my friend', add_special_tokens=False).ids         # raw text: no BOS, there is none
    want = generate(reference, tok, prompt, 14, 0.0, 0.9, 40, np.random.default_rng(0))['token_ids']
    done = subprocess.run([NODE, 'cli.mjs', '.', '--prompt', 'hello there my friend', '--tokens', '14', '--temperature', '0', '--ids'],
                          cwd=out, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == want


def test_wasm_reads_fp16_weights_the_way_the_native_backend_does(tmp_path, tok):  # noqa: F811
    ids = torch.randint(7, tok.get_vocab_size(), (1, 41), generator=torch.Generator().manual_seed(4))[0].tolist()
    (tmp_path / 'native').mkdir()
    _, native, _ = make_bundle(tmp_path / 'native', tok, variant('default'), dtype='fp16', backend='cpp')
    assert 'f16' in {e['fmt'] for e in native.layout.e.values() if e['t'] == 'mat'}
    want = native.run(ids)
    (tmp_path / 'wasm').mkdir()
    _, built, meta = make_bundle(tmp_path / 'wasm', tok, variant('default'), dtype='fp16', backend='wasm')
    out = tmp_path / 'web'
    export_runtime(built, config_from_dict(load_bundle(tmp_path / 'wasm' / 'm.srs')[1]), meta, tok.to_str(), out, 'wasm')
    (out / 'run.mjs').write_text(RUN)
    done = subprocess.run([NODE, 'run.mjs', json.dumps(ids)], cwd=out, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    np.testing.assert_allclose(json.loads(done.stdout)['prefill'], want, atol=2e-5)


def wasm_prefill(directory, built, cfg, meta, tokenizer_json, ids):
    """Exports `built` to a folder, runs a prefill of ids in Node and returns the logits."""
    export_runtime(built, cfg, meta, tokenizer_json, directory, 'wasm')
    (directory / 'prefill.mjs').write_text(PREFILL)
    done = subprocess.run([NODE, 'prefill.mjs', json.dumps(ids)], cwd=directory, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)

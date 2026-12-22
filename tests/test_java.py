"""The Java backends: Java SE as a module, Java ME as a MIDlet built for CLDC 1.1 + MIDP 2.0."""
import json
import os
import subprocess
import sys
import urllib.error
import zipfile

import numpy as np
import pytest
import torch

from chat import generate
from dynamik import javame
from dynamik.bundle import load_bundle
from dynamik.export import export_runtime
from dynamik.java import java_command, javac_command
from dynamik.stdio import StdioSession
from models import config_from_dict
from .conftest import ROOT
from .test_runtime import make_bundle, tok, variant  # noqa: F401  (fixture and helpers)

try:
    JAVAC, JAVA = javac_command(), java_command()
except RuntimeError:
    JAVAC = JAVA = None
pytestmark = pytest.mark.skipif(not JAVAC, reason='needs a JDK')


def tools_or_skip():
    try:
        for name in ('cldc', 'midp', 'proguard', 'proguard-core', 'kotlin', 'gson', 'log4j-api', 'log4j-core', 'json'):
            javame.tool(name, os.path.join(os.path.expanduser('~'), '.cache', 'v0id', 'jme'))
    except (urllib.error.URLError, OSError):
        pytest.skip('the CLDC / MIDP stubs and ProGuard cannot be downloaded (offline?)')


def test_java_se_export_builds_and_generates_the_tokens_of_another_backend(tmp_path, tok):  # noqa: F811
    _, built, meta = make_bundle(tmp_path, tok, variant('default'), backend='java')
    out = tmp_path / 'out'
    export_runtime(built, config_from_dict(load_bundle(tmp_path / 'm.srs')[1]), meta, tok.to_str(), out, 'java')
    done = subprocess.run(['sh', 'build.sh'], cwd=out, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    (tmp_path / 'cpp').mkdir()
    _, reference, _ = make_bundle(tmp_path / 'cpp', tok, variant('default'), backend='cpp')
    prompt = tok.encode('hello there my friend', add_special_tokens=False).ids         # raw text: no BOS, there is none
    want = generate(reference, tok, prompt, 14, 0.0, 0.9, 40, np.random.default_rng(0))['token_ids']
    run = subprocess.run([JAVA, '-cp', 'classes', 'Chat', '--prompt', 'hello there my friend', '--tokens', '14', '--temperature', '0', '--ids',
                          '--threads', '2'], cwd=out, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.strip().splitlines()[-1]) == want


def test_the_cldc_scan_flags_what_a_phone_does_not_have(tmp_path):
    (tmp_path / 'Bad.java').write_text('public class Bad { double f(double x) { return Math.exp(x) + Math.tanh(x); } '
                                       'String g(int a) { return "a" + a; } java.util.ArrayList h() { return new java.util.ArrayList(); } Class k() { return Bad.class; } }')
    subprocess.run([JAVAC, '-nowarn', '-XDstringConcat=inline', '-d', str(tmp_path), str(tmp_path / 'Bad.java')], check=True)
    problems = '\n'.join(javame.conformance(str(tmp_path)))
    for member in ('java/lang/Math.exp', 'java/lang/Math.tanh', 'java/lang/StringBuilder', 'java/util/ArrayList', 'class literal'):
        assert member in problems


@pytest.mark.midlet
def test_java_me_package_builds_a_preverified_cldc_midlet_whose_bytecode_computes_the_model(tmp_path, tok):  # noqa: F811
    tools_or_skip()
    model, built, meta = make_bundle(tmp_path, tok, variant('default'), backend='javame')
    out = tmp_path / 'midlet'
    cfg = config_from_dict(load_bundle(tmp_path / 'm.srs')[1])
    export_runtime(built, cfg, meta, tok.to_str(), out, 'javame')
    assert {p.name for p in out.iterdir()} == {'src', 'res', 'build.py', 'model.json'}
    jar = javame.build(str(out), keep_api=True)                      # the real build, with the API kept so that a test can call it
    assert (out / 'V0id.jad').read_text().count('MIDlet-Jar-Size: %d' % os.path.getsize(jar)) == 1
    with zipfile.ZipFile(jar) as z:
        names = z.namelist()
        assert {'tokenizer.bin', 'weights.bin', 'V0idMidlet.class', 'META-INF/MANIFEST.MF'} <= set(names)
        assert 'MIDlet-1: V0id, , V0idMidlet' in z.read('META-INF/MANIFEST.MF').decode()
        for name in names:
            if name.endswith('.class'):
                data = z.read(name)
                assert data[:4] == b'\xca\xfe\xba\xbe' and int.from_bytes(data[6:8], 'big') == 47, name       # Java 1.3 class files
    # the post-processed classes (version 47, CLDC StackMaps) run on a JVM: same logits as torch, same text layer as the reference
    harness = tmp_path / 'harness'
    harness.mkdir()
    serve = (ROOT / 'dynamik' / 'java.py').read_text().split("SERVE = '''")[1].split("'''")[0] % {'new_model': 'new Model(weights)'}
    (harness / 'Serve.java').write_text(serve)
    subprocess.run([JAVAC, '-nowarn', '-cp', jar, '-d', str(harness), str(harness / 'Serve.java')], check=True)
    blob = tmp_path / 'weights.bin'
    built.layout.data.tofile(blob)
    session = StdioSession(cfg, built.layout, [JAVA, '-cp', f'{jar}{os.pathsep}{harness}', 'Serve', str(blob), '1'], str(blob), {})
    ids = torch.randint(7, tok.get_vocab_size(), (1, 33), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        expected = model(ids)[0].numpy()
    np.testing.assert_allclose(session.run(ids[0].tolist()), expected[-1], atol=3e-5)
    session.close()


@pytest.mark.parametrize('name', ['default', 'gate-no-ple', 'plain-recurrent-first', 'attention-free', 'default-rope', 'three-timescales',
                                  'keep-skip', 'keep-attn', 'keep-mixed'])
def test_a_model_split_into_shard_processes_matches_torch(tmp_path, tok, name):  # noqa: F811
    """Layers spread over separate JVM processes, the hidden state travelling over TCP between them, compute the same logits."""
    model, session, _ = make_bundle(tmp_path, tok, variant(name), backend='javashards')
    sequence = torch.randint(7, tok.get_vocab_size(), (1, 41), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(sequence)[0].numpy()
    ids = sequence[0].tolist()
    np.testing.assert_allclose(session.run(ids), expected[-1], atol=3e-5)
    session.reset()
    session.run(ids[:9], False)
    np.testing.assert_allclose(session.run(ids[9:]), expected[-1], atol=3e-5)       # a call that wants no logits ends early in the shards
    session.reset()
    for i, token in enumerate(ids[:12]):
        np.testing.assert_allclose(session.run([token]), expected[i], atol=3e-5)
    session.close()


def test_shards_keep_kv_groups_together_and_split_the_weights(tmp_path, tok):  # noqa: F811
    from dynamik.java import shard_ranges
    from models import load_config
    cfg = load_config(ROOT / 'models' / 'configs' / 'v0id-thin-deep.yaml')            # K/V shared in pairs: 0-1, 2-3, ...
    for n in (2, 3, 5, 8):
        ranges = shard_ranges(cfg, n)
        assert ranges[0][0] == 0 and ranges[-1][1] == len(cfg.layers) and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
        for i, layer in enumerate(cfg.layers):
            if layer.attn and layer.attn.kv_from is not None:
                assert any(lo <= layer.attn.kv_from <= i < hi for lo, hi in ranges), (n, i)      # owner and reader in one shard
    assert len(shard_ranges(cfg, 4)) == 4
    _, session, _ = make_bundle(tmp_path, tok, variant('default'), backend='javashards')
    assert len(session.ranges) == 2 and max(session.sizes) < 0.9 * sum(session.sizes)
    session.close()


@pytest.mark.midlet
def test_shard_export_builds_every_midlet_and_its_desktop_runner_serves_the_model(tmp_path, tok):  # noqa: F811
    import socket
    import time
    from dynamik.export import export_shards
    from dynamik.java import ShardedSession
    tools_or_skip()
    model, _, meta = make_bundle(tmp_path, tok, variant('default'), backend='cpp')
    meta2, config, state, tokenizer_json = load_bundle(tmp_path / 'm.srs')
    cfg = config_from_dict(config)
    out = tmp_path / 'sharded'
    export_shards(cfg, state, meta2, tokenizer_json, out, 2)
    assert {p.name for p in out.iterdir()} == {'shard0', 'shard1', 'client', 'desktop', 'provision.py', 'model.json'}
    info = json.loads((out / 'model.json').read_text())
    assert [s['layers'] for s in info['shards']] == [[0, 2], [2, 3]] and info['shards'][0]['first'] and info['shards'][1]['last']
    for folder, midlet, resource in (('shard0', 'V0idShardMidlet', 'weights.bin'), ('shard1', 'V0idShardMidlet', 'weights.bin'), ('client', 'V0idClientMidlet', 'tokenizer.bin')):
        jar = javame.build(str(out / folder))
        with zipfile.ZipFile(jar) as z:
            assert f'{midlet}.class' in z.namelist() and resource in z.namelist()
            assert all(int.from_bytes(z.read(n)[6:8], 'big') == 47 for n in z.namelist() if n.endswith('.class'))
        jad = (out / folder / jar.rsplit('/', 1)[1].replace('.jar', '.jad')).read_text()
        assert 'MIDlet-Permissions: javax.microedition.io.Connector.socket' in jad
    assert 'Shard-First' in (out / 'client' / 'V0idClient.jad').read_text() and 'Shard-Next' in (out / 'shard0' / 'V0idShard0.jad').read_text()
    assert (out / 'shard0' / 'res' / 'weights.bin').stat().st_size + (out / 'shard1' / 'res' / 'weights.bin').stat().st_size < 1.2 * (tmp_path / 'm.srs').stat().st_size
    # the same shards as desktop processes, driven like a client would
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    base = s.getsockname()[1]
    s.close()
    runner = subprocess.Popen(['sh', str(out / 'desktop' / 'run-local.sh')], env={**os.environ, 'BASE_PORT': str(base)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    conn = None
    for _ in range(300):
        try:
            conn = socket.create_connection(('127.0.0.1', base), timeout=60)
            break
        except OSError:
            time.sleep(0.1)
    assert conn is not None
    session = ShardedSession(cfg, [], conn, [])
    ids = torch.randint(7, tok.get_vocab_size(), (1, 20), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        expected = model(ids)[0].numpy()
    np.testing.assert_allclose(session.run(ids[0].tolist()), expected[-1], atol=3e-5)
    session.close()
    runner.wait(timeout=30)


@pytest.mark.midlet
def test_the_midlet_runs_in_an_emulator_and_answers_in_a_chat_bubble(tmp_path, tok):  # noqa: F811
    """The chat screen, for real: MicroEmulator on a virtual display, driven by clicks and typing; the screenshots show your blue
    bubble and the model's reply, and the emulator log has no exception."""
    from . import emulator
    if not emulator.available():
        pytest.skip('needs xvfb-run, xdotool and ImageMagick (sudo apt install xvfb xdotool imagemagick)')
    pytest.importorskip('PIL')
    tools_or_skip()
    try:
        emulator.classpath()
    except (urllib.error.URLError, OSError):
        pytest.skip('MicroEmulator cannot be downloaded (offline?)')
    _, built, meta = make_bundle(tmp_path, tok, variant('default'), backend='javame')
    out = tmp_path / 'midlet'
    export_runtime(built, config_from_dict(load_bundle(tmp_path / 'm.srs')[1]), meta, tok.to_str(), out, 'javame')
    javame.build(str(out))
    shots = emulator.run(out / 'V0id.jad', tmp_path / 'shots')
    log = (tmp_path / 'shots' / 'emulator.log').read_text()
    assert 'Exception' not in log and 'VerifyError' not in log, log[-1500:]
    accent = (0x2F, 0x6F, 0xED)                                          # the colour of your bubbles
    assert emulator.count_color(shots['1-ready'], accent) == 0           # nothing said yet
    assert emulator.count_color(shots['3-reply'], accent) > 150          # your message is on the screen, in its bubble


@pytest.mark.midlet
def test_two_shards_and_a_client_run_in_three_emulators_over_sockets(tmp_path, tok):  # noqa: F811
    """A model split over two MIDlets, a third MIDlet as the chat screen: three emulator processes, the hidden state crossing sockets."""
    from dynamik.export import export_shards
    from . import emulator
    if not emulator.available():
        pytest.skip('needs xvfb, xdotool and ImageMagick (sudo apt install xvfb xdotool imagemagick)')
    pytest.importorskip('PIL')
    tools_or_skip()
    try:
        emulator.classpath()
    except (urllib.error.URLError, OSError):
        pytest.skip('MicroEmulator cannot be downloaded (offline?)')
    _, _, meta = make_bundle(tmp_path, tok, variant('default'), backend='cpp')
    meta2, config, state, tokenizer_json = load_bundle(tmp_path / 'm.srs')
    out = tmp_path / 'sharded'
    export_shards(config_from_dict(config), state, meta2, tokenizer_json, out, 2)
    for folder in ('shard0', 'shard1', 'client'):
        javame.build(str(out / folder))
    run = emulator.run_trio(out, tmp_path / 'trio')
    client_log = open(run['log'][93]).read()
    assert 'tok/s' in client_log, client_log[-1500:]                        # the reply came back through both shards
    assert 'Exception' not in open(run['log'][91]).read() + open(run['log'][92]).read() + client_log
    assert emulator.count_color(run['done_93'], (0x2F, 0x6F, 0xED)) > 150     # your bubble on the client's screen


@pytest.mark.parametrize('name', ['default', 'gate-no-ple', 'plain-recurrent-first', 'three-timescales', 'keep-attn', 'keep-mixed'])
@pytest.mark.parametrize('backend', ['javame', 'javashards'])
def test_offloaded_weights_compute_the_same_logits_as_torch(tmp_path, tok, name, backend):  # noqa: F811
    """Weights read from a source a layer at a time into one buffer (what a phone does when the model does not fit its heap)."""
    import re
    import dynamik
    model, _, _ = make_bundle(tmp_path, tok, variant(name), backend='cpp')
    meta, config, state, _ = load_bundle(tmp_path / 'm.srs')
    cfg = config_from_dict(config)
    session = dynamik.create(backend, cfg, state, str(tmp_path / 'm.srs'), offload=True)
    sequence = torch.randint(7, tok.get_vocab_size(), (1, 25), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = model(sequence)[0].numpy()
    ids = sequence[0].tolist()
    np.testing.assert_allclose(session.run(ids), expected[-1], atol=3e-5)
    session.reset()
    for i, token in enumerate(ids[:10]):
        np.testing.assert_allclose(session.run([token]), expected[i], atol=3e-5)
    if backend == 'javame':
        source = session.package['v0id/Model.java']
        if name == 'default':
            assert 'Mat.streamed' in source                  # the PLE table is read row by row, not loaded into the buffer
        assert int(re.search(r'OFFLOAD_BUFFER = (\d+)', source).group(1)) < 0.8 * int(re.search(r'BLOB_BYTES = (\d+)', source).group(1))
    session.close()

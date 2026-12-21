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
    prompt = [2] + tok.encode('hello there my friend', add_special_tokens=False).ids
    want = generate(reference, tok, prompt, 14, 0.0, 0.9, 40, np.random.default_rng(0))['token_ids']
    run = subprocess.run([JAVA, '-cp', 'classes', 'Chat', '--prompt', 'hello there my friend', '--tokens', '14', '--temperature', '0', '--ids',
                          '--threads', '2'], cwd=out, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.strip().splitlines()[-1]) == want


def test_the_cldc_scan_flags_what_a_phone_does_not_have(tmp_path):
    (tmp_path / 'Bad.java').write_text('public class Bad { double f(double x) { return Math.exp(x) + Math.tanh(x); } '
                                       'String g(int a) { return "a" + a; } java.util.ArrayList h() { return new java.util.ArrayList(); } }')
    subprocess.run([JAVAC, '-nowarn', '-XDstringConcat=inline', '-d', str(tmp_path), str(tmp_path / 'Bad.java')], check=True)
    problems = '\n'.join(javame.conformance(str(tmp_path)))
    for member in ('java/lang/Math.exp', 'java/lang/Math.tanh', 'java/lang/StringBuilder', 'java/util/ArrayList'):
        assert member in problems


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

"""The text-layer ports in other languages reproduce the Python / C reference on a fixed set of inputs."""
import json
import os
import shutil
import subprocess

import pytest

from .conftest import ROOT
from .test_text import CORPUS, lib, trained, tok  # noqa: F401  (fixtures)
from .text_fixtures import build


@pytest.fixture(scope='module')
def fixture_file(lib, trained, tok, tmp_path_factory):  # noqa: F811
    keep = os.environ.get('V0T_FIXTURE_DIR')            # keep the file for running a port by hand
    path = (__import__('pathlib').Path(keep) if keep else tmp_path_factory.mktemp('fixtures')) / 'text.json'
    path.write_text(json.dumps(build(lib, trained, tok), ensure_ascii=False))
    return path


def test_go_text_layer_matches_the_reference(fixture_file):
    go = shutil.which('go') or '/usr/local/go/bin/go'
    if not os.path.exists(go):
        pytest.skip('needs go')
    done = subprocess.run([go, 'test', '-count=1', './...'], cwd=ROOT / 'text' / 'go', capture_output=True, text=True,
                          env={**os.environ, 'V0T_FIXTURES': str(fixture_file), 'GOFLAGS': '-mod=mod', 'GOTOOLCHAIN': 'local'})
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


def test_javascript_text_layer_matches_the_reference(fixture_file):
    node = shutil.which('node')
    if not node:
        pytest.skip('needs node')
    done = subprocess.run([node, '--test', str(ROOT / 'text' / 'js' / 'test.mjs')], capture_output=True, text=True,
                          env={**os.environ, 'V0T_FIXTURES': str(fixture_file)})
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


def test_java_text_layer_matches_the_reference(lib, trained, tok, fixture_file, tmp_path):  # noqa: F811
    from dynamik.java import javac_command, java_command
    from dynamik.tokbin import tokenizer_bin
    from .text_fixtures import to_lines
    try:
        javac, java = javac_command(), java_command()
    except RuntimeError:
        pytest.skip('needs a JDK')
    fixtures = json.loads(fixture_file.read_text())
    (tmp_path / 'tokenizer.bin').write_bytes(tokenizer_bin(fixtures['tokenizer']))
    (tmp_path / 'fixtures.txt').write_text(to_lines(fixtures), encoding='utf-8')
    sources = [str(p) for p in (ROOT / 'text' / 'java' / 'v0text').glob('*.java')] + [str(ROOT / 'text' / 'java' / 'TextCheck.java')]
    built = subprocess.run([javac, '-nowarn', '-d', str(tmp_path / 'classes'), *sources], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    done = subprocess.run([java, '-cp', str(tmp_path / 'classes'), 'TextCheck', str(tmp_path / 'tokenizer.bin'), str(tmp_path / 'fixtures.txt')],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]

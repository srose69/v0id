"""Which tests a change needs: `pytest --changed` runs the tests of what you touched, so work on one backend, one port of the text
layer or the web page is a few seconds, not the whole suite. The rules below map paths to tests; a path no rule knows runs everything.

    pytest --changed            what differs from HEAD (uncommitted and new files)
    pytest --changed origin/main   what differs from a branch point (before a pull request)
    python -m tests.changed     print the plan without running anything
"""
import re
import subprocess
import sys

BACKENDS = ('cpp', 'zig', 'cuda', 'go', 'java', 'javame', 'javashards', 'wasm', 'php')


def backend(name):
    """Tests of a backend: it is in the parametrize id, in the test's name, or the test lives in the backend's own file."""
    own = {'wasm': 'tests/test_wasm.py', 'java': 'tests/test_java.py', 'javame': 'tests/test_java.py', 'javashards': 'tests/test_java.py'}

    def match(nodeid):
        file, _, rest = nodeid.partition('::')
        function, _, params = rest.partition('[')
        return (name in re.split(r'[-\]]', params.rstrip(']')) or f'_{name}_' in f'_{function}_' or file == own.get(name)
                or (name == 'java' and file == 'tests/test_java.py'))
    return match


def file(path):
    return lambda nodeid: nodeid.split('::')[0] == path


def name(part):
    return lambda nodeid: part in nodeid


EVERYTHING = lambda nodeid: True  # noqa: E731

# (path pattern, selectors). The first pattern that matches decides; a file may match several of them through `ALSO`.
RULES = [
    (r'.*\.md$|^docs/|^assets/|^LICENSE|^\.gitignore$|^requirements\.txt$', []),                                   # nothing to run
    (r'^primitives/cpp/', [backend('cpp'), file('tests/test_nvfp4.py')]),
    (r'^primitives/zig/|^dynamik/zig\.py$', [backend('zig'), backend('wasm'), file('tests/test_nvfp4.py')]),
    (r'^dynamik/wasm\.py$|^web/', [backend('wasm')]),
    (r'^text/js/', [file('tests/test_wasm.py'), name('test_javascript')]),
    (r'^primitives/cuda/|^dynamik/cuda\.py$', [backend('cuda')]),
    (r'^primitives/go/|^dynamik/go\.py$', [backend('go')]),
    (r'^text/go/', [name('test_go_text')]),
    (r'^serve\.py$', [file('tests/test_serve.py')]),
    (r'^primitives/php/|^dynamik/php\.py$', [backend('php')]),
    (r'^primitives/java|^dynamik/java(me)?\.py$|^dynamik/tokbin\.py$', [backend('java'), backend('javame'), backend('javashards'), name('test_java_text')]),
    (r'^text/java/v0text/', [name('test_java_text'), file('tests/test_java.py')]),
    (r'^text/java/', [file('tests/test_java.py'), name('test_java_text'), file('tests/test_emulator.py')]),
    (r'^text/c/|^text/gen_(unicode|specials)\.py$|^tests/text_fixtures\.py$', [file('tests/test_text.py'), file('tests/test_text_ports.py')]),
    (r'^models/configs/', [file('tests/test_configs.py'), file('tests/test_config.py')]),
    (r'^pytest\.ini$|^tests/(conftest|changed|test_runtime)\.py$|^models/|^training/|^dynamik/(build|layout|session|stdio|bundle|export|__init__|cpp)\.py$'
     r'|^(train|pack|chat)\.py$', [EVERYTHING]),
    (r'^tests/(test_\w+)\.py$', None),                                                                    # its own file, see select()
]


def selectors_for(path):
    for pattern, selectors in RULES:
        match = re.search(pattern, path)
        if not match:
            continue
        if selectors is None:
            return [file(path)]
        return selectors
    return [EVERYTHING]


def select(paths, nodeids):
    """The nodeids that the changed paths need (a subset of nodeids)."""
    chosen = set()
    for path in paths:
        for selector in selectors_for(path):
            chosen.update(n for n in nodeids if selector(n))
    return [n for n in nodeids if n in chosen]


def changed_paths(ref='HEAD'):
    """Paths that differ from ref, plus untracked files."""
    diff = subprocess.run(['git', 'diff', '--name-only', ref], capture_output=True, text=True)
    new = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard'], capture_output=True, text=True)
    if diff.returncode:
        raise RuntimeError(f'git diff {ref} failed: {diff.stderr.strip()}')
    return sorted(set(diff.stdout.split()) | set(new.stdout.split()))


def explain(paths):
    out = []
    for path in paths:
        selectors = selectors_for(path)
        out.append(f'  {path}: ' + ('nothing to run' if not selectors else 'everything' if EVERYTHING in selectors else 'its tests'))
    return out


if __name__ == '__main__':
    paths = changed_paths(sys.argv[1] if len(sys.argv) > 1 else 'HEAD')
    print('\n'.join(explain(paths)) or 'no changes')

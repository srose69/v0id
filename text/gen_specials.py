"""Writes the special tokens and the chat format constants of training/chatml.py into the text layers of C, Go, Java and JavaScript:
the block between `BEGIN GENERATED specials` and `END GENERATED specials` in each file (a test fails if one is out of date).

  python text/gen_specials.py            rewrite the blocks
  python text/gen_specials.py --check    exit 1 if a block differs from what would be written
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training import chatml as C  # noqa: E402

BEGIN, END = 'BEGIN GENERATED specials (text/gen_specials.py from training/chatml.py, do not edit)', 'END GENERATED specials'
EFFORT_NAMES = [e.upper() for e in C.EFFORTS]
ROLE_NAMES = [r.upper() for r in C.ROLES]
FORMAT = [('SYSTEM', 'system\nReasoning effort is set to '), ('ASSISTANT', 'assistant\n'), ('TOOL', 'tool\n'), ('NEWLINE', '\n'),
          ('TOOLS_HEAD', C.TOOLS_HEAD), ('TOOLS_MID', C.TOOLS_MID), ('TOOLS_EXAMPLE', C.TOOLS_EXAMPLE)]


def token_name(token):
    core = token.strip('<>|/').strip('|')
    return ('END_' if token.startswith('</') else '') + core.upper()


NAMES = [token_name(t) for t in C.SPECIAL_TOKENS]
assert len(set(NAMES)) == len(NAMES)
BANNED = C.banned_ids()


def camel(name):
    return ''.join(part.capitalize() for part in name.split('_'))


def c_block():
    lines = ['enum {']
    lines += [f'    V0T_{n} = {i},' for i, n in enumerate(NAMES)] + [f'    V0T_SPECIALS = {len(NAMES)}', '};']
    lines += ['enum { V0T_PAD = V0T_ENDOFTEXT, V0T_EOS = V0T_IM_END };',
              'enum { ' + ', '.join(f'V0T_ROLE_{r} = {i}' for i, r in enumerate(ROLE_NAMES)) + ' };',
              'enum { ' + ', '.join(f'V0T_EFFORT_{e} = {i}' for i, e in enumerate(EFFORT_NAMES)) + ' };',
              f'#define V0T_N_BANNED {len(BANNED)}',
              'static const int32_t V0T_BANNED[V0T_N_BANNED] = {' + ', '.join(map(str, BANNED)) + '};']
    lines += [f'#define V0T_FMT_{n} {json.dumps(s)}' for n, s in FORMAT]
    lines += ['#define V0T_EFFORTS {' + ', '.join(json.dumps(e) for e in C.EFFORTS) + '}']
    return '\n'.join(lines)


def go_group(items):
    """A const group the way gofmt writes it: the equal signs under each other."""
    width = max(len(name) for name, _ in items)
    return ['\t' + name.ljust(width) + ' = ' + value for name, value in items]


def go_block():
    # the second group of the first const block (PAD, EOS) is separated by a blank line, as gofmt wants for a different alignment run
    lines = ['const (']
    lines += go_group([(camel(n), str(i)) for i, n in enumerate(NAMES)] + [('Specials', str(len(NAMES)))])
    lines += ['', '\t// the names Qwen4 gives them'] + go_group([('PAD', camel('ENDOFTEXT')), ('EOS', camel('IM_END'))]) + [')', '', 'const (']
    lines += go_group([(f'Role{camel(r)}', str(i)) for i, r in enumerate(ROLE_NAMES)]) + [')', '', 'const (']
    lines += go_group([(f'Effort{camel(e)}', str(i)) for i, e in enumerate(EFFORT_NAMES)]) + [')', '', 'const (']
    lines += go_group([(f'fmt{camel(n)}', json.dumps(s)) for n, s in FORMAT]) + [')', '']
    lines += ['var efforts = []string{' + ', '.join(json.dumps(e) for e in C.EFFORTS) + '}', '',
              '// DefaultBanned is every special token a model may not emit: all but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call> and </tool_call>.',
              'var DefaultBanned = []int32{' + ', '.join(map(str, BANNED)) + '}']
    return '\n'.join(lines) + '\n'          # gofmt wants an empty line before the closing comment


def java_block():
    lines = [f'    public static final int {n} = {i};' for i, n in enumerate(NAMES)]
    lines += [f'    public static final int SPECIALS = {len(NAMES)}, PAD = ENDOFTEXT, EOS = IM_END;',
              '    public static final int ' + ', '.join(f'ROLE_{r} = {i}' for i, r in enumerate(ROLE_NAMES)) + ';',
              '    public static final int ' + ', '.join(f'EFFORT_{e} = {i}' for i, e in enumerate(EFFORT_NAMES)) + ';']
    lines += [f'    static final String FMT_{n} = {json.dumps(s)};' for n, s in FORMAT]
    lines += ['    static final String[] EFFORTS = {' + ', '.join(json.dumps(e) for e in C.EFFORTS) + '};',
              '    /** Every special token a model may not emit: all but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call> and </tool_call>. */',
              '    public static final int[] BANNED = {' + ', '.join(map(str, BANNED)) + '};']
    return '\n'.join(lines)


def js_block():
    lines = ['export const ' + ', '.join(f'{n} = {i}' for i, n in enumerate(NAMES)) + f', SPECIALS = {len(NAMES)}, PAD = ENDOFTEXT, EOS = IM_END;',
             'export const ' + ', '.join(f'ROLE_{r} = {i}' for i, r in enumerate(ROLE_NAMES)) + ';',
             'export const EFFORTS = [' + ', '.join(json.dumps(e) for e in C.EFFORTS) + '];',
             'export const FMT = {' + ', '.join(f'{n}: {json.dumps(s)}' for n, s in FORMAT) + '};',
             '// Every special token a model may not emit: all but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call> and </tool_call>.',
             'export const DEFAULT_BANNED = [' + ', '.join(map(str, BANNED)) + '];']
    return '\n'.join(lines)


# path -> (block text, comment opener, comment closer)
TARGETS = {
    'text/c/v0id_text.h': (c_block, '/* ', ' */'),
    'text/go/v0text/specials.go': (go_block, '// ', ''),
    'text/java/v0text/Tokenizer.java': (java_block, '    // ', ''),
    'text/js/v0text.js': (js_block, '// ', ''),
}


def replace_block(text, body, open_, close):
    begin, end = f'{open_}{BEGIN}{close}', f'{open_}{END}{close}'
    a, b = text.find(begin), text.find(end)
    if a < 0 or b < a:
        raise SystemExit(f'markers "{BEGIN}" / "{END}" not found')
    return text[:a] + begin + '\n' + body + '\n' + text[b:]


def main():
    check = '--check' in sys.argv
    stale = []
    for rel, (render, open_, close) in TARGETS.items():
        path = ROOT / rel
        old = path.read_text(encoding='utf-8')
        new = replace_block(old, render(), open_, close)
        if new != old:
            stale.append(rel)
            if not check:
                path.write_text(new, encoding='utf-8')
    if check and stale:
        print('out of date:', ', '.join(stale), '(run python text/gen_specials.py)')
        sys.exit(1)
    print('specials: ' + ('up to date' if check else f'{len(TARGETS)} files, {len(NAMES)} tokens'))


if __name__ == '__main__':
    main()

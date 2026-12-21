"""Reference data for the text-layer ports (Go, Java, JS, PHP): what the Python code and the C layer produce for a
fixed set of inputs. A port passes when it reproduces every entry."""
import base64
import ctypes
import json
import random

import numpy as np

from training import data as D
from . import test_text as T


def build(lib, trained, tok, seed=1):
    rng = random.Random(seed)
    texts = T.FIXED + T.CORPUS + list(T.random_strings(500, seed=seed))
    fixtures = {'tokenizer': trained.to_str(), 'encode': [[t, trained.encode(t, add_special_tokens=False).ids] for t in texts]}

    vocab = trained.get_vocab_size()
    decode = []
    for _ in range(300):
        ids = [rng.randrange(0, vocab) for _ in range(rng.randint(0, 12))]
        decode.append([ids, base64.b64encode(trained.decode(ids).encode()).decode()])
    for t in T.CORPUS:
        ids = trained.encode(t, add_special_tokens=False).ids
        decode.append([ids, base64.b64encode(t.encode()).decode()])
    fixtures['decode'] = decode

    words = T.CORPUS + ['ok', 'да', 'что?', 'a' * 90, 'привет ' * 30, '😀' * 25, '日本語' * 20, 'x']
    chats = []
    for _ in range(150):
        count = rng.randint(1, 6)
        roles = ['user' if (count - 1 - i) % 2 == 0 else 'assistant' for i in range(count)]
        messages = [{'assistant': roles[i] == 'assistant', 'text': ' '.join(rng.choice(words) for _ in range(rng.randint(1, 4)))} for i in range(count)]
        cap = rng.choice([5, 6, 8, 12, 20, 40, 100, 384])
        try:
            ids = D.encode_prompt([{'role': 'assistant' if m['assistant'] else 'user', 'content': m['text']} for m in messages], trained, cap)
        except ValueError:
            ids = None
        chats.append({'messages': messages, 'cap': cap, 'ids': ids})
    fixtures['chat'] = chats

    rngs = []
    for seed_ in (0, 1, 42, 2 ** 63 + 5):
        r = T.Rng()
        lib.v0t_rng_seed(ctypes.byref(r), seed_)
        rngs.append({'seed': str(seed_), 'next': [str(lib.v0t_rng_next(ctypes.byref(r))) for _ in range(20)]})
    fixtures['rng'] = rngs

    gen = np.random.default_rng(5)
    samples = []
    for temperature, top_p, top_k in [(0.8, 0.9, 40), (1.0, 1.0, 0), (0.5, 0.6, 10), (0.0, 0.9, 40), (1.3, 0.95, 200), (0.8, 0.5, 3)]:
        logits = (gen.standard_normal(300) * 2).astype(np.float32)
        logits[10] = logits[11] = logits.max() - 0.01                   # near ties
        banned = [0, 1, 2, 3, 5, 6]
        r = T.Rng()
        lib.v0t_rng_seed(ctypes.byref(r), 77)
        draws = [T.draw(lib, logits.tolist(), banned, temperature, top_p, top_k, r) for _ in range(300)]
        samples.append({'logits': logits.tolist(), 'banned': banned, 'temperature': temperature, 'top_p': top_p, 'top_k': top_k, 'seed': '77', 'draws': draws})
    ties = [float(i % 5) for i in range(300)]            # many exact ties: the lower ids must win at the top-k boundary
    for temperature, top_p, top_k in [(1.0, 1.0, 7), (0.7, 0.95, 40), (0.0, 1.0, 0)]:
        r = T.Rng()
        lib.v0t_rng_seed(ctypes.byref(r), 9)
        samples.append({'logits': ties, 'banned': [4], 'temperature': temperature, 'top_p': top_p, 'top_k': top_k, 'seed': '9',
                        'draws': [T.draw(lib, ties, [4], temperature, top_p, top_k, r) for _ in range(200)]})
    r = T.Rng()                                         # four equal tokens: the mass before the third is exactly 0.5
    lib.v0t_rng_seed(ctypes.byref(r), 8)
    samples.append({'logits': [1.0] * 4, 'banned': [], 'temperature': 1.0, 'top_p': 0.5, 'top_k': 0, 'seed': '8',
                    'draws': [T.draw(lib, [1.0] * 4, [], 1.0, 0.5, 0, r) for _ in range(200)]})
    fixtures['sample'] = samples
    return fixtures


def to_lines(fx):
    """The fixtures as tab-separated lines (strings in hex, floats as their bit patterns): what ports without a JSON parser read."""
    import struct
    bits = lambda x: format(struct.unpack('>I', struct.pack('>f', x))[0], '08x')
    csv = lambda xs: ','.join(str(x) for x in xs)
    lines = []
    for text, ids in fx['encode']:
        lines.append(f'ENC\t{text.encode().hex()}\t{csv(ids)}')
    for ids, b64 in fx['decode']:
        lines.append(f'DEC\t{csv(ids)}\t{base64.b64decode(b64).hex()}')
    for c in fx['chat']:
        lines.append(f"CHAT\t{c['cap']}\t{csv(c['ids']) if c['ids'] is not None else '-'}\t{csv(int(m['assistant']) for m in c['messages'])}\t"
                     + ','.join(m['text'].encode().hex() for m in c['messages']))
    for r in fx['rng']:
        lines.append(f"RNG\t{r['seed']}\t{','.join(r['next'])}")
    for s in fx['sample']:
        lines.append(f"SAMPLE\t{bits(s['temperature'])}\t{bits(s['top_p'])}\t{s['top_k']}\t{s['seed']}\t{','.join(bits(x) for x in s['logits'])}\t"
                     f"{csv(s['banned'])}\t{csv(s['draws'])}")
    return '\n'.join(lines) + '\n'

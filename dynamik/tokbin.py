"""tokenizer.json -> tokenizer.bin: the byte-level BPE tokenizer in a form a feature phone can read without a JSON parser or
string hashing: the ids of the merges, the bytes of every token and the Unicode ranges of \\p{L} and \\p{N}.

All integers are big endian (java.io.DataInputStream order):
  int magic 'V0TB' | int nvocab | int nmerges | 256 x int byte_id
  nvocab x (uint16 length, bytes)      length 0xFFFF = special token, no bytes
  nmerges x (int a, int b, int c)      merge rank = index; a b -> c
  int nL, nL x (int lo, int hi) | int nN, nN x (int lo, int hi)
"""
import json
import struct
import sys
import unicodedata

MAGIC = 0x56305442


def unicode_ranges(prefix):
    out, start, last = [], None, None
    for cp in range(sys.maxunicode + 1):
        if unicodedata.category(chr(cp)).startswith(prefix):
            if start is None:
                start = cp
            last = cp
        elif start is not None:
            out.append((start, last))
            start = None
    if start is not None:
        out.append((start, last))
    return out


def byte_tables():
    to_cp, from_cp, n = [], {}, 0
    for b in range(256):
        plain = 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255
        cp = b if plain else 256 + n
        n += 0 if plain else 1
        to_cp.append(cp)
        from_cp[cp] = b
    return to_cp, from_cp


def tokenizer_bin(tokenizer_json):
    data = json.loads(tokenizer_json) if isinstance(tokenizer_json, str) else tokenizer_json
    vocab, merges = data['model']['vocab'], data['model']['merges']
    n_vocab = max(vocab.values()) + 1
    to_cp, from_cp = byte_tables()
    special = {a['id'] for a in data.get('added_tokens', []) if a.get('special')} | set(range(7))
    tokens = [None] * n_vocab
    for spelling, token_id in vocab.items():
        if token_id in special or any(ord(ch) not in from_cp for ch in spelling):
            continue
        tokens[token_id] = bytes(from_cp[ord(ch)] for ch in spelling)
    byte_id = [vocab[chr(cp)] for cp in to_cp]
    triples, seen = [], set()
    for merge in merges:
        a, b = merge if isinstance(merge, list) else merge.split(' ')
        if a not in vocab or b not in vocab or a + b not in vocab or (vocab[a], vocab[b]) in seen:
            continue
        seen.add((vocab[a], vocab[b]))
        triples.append((vocab[a], vocab[b], vocab[a + b]))
    out = [struct.pack('>iii', MAGIC, n_vocab, len(triples)), struct.pack('>256i', *byte_id)]
    for raw in tokens:
        out.append(struct.pack('>H', 0xFFFF) if raw is None else struct.pack('>H', len(raw)) + raw)
    out.extend(struct.pack('>iii', *t) for t in triples)
    for prefix in ('L', 'N'):
        ranges = unicode_ranges(prefix)
        out.append(struct.pack('>i', len(ranges)))
        out.extend(struct.pack('>ii', lo, hi) for lo, hi in ranges)
    return b''.join(out)

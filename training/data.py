"""Corpora, tokenizer and examples for pretraining (--pt) and SFT (--sft).

Plain sources: ``.txt``/``.md`` (documents separated by blank lines), ``.jsonl`` ({"text": ...} per line for PT,
{"messages": [{"role", "content"}, ...]} ending with an assistant message for SFT), or a
directory of those. With ``tgx=True`` the sources are Telegram Desktop JSON exports instead.
"""
import collections
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ['<pad>', '<unk>', '<bos>', '<sep>', '<eos>', '<user>', '<assistant>']
PAD, UNK, BOS, SEP, EOS, USER, ASSISTANT = range(len(SPECIAL_TOKENS))
SOURCE_SUFFIXES = ('.txt', '.md', '.jsonl', '.json')


# ---------------------------------------------------------------------------- tokenizer
def train_tokenizer(texts, vocab_size):
    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError('vocab_size must fit the byte alphabet and the special tokens')
    tokenizer = Tokenizer(models.BPE(unk_token='<unk>'))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=SPECIAL_TOKENS))
    return load_tokenizer(tokenizer)


def load_tokenizer(source):
    tokenizer = source if isinstance(source, Tokenizer) else Tokenizer.from_file(str(source))
    if [tokenizer.token_to_id(s) for s in SPECIAL_TOKENS] != list(range(len(SPECIAL_TOKENS))):
        raise ValueError(f'tokenizer must have {SPECIAL_TOKENS} as ids 0..{len(SPECIAL_TOKENS) - 1}')
    # Chat text containing a literal "<eos>" must not inject control tokens.
    tokenizer.encode_special_tokens = True
    return tokenizer


# ---------------------------------------------------------------------------- sources
def source_files(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob('*') if p.suffix in SOURCE_SUFFIXES))
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    if not files:
        raise ValueError(f'no sources found in {list(map(str, paths))}')
    return files


def load_tg_messages(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.split('\n') if line.strip()]   # not splitlines(): JSON allows U+2028 & co inside strings
    if isinstance(data, dict):
        data = data.get('messages', [data])
    if not isinstance(data, list) or not all(isinstance(m, dict) for m in data):
        raise ValueError(f'{path}: expected a Telegram export (object with "messages", array or JSONL)')
    return data


def tg_text(message):
    text = message.get('text', '')
    if isinstance(text, list):
        text = ''.join(part if isinstance(part, str) else part.get('text', '') for part in text)
    return text.replace('\r\n', '\n').replace('\r', '\n').strip() if isinstance(text, str) else ''


def tg_is_text(message):
    return message.get('type') == 'message' and bool(message.get('from_id')) and bool(tg_text(message))


def pt_documents(paths, tgx=False):
    """Plain texts in source order (tgx: text messages, chronological, exact duplicates dropped)."""
    files = source_files(paths)
    if tgx:
        rows = []
        for path in files:
            rows.extend((m.get('date_unixtime', m.get('date', '')), tg_text(m))
                        for m in load_tg_messages(path) if tg_is_text(m))
        rows.sort(key=lambda r: str(r[0]).zfill(20))
        seen, texts = set(), []
        for _, text in rows:
            if text not in seen:
                seen.add(text)
                texts.append(text)
        return texts
    texts = []
    for path in files:
        if path.suffix == '.jsonl':
            for line in path.read_text(encoding='utf-8').split('\n'):
                if line.strip():
                    row = json.loads(line)
                    text = row.get('text') or '\n'.join(m['content'] for m in row.get('messages', []))
                    if text.strip():
                        texts.append(text.strip())
        elif path.suffix in ('.txt', '.md'):
            texts.extend(t.strip() for t in re.split(r'\n\s*\n', path.read_text(encoding='utf-8'))
                         if t.strip())
        else:
            raise ValueError(f'{path}: use .txt/.jsonl, or pass --tgx for Telegram JSON exports')
    return texts


def pair_key(messages):
    return tuple((m['role'], ' '.join(unicodedata.normalize('NFKC', m['content']).casefold().split()))
                 for m in messages)


def tg_dialogue_rows(raw, target_id, context_messages=6):
    """[(time key, messages)]: threads ending with a reply by `target_id` (the assistant); every other sender,
    including other targets, is a user. Context is the explicit reply-to ancestor chain, never adjacent
    unrelated messages."""
    ordered = sorted(raw, key=lambda m: (int(m.get('date_unixtime', 0)), int(m['id'])))
    by_id = {m['id']: (i, m) for i, m in enumerate(ordered)}
    if len(by_id) != len(ordered):
        raise ValueError('duplicate message ids; supply one chat export at a time')
    rows, seen = [], set()
    for position, reply in enumerate(ordered):
        if (reply.get('from_id') != target_id or not tg_is_text(reply)
                or any(k in reply for k in ('forwarded_from', 'forwarded_from_id', 'via_bot'))):
            continue
        parent = by_id.get(reply.get('reply_to_message_id'))
        if parent is None or parent[0] >= position or not tg_is_text(parent[1]) \
                or parent[1]['from_id'] == target_id:
            continue
        ancestors, cursor, cursor_position = [], reply, position
        while len(ancestors) < context_messages:
            ancestor = by_id.get(cursor.get('reply_to_message_id'))
            if ancestor is None or ancestor[0] >= cursor_position:
                break
            cursor_position, cursor = ancestor
            if not tg_is_text(cursor):
                break
            ancestors.append(cursor)
        ancestors.reverse()
        messages = [{'role': 'assistant' if m['from_id'] == target_id else 'user', 'content': tg_text(m)}
                    for m in ancestors] + [{'role': 'assistant', 'content': tg_text(reply)}]
        key = pair_key(messages)
        if key not in seen:
            seen.add(key)
            rows.append(((int(reply.get('date_unixtime', 0)), int(reply['id'])), messages))
    return rows


def extract_tg_dialogues(raw, target_id, context_messages=6):
    return [messages for _, messages in tg_dialogue_rows(raw, target_id, context_messages)]


def rank_tg_senders(raw, context_messages=6, top=None, min_replies=20):
    """Senders (people, not channels) with at least `min_replies` text replies, most trainable dialogues first."""
    replies = collections.Counter(m.get('from_id') for m in raw
                                  if tg_is_text(m) and 'reply_to_message_id' in m and m['from_id'].startswith('user'))
    candidates = [s for s, n in replies.most_common(60) if n >= min_replies]
    ranked = sorted(((len(tg_dialogue_rows(raw, s, context_messages)), s) for s in candidates), reverse=True)
    return [s for count, s in ranked if count][:top]


def sft_dialogues(paths, tgx=False, target_id=None, context_messages=6, top=None):
    """SFT dialogues. With `tgx`, `target_id` is one from_id or a list of them (one example per reply of each, from
    that person's side), or `top=N` takes the N most trainable people of every export; all in time order."""
    files = source_files(paths)
    rows = []
    if tgx:
        targets = list(dict.fromkeys([target_id] if isinstance(target_id, str) else list(target_id or [])))
        if not targets and not top:
            raise ValueError('--tgx with --sft needs --tgx-target FROM_ID [FROM_ID ...] (or --tgx-top N): the senders the '
                             'model should imitate; list them with: python -m training.tgx EXPORT.json')
        keyed = []
        for path in files:
            raw = load_tg_messages(path)
            chosen = targets + [s for s in (rank_tg_senders(raw, context_messages, top) if top else []) if s not in targets]
            for sender in chosen:
                keyed.extend(tg_dialogue_rows(raw, sender, context_messages))
        keyed.sort(key=lambda row: row[0])
        rows = [messages for _, messages in keyed]
    else:
        for path in files:
            for line in path.read_text(encoding='utf-8').split('\n'):
                if line.strip():
                    messages = json.loads(line)['messages']
                    if len(messages) < 2 or messages[-1]['role'] != 'assistant':
                        raise ValueError(f'{path}: every row needs messages ending with an assistant reply')
                    rows.append(messages)
    if len(rows) < 14:
        raise ValueError(f'need at least 14 dialogues for train/validation/test splits, found {len(rows)}')
    return rows


# ---------------------------------------------------------------------------- chat format
def encode_prompt(messages, tokenizer, max_context_tokens=384):
    """BOS (ROLE text SEP)* ASSISTANT, newest messages kept when the cap is hit."""
    if max_context_tokens < 5:
        raise ValueError('context cap must be >= 5')
    if not messages or messages[-1]['role'] != 'user':
        raise ValueError('context must end with a user message')
    segments, remaining = [], max_context_tokens - 2
    for message in reversed(messages):
        role = message['role']
        if role not in ('user', 'assistant') or not message['content'].strip():
            raise ValueError('messages need role user/assistant and non-empty text')
        content = tokenizer.encode(message['content'], add_special_tokens=False).ids
        if len(content) + 2 > remaining:
            if segments:
                break
            content = content[-(remaining - 2):]   # keep the end of a long immediate parent
            while content:                          # ...at a UTF-8 boundary
                decoded = tokenizer.decode(content)
                if '�' not in decoded or '�' in message['content']:
                    break
                content = content[1:]
            if not content:
                raise ValueError('context cap too small to fit a character')
        segments.append([USER if role == 'user' else ASSISTANT] + content + [SEP])
        remaining -= len(segments[-1])
    prompt = [BOS]
    for segment in reversed(segments):
        prompt.extend(segment)
    return prompt + [ASSISTANT]


def encode_dialogue(messages, tokenizer, context_cap):
    reply = tokenizer.encode(messages[-1]['content'], add_special_tokens=False).ids
    if not reply:
        return None
    return encode_prompt(messages[:-1], tokenizer, context_cap), reply + [EOS]


# ---------------------------------------------------------------------------- datasets
class Examples:
    """Sequence of (ids, n_context): ids[:-1] are inputs, ids[n_context:] are supervised."""
    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, index):
        raise NotImplementedError

    @property
    def description(self):
        return {}


class TokenBlocks(Examples):
    """Consecutive next-token windows of a token stream, including the final short window."""
    def __init__(self, tokens, block_size):
        if block_size < 1 or len(tokens) < 2:
            raise ValueError('need block_size >= 1 and at least two tokens')
        self.tokens, self.block_size = tokens, block_size

    def __len__(self):
        return math.ceil((len(self.tokens) - 1) / self.block_size)

    def __getitem__(self, index):
        start = index * self.block_size
        return self.tokens[start:start + self.block_size + 1].tolist(), 1

    @property
    def description(self):
        return {'tokens': int(len(self.tokens)), 'blocks': len(self), 'block_size': self.block_size}


class Dialogues(Examples):
    def __init__(self, rows):
        self.rows = rows  # (prompt ids, reply ids)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        prompt, reply = self.rows[index]
        return prompt + reply, len(prompt)

    @property
    def description(self):
        return {'dialogues': len(self.rows), 'reply_tokens': sum(len(r) for _, r in self.rows)}


def encode_stream(texts, tokenizer):
    dtype = np.uint16 if tokenizer.get_vocab_size() <= 65536 else np.uint32
    out = []
    for start in range(0, len(texts), 1024):
        for encoding in tokenizer.encode_batch(texts[start:start + 1024], add_special_tokens=False):
            out.append(np.array([BOS, *encoding.ids, EOS], dtype=dtype))
    return np.concatenate(out)


def split_documents(texts, validation_fraction):
    if len(texts) < 2:
        raise ValueError('need at least two documents')
    cut = max(1, min(len(texts) - 1, int(len(texts) * (1 - validation_fraction))))
    return texts[:cut], texts[cut:]


def split_dialogues(rows, validation_fraction=.075, test_fraction=.075):
    """Chronological by input order: the newest dialogues are validation and test."""
    cut = int(len(rows) * (1 - validation_fraction - test_fraction))
    cut2 = cut + (len(rows) - cut) // 2
    return rows[:cut], rows[cut:cut2], rows[cut2:]


def encode_dialogues(rows, tokenizer, context_cap):
    encoded = [pair for pair in (encode_dialogue(m, tokenizer, context_cap) for m in rows) if pair]
    return Dialogues(encoded)


def message_texts(rows):
    return (m['content'] for messages in rows for m in messages)


def collate(examples, device='cpu'):
    """-> inputs, valid-token mask, labels (-100 where unsupervised)."""
    length = max(len(ids) - 1 for ids, _ in examples)
    inputs = torch.full((len(examples), length), PAD, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    valid = torch.zeros_like(inputs, dtype=torch.bool)
    for i, (ids, n_context) in enumerate(examples):
        size = len(ids) - 1
        inputs[i, :size] = torch.as_tensor(ids[:-1])
        labels[i, n_context - 1:size] = torch.as_tensor(ids[n_context:])
        valid[i, :size] = True
    return tuple(t.to(device) for t in (inputs, valid, labels))


def shuffled_batches(dataset, batch_size, rng, bucket=False):
    """One epoch of index batches. ``bucket`` groups similar lengths inside random pools of 50
    batches, so dialogues are not padded to the longest one while order stays random."""
    order = list(range(len(dataset)))
    rng.shuffle(order)
    if bucket:
        pool, batches = batch_size * 50, []
        for start in range(0, len(order), pool):
            part = sorted(order[start:start + pool], key=lambda i: len(dataset[i][0]))
            batches.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
        rng.shuffle(batches)
        return batches
    return [order[j:j + batch_size] for j in range(0, len(order), batch_size)]

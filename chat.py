#!/usr/bin/env python3
"""Chat / completion on a .srs bundle (see pack.py). No torch: numpy + tokenizers + a compiler.

  chat.py MODEL.srs                      interactive (chat for SFT models, raw text for PT)
  chat.py MODEL.srs --message "hi"       one reply            --messages-file chat.json
  chat.py MODEL.srs --prompt "text"      raw continuation     --bench   speed   --info   model
  chat.py MODEL.srs --export DIR         libv0id.so + weights.bin + v0id.h: embed in any language

The bundle's config.json is turned into kernels specialized for that model by dynamik/<backend>.py
(layers unrolled, sizes baked in), compiled once and cached in .v0id_kernels/ next to the bundle.
Backends: cpp (default; AVX2/FMA, all cores, NVFP4/fp16/fp32 read directly), cuda, rust.
Inference keeps a KV cache and reuses the prompt prefix shared with the previous turn.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from tokenizers import Tokenizer

from dynamik import BACKENDS, create
from dynamik.bundle import as_namespace, load_bundle
from dynamik.session import ContextFull
from models.config import config_from_dict

SPECIAL_TOKENS = ['<pad>', '<unk>', '<bos>', '<sep>', '<eos>', '<user>', '<assistant>']
PAD, UNK, BOS, SEP, EOS, USER, ASSISTANT = range(7)


def encode_prompt(messages, tokenizer, max_context_tokens):
    """BOS (ROLE text SEP)* ASSISTANT, newest messages kept when the cap is hit."""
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
            content = content[-(remaining - 2):]
            while content:
                decoded = tokenizer.decode(content)
                if '�' not in decoded or '�' in message['content']:
                    break
                content = content[1:]
        segments.append([USER if role == 'user' else ASSISTANT] + content + [SEP])
        remaining -= len(segments[-1])
    prompt = [BOS]
    for segment in reversed(segments):
        prompt.extend(segment)
    return prompt + [ASSISTANT]


def sample(logits, banned, temperature, top_p, top_k, rng):
    logits = logits.copy()
    logits[banned] = -np.inf
    if temperature == 0:
        return int(logits.argmax())
    logits /= temperature
    cand = np.argpartition(-logits, top_k - 1)[:top_k] if 0 < top_k < logits.size else np.arange(logits.size)
    cand = cand[np.argsort(-logits[cand])]
    z = logits[cand].astype(np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    keep = (np.cumsum(p) - p) < top_p
    cand, p = cand[keep], p[keep]
    return int(rng.choice(cand, p=p / p.sum()))


class Streamer:
    """Incremental detokenizer that never emits half a UTF-8 character."""
    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.prefix, self.read = tokenizer, [], 0, 0

    def push(self, token):
        self.ids.append(token)
        old = self.tokenizer.decode(self.ids[self.prefix:self.read])
        new = self.tokenizer.decode(self.ids[self.prefix:])
        if len(new) > len(old) and not new.endswith('�'):
            self.prefix, self.read = self.read, len(self.ids)
            return new[len(old):]
        return ''

    def flush(self):
        old = self.tokenizer.decode(self.ids[self.prefix:self.read])
        return self.tokenizer.decode(self.ids[self.prefix:])[len(old):]


def generate(session, tokenizer, prompt, max_new, temperature, top_p, top_k, rng, on_text=None):
    banned = [i for i in range(len(SPECIAL_TOKENS)) if i != EOS]
    start = time.perf_counter()
    logits, reused = session.prefill(prompt)
    prefill_s = time.perf_counter() - start
    stream, generated, reason = Streamer(tokenizer), [], 'max_new_tokens'
    start = time.perf_counter()
    try:
        for step in range(max_new):
            if not np.isfinite(logits).all():
                raise FloatingPointError('nonfinite generation logits')
            token = sample(logits, banned, temperature, top_p, top_k, rng)
            if token == EOS:
                reason = 'eos'
                break
            generated.append(token)
            text = stream.push(token)
            if on_text and text:
                on_text(text)
            if step + 1 < max_new:
                logits = session.run([token])
    except ContextFull:
        reason = 'context'
    if on_text and (tail := stream.flush()):
        on_text(tail)
    decode_s = time.perf_counter() - start
    return {'reply': tokenizer.decode(generated), 'token_ids': generated, 'stop_reason': reason,
            'prompt_tokens': len(prompt), 'reused_tokens': reused, 'prefill_ms': prefill_s * 1e3,
            'decode_ms': decode_s * 1e3, 'decode_tok_s': len(generated) / decode_s if decode_s else 0.}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle')
    what = parser.add_mutually_exclusive_group()
    what.add_argument('--message', help='one user message (chat models)')
    what.add_argument('--messages-file', help='JSON array of messages ending with a user message')
    what.add_argument('--prompt', help='raw text continuation')
    what.add_argument('--bench', action='store_true')
    what.add_argument('--info', action='store_true')
    what.add_argument('--export', metavar='DIR', help='write libv0id.so + weights.bin + v0id.h + config for embedding')
    parser.add_argument('--backend', choices=BACKENDS, default='cpp')
    parser.add_argument('--threads', type=int, help='CPU threads (default: min(cores, 8))')
    parser.add_argument('--shards', type=int, default=2, help='javashards: split the model into up to this many shards')
    parser.add_argument('--provision', action='store_true', help='javashards export: keep the weights out of the JARs, send them over the network once')
    parser.add_argument('--rebuild', action='store_true', help='regenerate and recompile the kernels')
    parser.add_argument('--tokens', type=int)
    parser.add_argument('--temperature', type=float, default=.8)
    parser.add_argument('--top-p', type=float, default=.9)
    parser.add_argument('--top-k', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--stats', action='store_true')
    args = parser.parse_args()

    t0 = time.perf_counter()
    meta, config, state, tokenizer_json = load_bundle(args.bundle)
    cfg = config_from_dict(config)
    tokenizer = Tokenizer.from_str(tokenizer_json)
    tokenizer.encode_special_tokens = True
    if args.info:
        print(json.dumps({**meta, 'layers': len(cfg.layers), 'context_len': cfg.context_len, 'rope': config['rope'],
                          'residual': config['residual'], 'vocab_size': cfg.vocab_size, 'dim': cfg.dim}, indent=1))
        return
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    if args.export and args.backend == 'javashards':
        from dynamik.export import export_shards
        print(export_shards(cfg, state, meta, tokenizer_json, args.export, args.shards, args.provision))
        return
    session = create(args.backend, cfg, state, args.bundle, threads=args.threads, rebuild=args.rebuild, shards=args.shards)
    del state
    t_build = time.perf_counter() - t0
    if args.stats or args.bench:
        print(f'[{args.backend}: load {t_load:.2f}s | kernels {t_build:.2f}s | {meta["name"]} {meta["dtype"]} '
              f'stage={meta["stage"]} step={meta["step"]} context={cfg.context_len}]', file=sys.stderr)
    if args.export:
        from dynamik.export import export_runtime
        print(export_runtime(session, cfg, meta, tokenizer_json, args.export, args.backend))
        return
    chat = meta['stage'] == 'sft'
    context_cap = min(meta.get('context_cap') or 384, cfg.context_len // 2)
    reply_cap = meta.get('reply_cap') or 256
    limit = args.tokens or reply_cap
    rng = np.random.default_rng(args.seed)

    if args.bench:
        for n in (64, 256):
            session.reset()
            prompt = [BOS] + [int(t) for t in rng.integers(7, cfg.vocab_size, n - 1)]
            r = generate(session, tokenizer, prompt, 64, 0., 1., 0, rng)
            print(f'prompt {n:4d}: prefill {r["prefill_ms"]:7.1f} ms ({n / r["prefill_ms"] * 1e3:7.0f} tok/s)'
                  f' | decode {r["decode_tok_s"]:7.1f} tok/s ({r["decode_ms"] / max(1, len(r["token_ids"])):.2f} ms/tok)')
        return

    def one_shot(prompt):
        result = generate(session, tokenizer, prompt, limit, args.temperature, args.top_p, args.top_k, rng,
                          None if args.json else lambda s: print(s, end='', flush=True))
        print(json.dumps(result, ensure_ascii=False) if args.json else '')
        if args.stats:
            print(f'[prompt {result["prompt_tokens"]} (reused {result["reused_tokens"]}) | prefill '
                  f'{result["prefill_ms"]:.0f} ms | {len(result["token_ids"])} tokens at '
                  f'{result["decode_tok_s"]:.1f} tok/s | {result["stop_reason"]}]', file=sys.stderr)
        return result

    raw = lambda text: [BOS] + tokenizer.encode(text, add_special_tokens=False).ids
    if args.message or args.messages_file:
        if not chat:
            parser.error('not an SFT model; use --prompt for raw continuation')
        messages = (json.loads(open(args.messages_file, encoding='utf-8').read())
                    if args.messages_file else [{'role': 'user', 'content': args.message}])
        one_shot(encode_prompt(messages, tokenizer, context_cap))
    elif args.prompt is not None:
        one_shot(raw(args.prompt))
    else:
        history = []
        print(f'{"chat" if chat else "raw completion"} | /reset | empty line or Ctrl-D quits', file=sys.stderr)
        while True:
            try:
                line = input('> ').strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                break
            if line == '/reset':
                history = []
                continue
            if chat:
                history.append({'role': 'user', 'content': line})
                history.append({'role': 'assistant', 'content': one_shot(
                    encode_prompt(history, tokenizer, context_cap))['reply']})
            else:
                one_shot(raw(line))


if __name__ == '__main__':
    main()

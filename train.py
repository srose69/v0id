#!/usr/bin/env python3
"""Train a v0id model: --pt (next-token pretraining on text) or --sft (full-reply dialogues).

  python train.py --pt corpus/ --config models/configs/v0id-33m.yaml
  python train.py --sft dialogues.jsonl --init runs/pt-.../best.pt
  python train.py --pt export.json --tgx                      # Telegram export as a corpus
  python train.py --sft export.json --tgx --tgx-target user123 # replies by that sender
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from models import build_model, config_to_dict, load_config
from models.config import train_section
from training import data as D
from training.logging import RunLogger
from training.optim import OPTIMIZERS, build_optimizer

FORMAT = 'v0id-ckpt-v1'
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'models/configs/v0id-33m.yaml'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pt', nargs='+', metavar='PATH', help='text sources for pretraining: .txt .md .jsonl .parquet .arrow, a directory, or hf:owner/name[/FILE] streamed from the Hugging Face Hub')
    mode.add_argument('--sft', nargs='+', metavar='PATH', help='dialogue sources for SFT: .jsonl .parquet .arrow, a directory, or hf:owner/name[/FILE]')
    p.add_argument('--tgx', action='store_true', help='sources are Telegram Desktop JSON exports')
    p.add_argument('--tgx-target', nargs='+', metavar='FROM_ID',
                   help='--sft --tgx: from_id of every sender the model imitates (see: python -m training.tgx EXPORT.json)')
    p.add_argument('--tgx-top', type=int, metavar='N', help='--sft --tgx: also take the N most trainable people of each export')
    p.add_argument('--tgx-context', type=int, default=6, help='reply-chain messages kept as context')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='model YAML')
    p.add_argument('--init', type=Path, help='start from the weights of a checkpoint (its config and tokenizer win)')
    p.add_argument('--tokenizer', type=Path, help='tokenizer.json; default: trained on the training split')
    p.add_argument('--vocab-size', type=int, help='tokenizer size when training one (default: config vocab_size)')
    p.add_argument('--out', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=4, help='microbatch')
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--context-len', type=int, help='a new context_len for the model (with --init: stretch a trained model; pair it with --rope-factor so that '
                   'context_len / factor stays the length it was trained at)')
    p.add_argument('--rope-factor', type=float, help='a new YaRN factor (the model needs rope: {type: yarn}); original_max_len resolves to context_len / factor')
    p.add_argument('--limit', type=int, metavar='N', help='the first N rows of every .jsonl, .parquet, .arrow or hf: source (a streamed dataset needs it: it is read into memory)')
    p.add_argument('--text-column', default='text', help='--pt: the column of a table or a stream with the text')
    p.add_argument('--fim-rate', type=float, default=0., help='--pt: share of documents rewritten as fill-in-the-middle (prefix-suffix-middle)')
    p.add_argument('--block-size', type=int, help='--pt window in tokens (default: the length the model is trained at: '
                   'yarn original_max_len, else min(512, context_len))')
    p.add_argument('--block-stride', type=int, help='--pt: a window every this many tokens (default: --block-size, no overlap). A small stride gives a small corpus '
                   'many windows, so the model learns the text, not "block number k" (tens of tokens for a corpus of tens of thousands)')
    p.add_argument('--context-tokens', type=int, help='--sft prompt cap in tokens (default: min(384, context_len / 2))')
    p.add_argument('--validation-fraction', type=float, default=.02)
    p.add_argument('--optim', choices=OPTIMIZERS, default='adamw')
    p.add_argument('--lr', type=float, help='AdamW/AdamWQAT lr (default 1e-3, or 1e-4 with --init)')
    p.add_argument('--muon-lr', type=float, default=.02)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--qat-scale', choices=('ue5m3', 'e4m3'), help='NVFP4 block-scale format (adamwqat)')
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--eval-examples', type=int, default=256, help='validation examples per evaluation (0 = all)')
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--log-json', action='store_true')
    # the `train:` section of the model YAML supplies defaults (a flag on the command line wins)
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    section = train_section(early.parse_known_args()[0].config)
    allowed = {a.dest for a in p._actions} - {'help', 'pt', 'sft', 'tgx', 'tgx_target', 'tgx_top', 'tgx_context', 'config', 'init', 'tokenizer',
                                               'vocab_size', 'out', 'device', 'log_json', 'limit', 'text_column'}
    if set(section) - allowed:
        p.error(f'train: unknown keys {sorted(set(section) - allowed)}; allowed: {sorted(allowed)}')
    p.set_defaults(**section)
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.grad_accum, args.eval_every, args.log_every, args.threads) < 1 \
            or not 0 <= args.warmup < args.steps or args.patience < 0:
        p.error('invalid training settings; require 0 <= warmup < steps and positive sizes')
    if args.lr is None:
        args.lr = 1e-4 if args.init else 1e-3
    return args


def learning_rate_factor(step, steps, warmup):
    if warmup and step <= warmup:
        return step / warmup
    progress = min(1., (step - warmup) / max(1, steps - warmup))
    return .1 + .9 * .5 * (1 + math.cos(math.pi * progress))


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.pt.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def sequence_loss(logits, labels, reduction='mean'):
    valid = labels != -100
    return F.cross_entropy(logits[valid], labels[valid], reduction=reduction)


def backward_microbatches(model, dataset, microbatches, device):
    """Accumulate the exact supervised-token mean, not a mean of unequal batch means."""
    total = sum(D.target_count(*dataset[i]) for batch in microbatches for i in batch)
    loss_sum = torch.zeros((), device=device)
    for batch in microbatches:
        examples = [dataset[i] for i in batch]
        inputs, valid, labels = D.collate(examples, device)
        loss = sequence_loss(model(inputs, valid), labels)
        if not torch.isfinite(loss).item():
            raise FloatingPointError('nonfinite loss')
        tokens = sum(D.target_count(ids, n) for ids, n in examples)
        (loss * (tokens / total)).backward()
        loss_sum += loss.detach() * tokens
    return loss_sum, total


@torch.inference_mode()
def evaluate(model, dataset, batch_size, device, limit=0):
    model.eval()
    indices = list(range(len(dataset)))
    if limit and limit < len(indices):
        indices = indices[::max(1, len(indices) // limit)][:limit]
    indices.sort(key=lambda i: len(dataset[i][0]))
    totals = torch.zeros(3, device=device, dtype=torch.float64)
    for start in range(0, len(indices), batch_size):
        inputs, valid, labels = D.collate([dataset[i] for i in indices[start:start + batch_size]], device)
        logits = model(inputs, valid)
        supervised = labels != -100
        totals[0] += sequence_loss(logits, labels, 'sum').double()
        totals[1] += ((logits.argmax(-1) == labels) & supervised).sum()
        totals[2] += supervised.sum()
    loss, correct, tokens = totals.cpu().tolist()
    nll = loss / tokens
    return {'nll': nll, 'perplexity': math.exp(min(nll, 80)), 'top1': correct / tokens, 'tokens': int(tokens)}


def load_init(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError(f"{path}: not a v0id checkpoint (format {checkpoint.get('format')!r})")
    return checkpoint, load_config(checkpoint['config'])


def main():
    args = parse_args()
    stage = 'pt' if args.pt else 'sft'
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(device)

    init, tokenizer, config = None, None, None
    if args.init:
        init, config = load_init(args.init)
        tokenizer = D.load_tokenizer(Tokenizer.from_str(init['tokenizer_json']))
        if args.tokenizer and json.loads(args.tokenizer.read_text()) != json.loads(tokenizer.to_str()):
            raise ValueError('--tokenizer differs from the init checkpoint tokenizer; token ids would not transfer')
    elif args.tokenizer:
        tokenizer = D.load_tokenizer(args.tokenizer)
    if config is None:
        config = load_config(args.config)
    if args.context_len or args.rope_factor:                  # stretch the context: YaRN rescales the positions the model was trained at
        stretched = config_to_dict(config)
        if args.rope_factor:
            if stretched['rope']['type'] != 'yarn':
                raise ValueError('--rope-factor needs a model with rope: {type: yarn}')
            stretched['rope'] = {**stretched['rope'], 'factor': args.rope_factor}
        if args.context_len:
            stretched['context_len'] = args.context_len
        config = load_config(stretched)

    # ---- data (tokenizer is trained on the training split only)
    trained_len = config.rope.original_max_len if config.rope.type == 'yarn' else min(512, config.context_len)
    block_size = args.block_size or trained_len
    if block_size > config.context_len:
        raise ValueError(f'--block-size {block_size} exceeds the model context_len {config.context_len}')
    context_cap = args.context_tokens or min(384, config.context_len // 2)
    if stage == 'pt':
        train_texts, val_texts = D.split_documents(D.pt_documents(args.pt, args.tgx, args.limit, args.text_column), args.validation_fraction)
        tokenizer = tokenizer or D.train_tokenizer(train_texts, args.vocab_size or config.vocab_size)
        train = D.TokenBlocks(D.encode_stream(train_texts, tokenizer, args.fim_rate, args.seed), block_size, args.block_stride)
        validation = D.TokenBlocks(D.encode_stream(val_texts, tokenizer), block_size)
        test, reply_cap = None, None
    else:
        rows = D.sft_dialogues(args.sft, args.tgx, args.tgx_target, args.tgx_context, args.tgx_top, args.limit)
        train_rows, val_rows, test_rows = D.split_dialogues(rows)
        tokenizer = tokenizer or D.train_tokenizer(D.message_texts(train_rows), args.vocab_size or config.vocab_size)
        train, validation, test = (D.encode_dialogues(r, tokenizer, config.context_len)       # whole conversations, cut at the context
                                   for r in (train_rows, val_rows, test_rows))
        if not len(train) or not len(validation):
            raise ValueError(f'too few conversations fit the model context ({config.context_len} tokens): {len(train)} for training, {len(validation)} '
                             'for validation. The system turn and the first reply need room: raise context_len or shorten the data')
        reply_cap = min(max(ds.longest_reply for ds in (train, validation, test) if len(ds)), config.context_len - context_cap)
    if tokenizer.get_vocab_size() != config.vocab_size:
        if init is not None:
            raise ValueError('checkpoint vocabulary and tokenizer sizes differ')
        config = load_config(config, vocab_size=tokenizer.get_vocab_size())

    output = args.out or Path('runs') / f"{stage}-{config.name}-{datetime.now():%Y%m%d-%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    tokenizer.save(str(output / 'tokenizer.json'))
    (output / 'config.json').write_text(json.dumps(config_to_dict(config), indent=1) + '\n')
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (output / 'args.json').write_text(json.dumps(run_args, indent=1) + '\n')
    log = RunLogger(output, args.log_json)

    # ---- model + optimizer
    model = build_model(config)
    qat = args.optim == 'adamwqat'
    model.to(device)
    if init is not None:                                            # the RoPE tables follow the (stretched) config, not the checkpoint
        own = model.state_dict()
        init['state'] = {k: own[k] if k.endswith('inv_freq') else v for k, v in init['state'].items()}
    if init is not None and not any('nvfp4_data' in k for k in init['state']):
        model.load_state_dict(init['state'], strict=True)
    if qat:
        from training.qat import convert_to_qat
        convert_to_qat(model, device, scale_dtype=args.qat_scale)
        if init is not None and any('nvfp4_data' in k for k in init['state']):
            model.load_state_dict(init['state'], strict=True)
    elif init is not None and any('nvfp4_data' in k for k in init['state']):
        raise ValueError('the init checkpoint holds NVFP4 weights; train it with --optim adamwqat')
    optimizer = build_optimizer(model, args.optim, device, args.lr, args.weight_decay,
                                muon_lr=args.muon_lr)
    parameters = sum(p.numel() for p in model.parameters())
    started = time.monotonic()
    unique = train.target_tokens                                    # supervised tokens in one pass over the training data
    planned_epochs = args.steps * args.batch_size * args.grad_accum / len(train)
    budget = {'train_target_tokens': unique, 'per_parameter': unique / parameters, 'planned_epochs': planned_epochs,
              'planned_target_tokens': round(unique * planned_epochs), 'tpp': unique * planned_epochs / parameters}
    log('start', stage=stage, model=config.name, parameters=parameters, device=str(device),
        optimizer=args.optim, qat=qat, steps=args.steps, batch_size=args.batch_size,
        grad_accum=args.grad_accum, lr=args.lr, warmup=args.warmup, patience=args.patience,
        data={'train': train.description, 'validation': validation.description},
        output=str(output), init=str(args.init) if args.init else None, budget=budget)

    best_nll, best_step, stale, step, seen, samples = None, 0, 0, 0, 0, 0
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def checkpoint(with_optimizer):
        payload = {'format': FORMAT, 'stage': stage, 'config': config_to_dict(config),
                   'state': model.state_dict(), 'step': step, 'best_step': best_step,
                   'best_nll': best_nll, 'seen_tokens': seen, 'args': run_args, 'qat': qat,
                   'tokenizer_json': tokenizer.to_str(), 'context_cap': context_cap, 'reply_cap': reply_cap}
        if with_optimizer:
            payload['optimizer'] = optimizer.state_dict()
        return payload

    initial = evaluate(model, validation, args.batch_size, device, args.eval_examples)
    best_nll = initial['nll']
    log('validation', step=0, validation=initial, seconds=time.monotonic() - started)
    save_checkpoint(output / 'best.pt', checkpoint(False))

    batches, position = [], 0
    bucket = stage == 'sft'
    loss_sum, token_sum, interval_start = torch.zeros((), device=device), 0, time.monotonic()
    reason = 'max_steps'
    for step in range(1, args.steps + 1):
        micro = []
        for _ in range(args.grad_accum):
            if position >= len(batches):
                batches, position = D.shuffled_batches(train, args.batch_size, rng, bucket), 0
            micro.append(batches[position])
            samples += len(batches[position])
            position += 1
        model.train()
        factor = learning_rate_factor(step, args.steps, args.warmup)
        optimizer.set_lr_factor(factor)
        optimizer.zero_grad()
        batch_loss, tokens = backward_microbatches(model, train, micro, device)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
        optimizer.step()
        model.update_router_bias()
        loss_sum += batch_loss
        token_sum += tokens
        seen += tokens
        if step % args.log_every == 0 or step == args.steps or stop:
            log('train', step=step, epoch=samples / len(train), nll=(loss_sum / token_sum).item(),
                lr=args.lr * factor, grad_norm=grad_norm.item(), seen_tokens=seen,
                tokens_per_second=token_sum / (time.monotonic() - interval_start),
                seconds=time.monotonic() - started,
                peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None)
            loss_sum.zero_()
            token_sum, interval_start = 0, time.monotonic()
        if step % args.eval_every == 0 or step == args.steps:
            evaluation_start = time.monotonic()
            metrics = evaluate(model, validation, args.batch_size, device, args.eval_examples)
            improved = metrics['nll'] < best_nll
            stale = 0 if metrics['nll'] < best_nll - .001 else stale + 1
            if improved:
                best_nll, best_step = metrics['nll'], step
                save_checkpoint(output / 'best.pt', checkpoint(False))
            save_checkpoint(output / 'last.pt', checkpoint(True))
            log('validation', step=step, validation=metrics, best_nll=best_nll, best_step=best_step,
                improved=improved, stale=stale, seconds=time.monotonic() - started)
            interval_start += time.monotonic() - evaluation_start
            if args.patience and stale >= args.patience:
                reason = 'early_stopping'
                break
        if stop:
            reason = 'signal'
            break
    save_checkpoint(output / 'last.pt', checkpoint(True))
    summary = {'stage': stage, 'reason': reason, 'last_step': step, 'best_step': best_step,
               'best_nll': best_nll, 'seen_tokens': seen, 'seconds': time.monotonic() - started}
    if test is not None:
        best = torch.load(output / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(best['state'])
        summary['test'] = evaluate(model, test, args.batch_size, device)
    (output / 'metrics.json').write_text(json.dumps(summary, indent=1) + '\n')
    log('finished', **summary)


if __name__ == '__main__':
    main()

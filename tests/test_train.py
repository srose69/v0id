import json
import random
import subprocess
import sys

import torch
import yaml

from models import config_to_dict
from .conftest import ROOT, small_config

WORDS = 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi'.split()


def run_train(*args):
    result = subprocess.run([sys.executable, str(ROOT / 'train.py'), '--device', 'cpu', '--threads', '2',
                             '--steps', '12', '--warmup', '2', '--eval-every', '6', '--log-every', '6',
                             '--batch-size', '4', '--grad-accum', '2', *map(str, args)],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_pt_then_sft_with_every_cpu_optimizer(tmp_path):
    rng = random.Random(0)
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('\n\n'.join(' '.join(rng.choice(WORDS) for _ in range(rng.randint(15, 40)))
                                  for _ in range(200)))
    dialogues = tmp_path / 'dialogues.jsonl'
    rows = []
    for _ in range(60):
        text = ' '.join(rng.choice(WORDS) for _ in range(rng.randint(2, 5)))
        rows.append({'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': text.upper()}]})
    dialogues.write_text('\n'.join(map(json.dumps, rows)))
    config = tmp_path / 'tiny.yaml'
    config.write_text(yaml.safe_dump(config_to_dict(small_config(vocab_size=400))))

    pt = tmp_path / 'pt'
    out = run_train('--pt', corpus, '--config', config, '--block-size', 32, '--vocab-size', 400,
                    '--optim', 'muon', '--out', pt)
    assert 'FINISHED' in out and 'NEW BEST' in out
    best = torch.load(pt / 'best.pt', map_location='cpu', weights_only=True)
    assert best['format'] == 'v0id-ckpt-v1' and 'optimizer' not in best and best['stage'] == 'pt'
    assert 'optimizer' in torch.load(pt / 'last.pt', map_location='cpu', weights_only=True)
    assert (pt / 'tokenizer.json').exists() and json.loads((pt / 'config.json').read_text())['layers']

    sft = tmp_path / 'sft'
    out = run_train('--sft', dialogues, '--init', pt / 'best.pt', '--context-tokens', 20, '--out', sft)
    assert 'TEST' in out
    sft_best = torch.load(sft / 'best.pt', map_location='cpu', weights_only=True)
    assert sft_best['stage'] == 'sft' and sft_best['reply_cap'] and sft_best['context_cap'] == 20
    assert sft_best['tokenizer_json'] == best['tokenizer_json']          # token ids transfer PT -> SFT
    assert not torch.equal(sft_best['state']['block1.attn.q_proj.weight'], best['state']['block1.attn.q_proj.weight'])


def test_telegram_export_is_accepted_with_the_flag(tmp_path):
    rng = random.Random(1)
    messages = []
    for i in range(1, 120, 2):
        text = ' '.join(rng.choice(WORDS) for _ in range(4))
        base = {'type': 'message', 'text': text, 'date': f'2026-01-01T00:{i // 60:02d}:{i % 60:02d}'}
        messages.append({**base, 'id': i, 'from_id': 'other', 'date_unixtime': str(i)})
        messages.append({**base, 'id': i + 1, 'from_id': 'me', 'text': text.upper(), 'reply_to_message_id': i,
                         'date_unixtime': str(i + 1)})
    export = tmp_path / 'result.json'
    export.write_text(json.dumps({'messages': messages}))
    config = tmp_path / 'tiny.yaml'
    config.write_text(yaml.safe_dump(config_to_dict(small_config(vocab_size=400))))
    out = run_train('--sft', export, '--tgx', '--tgx-target', 'me', '--config', config, '--vocab-size', 400,
                    '--out', tmp_path / 'run')
    assert 'FINISHED' in out


def test_sft_says_so_when_no_conversation_fits_the_context(tmp_path):
    rng = random.Random(2)
    rows = [{'messages': [{'role': 'user', 'content': ' '.join(rng.choice(WORDS) for _ in range(120))}, {'role': 'assistant', 'content': 'ok'}]} for _ in range(40)]
    data = tmp_path / 'long.jsonl'
    data.write_text('\n'.join(map(json.dumps, rows)))
    config = tmp_path / 'tiny.yaml'
    config.write_text(yaml.safe_dump(config_to_dict(small_config(vocab_size=400))))                 # a context of 64 tokens
    done = subprocess.run([sys.executable, str(ROOT / 'train.py'), '--device', 'cpu', '--sft', str(data), '--config', str(config), '--vocab-size', '400',
                           '--steps', '4', '--warmup', '1', '--out', str(tmp_path / 'run')], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode != 0 and 'too few conversations fit the model context (64 tokens)' in done.stderr


def test_a_trained_model_can_be_stretched_to_a_longer_context_while_fine_tuning(tmp_path):
    rng = random.Random(3)
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('\n\n'.join(' '.join(rng.choice(WORDS) for _ in range(rng.randint(15, 40))) for _ in range(120)))
    rows = [{'messages': [{'role': 'user', 'content': ' '.join(rng.choice(WORDS) for _ in range(3))}, {'role': 'assistant', 'content': 'ok'}]} for _ in range(40)]
    dialogues = tmp_path / 'sft.jsonl'
    dialogues.write_text('\n'.join(map(json.dumps, rows)))
    config = tmp_path / 'tiny.yaml'
    config.write_text(yaml.safe_dump(config_to_dict(small_config(vocab_size=400))))               # context 64, YaRN factor 2: trained at 32
    run_train('--pt', corpus, '--config', config, '--block-size', 32, '--vocab-size', 400, '--out', tmp_path / 'pt')
    before = json.loads((tmp_path / 'pt' / 'config.json').read_text())
    run_train('--sft', dialogues, '--init', tmp_path / 'pt' / 'best.pt', '--context-len', 256, '--rope-factor', 8, '--out', tmp_path / 'sft')
    after = json.loads((tmp_path / 'sft' / 'config.json').read_text())
    assert (before['context_len'], before['rope']['factor'], before['rope']['original_max_len']) == (64, 2.0, 32)
    assert (after['context_len'], after['rope']['factor'], after['rope']['original_max_len']) == (256, 8.0, 32)      # the trained length is the same
    frequencies = lambda path: {k: v for k, v in torch.load(path, map_location='cpu', weights_only=False)['state'].items() if k.endswith('inv_freq')}
    stretched, trained = frequencies(tmp_path / 'sft' / 'last.pt'), frequencies(tmp_path / 'pt' / 'last.pt')
    assert stretched and all(not torch.equal(stretched[k], trained[k]) for k in stretched)                           # the checkpoint's old table must not win
    done = subprocess.run([sys.executable, str(ROOT / 'train.py'), '--device', 'cpu', '--pt', str(corpus), '--config', str(ROOT / 'models/configs/v0id-nano.yaml'),
                           '--rope-factor', '2', '--steps', '2', '--warmup', '1', '--out', str(tmp_path / 'bad')], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode != 0 and 'rope: {type: yarn}' in done.stderr                                           # nano has plain RoPE

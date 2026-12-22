"""Readable terminal / train.log lines plus lossless history.jsonl events."""
import json
import time
from pathlib import Path


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def metrics_text(m):
    return f"loss {m['nll']:.4f} | ppl {m['perplexity']:,.1f} | top1 {m['top1']:.1%} | {m['tokens']:,} target tokens"


class RunLogger:
    def __init__(self, output, json_lines=False):
        self.output, self.json_lines = Path(output), json_lines
        self.started, self.steps, self.patience, self.epochs = time.monotonic(), 0, 0, None

    def __call__(self, event, **v):
        line = self.render(event, v)
        with (self.output / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'event': event, **v}, ensure_ascii=False, allow_nan=False) + '\n')
        with (self.output / 'train.log').open('a', encoding='utf-8') as f:
            f.write(line + '\n')
        print(json.dumps({'event': event, **v}, ensure_ascii=False) if self.json_lines else line, flush=True)

    def render(self, event, v):
        prefix = f"[{duration(v.get('seconds', time.monotonic() - self.started))}]"
        if event == 'start':
            self.started, self.steps, self.patience = time.monotonic(), v['steps'], v['patience']
            self.epochs = (v.get('budget') or {}).get('planned_epochs')
            lines = [f"=== {v['stage'].upper()} | {v['model']} | {v['parameters'] / 1e6:.2f}M parameters"
                     f" | {v['device']} | optimizer {v['optimizer']}{' (NVFP4 QAT)' if v['qat'] else ''} ===",
                     f"  train  : {v['steps']:,} steps | batch {v['batch_size']} x {v['grad_accum']}"
                     f" | lr {v['lr']:.2e} | warmup {v['warmup']}",
                     f"  data   : {json.dumps(v['data'])}"]
            if v.get('budget'):
                b = v['budget']
                lines.append(f"  budget : {b['train_target_tokens']:,} target tokens per pass over the data ({b['per_parameter']:.2f} per parameter) | "
                             f"{v['steps']:,} steps see {b['planned_target_tokens']:,} = TPP {b['tpp']:.2f} over {b['planned_epochs']:.2f} epochs")
            lines.append(f"  output : {v['output']}")
            if v.get('init'):
                lines.append(f"  init   : {v['init']} (fresh optimizer)")
            return '\n'.join(lines)
        if event == 'train':
            fields = [f"{prefix} TRAIN {v['step']:6d}/{self.steps} {v['step'] / self.steps:5.1%}"]
            if 'epoch' in v:
                fields.append(f"epoch {v['epoch']:.2f}" + (f"/{self.epochs:.2f}" if self.epochs else ''))
            fields += [f"loss {v['nll']:.4f}", f"lr {v['lr']:.2e}", f"grad {v['grad_norm']:.3f}",
                      f"{v['tokens_per_second']:,.0f} tgt/s"]
            if v.get('peak_gpu_mib') is not None:
                fields.append(f"peak {v['peak_gpu_mib'] / 1024:.2f} GiB")
            fields.append(f"ETA ~{duration(v['seconds'] / v['step'] * (self.steps - v['step']))}")
            return ' | '.join(fields)
        if event == 'validation':
            fields = [f"{prefix} VALID step {v['step']}", metrics_text(v['validation'])]
            if 'best_nll' in v:
                fields.append(f"best {v['best_nll']:.4f} @ {v['best_step']}")
            if v.get('improved'):
                fields.append('NEW BEST -> best.pt')
            if self.patience and 'stale' in v:
                fields.append(f"patience {v['stale']}/{self.patience}")
            return ' | '.join(fields)
        if event == 'finished':
            lines = [f"{prefix} FINISHED | {v['reason']} | step {v['last_step']} | best {v['best_nll']:.4f} @ {v['best_step']}"]
            if 'test' in v:
                lines.append(f"  TEST | {metrics_text(v['test'])}")
            return '\n'.join(lines)
        return f'{prefix} {event.upper()} | {json.dumps(v, ensure_ascii=False)}'

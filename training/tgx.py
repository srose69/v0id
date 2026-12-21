"""Who is in a Telegram Desktop export, and whom can a model be trained to answer like?

  python -m training.tgx result.json [more.json ...]

Lists the senders with their `from_id` (the value for `train.py --tgx-target`), message counts and
the number of dialogues (one of their replies plus the chain it replies to) the export yields for them.
"""
import argparse
import collections
from pathlib import Path

from .data import load_tg_messages, source_files, tg_dialogue_rows, tg_is_text


def senders(paths, context_messages=6, top=15):
    raw = []
    for path in source_files(paths):
        raw.extend(load_tg_messages(path))
    stats = collections.defaultdict(lambda: {'names': collections.Counter(), 'messages': 0, 'texts': 0, 'replies': 0})
    for message in raw:
        sender = message.get('from_id')
        if message.get('type') != 'message' or not sender:
            continue
        s = stats[sender]
        s['messages'] += 1
        if message.get('from'):
            s['names'][message['from']] += 1
        if tg_is_text(message):
            s['texts'] += 1
            s['replies'] += 'reply_to_message_id' in message
    rows = []
    for sender, s in sorted(stats.items(), key=lambda kv: -kv[1]['replies'])[:top]:
        rows.append({'from_id': sender, 'name': s['names'].most_common(1)[0][0] if s['names'] else '',
                     'messages': s['messages'], 'texts': s['texts'], 'replies': s['replies'],
                     'dialogues': len(tg_dialogue_rows(raw, sender, context_messages)) if s['replies'] else 0})
    return sorted(rows, key=lambda r: -r['dialogues'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--context', type=int, default=6, help='reply-chain messages kept as context (as in train.py)')
    parser.add_argument('--top', type=int, default=15)
    args = parser.parse_args()
    rows = senders(args.paths, args.context, args.top)
    print(f'{"from_id":24s} {"name":24s} {"messages":>9s} {"text":>7s} {"replies":>8s} {"dialogues":>10s}')
    for r in rows:
        print(f'{r["from_id"]:24s} {r["name"][:24]:24s} {r["messages"]:9d} {r["texts"]:7d} {r["replies"]:8d} {r["dialogues"]:10d}')
    if rows:
        ids = ' '.join(r['from_id'] for r in rows[:3])
        print(f'\nOne person:   python train.py --sft {args.paths[0]} --tgx --tgx-target {rows[0]["from_id"]}')
        print(f'Several:      python train.py --sft {args.paths[0]} --tgx --tgx-target {ids}')
        print(f'The top five: python train.py --sft {args.paths[0]} --tgx --tgx-top 5')


if __name__ == '__main__':
    main()

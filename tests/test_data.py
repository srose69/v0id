import json

import pytest
import torch

from training import data as D


def message(ident, sender, text, parent=None, **extra):
    row = {'id': ident, 'type': 'message', 'from_id': sender, 'text': text,
           'date': f'2026-01-01T00:{ident // 60:02d}:{ident % 60:02d}', 'date_unixtime': str(ident)}
    if parent is not None:
        row['reply_to_message_id'] = parent
    return {**row, **extra}


def test_prompt_format_and_newest_messages_survive_truncation(tokenizer):
    messages = [{'role': 'user', 'content': 'first old question'},
                {'role': 'assistant', 'content': 'old answer'},
                {'role': 'user', 'content': 'newest question'}]
    ids = D.encode_prompt(messages, tokenizer, 384)
    assert ids[0] == D.BOS and ids[-1] == D.ASSISTANT and ids.count(D.SEP) == 3
    cut = D.encode_prompt(messages, tokenizer, 36)          # oldest turn dropped, newest kept whole
    assert len(cut) <= 36 and tokenizer.decode(cut) == 'old answernewest question'
    tiny = D.encode_prompt(messages, tokenizer, 12)         # a too-long newest turn keeps its end
    assert len(tiny) == 12 and tokenizer.decode(tiny) == 'question'


def test_labels_supervise_exactly_the_reply_and_eos(tokenizer):
    prompt = D.encode_prompt([{'role': 'user', 'content': 'hello there'}], tokenizer)
    reply = tokenizer.encode('hi how are you', add_special_tokens=False).ids + [D.EOS]
    inputs, valid, labels = D.collate([(prompt + reply, len(prompt))])
    supervised = labels[0][labels[0] != -100].tolist()
    assert supervised == reply
    first = (labels[0] != -100).nonzero()[0].item()
    assert inputs[0, first].item() == D.ASSISTANT and valid[0, first]


def test_pretraining_blocks_cover_the_stream_including_the_short_tail():
    blocks = D.TokenBlocks(torch.arange(11).numpy().astype('uint16'), 4)
    assert len(blocks) == 3
    assert [blocks[i][0] for i in range(3)] == [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8], [8, 9, 10]]
    inputs, valid, labels = D.collate([blocks[2]])
    assert inputs.tolist() == [[8, 9]] and labels.tolist() == [[9, 10]]   # every next token is a target


def test_telegram_threads_follow_explicit_replies_only():
    me, other = 'user1', 'user2'
    raw = [message(1, other, 'question'), message(2, me, 'unrelated chatter'),
           message(3, other, 'follow up', parent=1), message(4, me, 'the answer', parent=3),
           message(5, me, 'standalone'), message(6, me, 'forwarded', parent=1, forwarded_from='x')]
    rows = D.extract_tg_dialogues(raw, me)
    assert rows == [[{'role': 'user', 'content': 'question'}, {'role': 'user', 'content': 'follow up'},
                     {'role': 'assistant', 'content': 'the answer'}]]
    assert D.extract_tg_dialogues(raw, 'nobody') == []


def test_telegram_sources_need_the_flag_and_a_target(tmp_path):
    export = tmp_path / 'result.json'
    export.write_text(json.dumps({'messages': [
        message(2, 'a', 'second'), message(1, 'b', 'first'), message(3, 'a', 'second'),
        message(4, 'a', [{'type': 'bold', 'text': 'rich '}, 'text'])]}))
    assert D.pt_documents([export], tgx=True) == ['first', 'second', 'rich text']
    with pytest.raises(ValueError, match='--tgx'):
        D.pt_documents([export])
    with pytest.raises(ValueError, match='tgx-target'):
        D.sft_dialogues([export], tgx=True)


def test_plain_sources(tmp_path):
    (tmp_path / 'a.txt').write_text('one\n\ntwo\n\n\nthree')
    (tmp_path / 'b.jsonl').write_text('{"text": "four"}\n{"messages": [{"role": "user", "content": "x"}, '
                                      '{"role": "assistant", "content": "y"}]}\n')
    assert D.pt_documents([tmp_path]) == ['one', 'two', 'three', 'four', 'x\ny']
    rows = [{'messages': [{'role': 'user', 'content': f'q{i}'}, {'role': 'assistant', 'content': f'a{i}'}]}
            for i in range(14)]
    (tmp_path / 'sft.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    assert len(D.sft_dialogues([tmp_path / 'sft.jsonl'])) == 14
    bad = tmp_path / 'bad.jsonl'
    bad.write_text(json.dumps({'messages': [{'role': 'user', 'content': 'q'}]}))
    with pytest.raises(ValueError, match='assistant'):
        D.sft_dialogues([bad])


def test_tokenizer_contract(tokenizer):
    assert [tokenizer.token_to_id(s) for s in D.SPECIAL_TOKENS] == list(range(7))
    assert tokenizer.encode('<eos>', add_special_tokens=False).ids != [D.EOS]   # text cannot inject control tokens
    with pytest.raises(ValueError):
        D.train_tokenizer(['x'], 100)

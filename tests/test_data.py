import json

import pytest
import torch

from training import data as D
from training.tgx import senders as D_tgx_senders


def message(ident, sender, text, parent=None, **extra):
    row = {'id': ident, 'type': 'message', 'from_id': sender, 'text': text,
           'date': f'2026-01-01T00:{ident // 60:02d}:{ident % 60:02d}', 'date_unixtime': str(ident)}
    if parent is not None:
        row['reply_to_message_id'] = parent
    return {**row, **extra}


def test_overlapping_windows_start_every_stride_and_cover_the_stream():
    import numpy as np
    tokens = np.arange(100, dtype=np.uint16)
    windows = D.TokenBlocks(tokens, 32, stride=8)
    assert len(windows) == 10 and windows[0][0] == list(range(33)) and windows[1][0][0] == 8      # starts 0, 8, ... 72; the last one is short
    assert windows[9][0] == list(range(72, 100)) and windows.description['stride'] == 8
    seen = sorted({t for i in range(len(windows)) for t in windows[i][0]})
    assert seen == list(range(100))                                                                # every token is in some window
    assert windows.target_tokens == D.Examples.target_tokens.fget(windows) == 10 * 32 - (32 - 27)    # nine full windows and a last one of 27 targets
    plain = D.TokenBlocks(tokens, 32)
    assert len(plain) == 4 and plain.stride == 32 and 'stride' not in plain.description and plain.target_tokens == 99
    for bad in (0, 33):
        with pytest.raises(ValueError):
            D.TokenBlocks(tokens, 32, stride=bad)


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
    assert [tokenizer.token_to_id(s) for s in D.SPECIAL_TOKENS] == list(range(33))
    assert tokenizer.encode('<|im_end|>', add_special_tokens=False).ids != [D.EOS]   # text cannot inject control tokens
    with pytest.raises(ValueError):
        D.train_tokenizer(['x'], 100)               # no room for the bytes and the 33 special tokens


def test_the_sender_listing_shows_from_ids_and_trainable_dialogues(tmp_path):
    import subprocess
    import sys
    from tests.conftest import ROOT
    export = tmp_path / 'result.json'
    messages = []
    for i in range(1, 41, 2):
        messages.append(message(i, 'user1', f'question {i}', **{'from': 'Anna'}))
        messages.append(message(i + 1, 'user2', f'answer {i}', parent=i, **{'from': 'Boris'}))
    messages.append(message(99, 'user1', 'a lonely message', **{'from': 'Anna'}))
    export.write_text(json.dumps({'messages': messages}))
    rows = D_tgx_senders([export])
    assert [r['from_id'] for r in rows] == ['user2', 'user1']                 # most trainable first
    assert rows[0] == {'from_id': 'user2', 'name': 'Boris', 'messages': 20, 'texts': 20, 'replies': 20, 'dialogues': 20}
    assert rows[1]['dialogues'] == 0 and rows[1]['name'] == 'Anna' and rows[1]['messages'] == 21
    done = subprocess.run([sys.executable, '-m', 'training.tgx', str(export)], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0 and '--tgx-target user2' in done.stdout and 'Boris' in done.stdout


def two_person_chat():
    """Anna and Boris answer a third person (Cleo) in turns; ids and times grow together."""
    rows, i = [], 1
    for round_ in range(20):
        for sender, name in (('user1', 'Anna'), ('user2', 'Boris')):
            rows.append(message(i, 'user3', f'question {i}', **{'from': 'Cleo'}))
            rows.append(message(i + 1, sender, f'{name} answers {i}', parent=i, **{'from': name}))
            i += 2
    return rows


def test_several_targets_are_merged_in_time_order_and_each_speaks_as_the_assistant(tmp_path):
    export = tmp_path / 'result.json'
    export.write_text(json.dumps({'messages': two_person_chat()}))
    one = D.sft_dialogues([export], tgx=True, target_id='user1')
    both = D.sft_dialogues([export], tgx=True, target_id=['user1', 'user2'])
    assert len(one) == 20 and len(both) == 40
    replies = [row['messages'][-1]['content'] for row in both]
    assert replies[:4] == ['Anna answers 1', 'Boris answers 3', 'Anna answers 5', 'Boris answers 7']   # chronological, interleaved
    assert all(row['messages'][-1]['role'] == 'assistant' and row['messages'][0]['role'] == 'user' for row in both)
    assert D.sft_dialogues([export], tgx=True, target_id=['user1', 'user1']) == one                       # a repeated id adds nothing


def test_tgx_top_picks_the_most_trainable_people_but_not_channels(tmp_path):
    export = tmp_path / 'result.json'
    chat = two_person_chat() + [message(500 + 2 * k, 'channel9', f'post {k}', parent=1, **{'from': 'News'}) for k in range(30)]
    export.write_text(json.dumps({'messages': chat}))
    assert len(D.sft_dialogues([export], tgx=True, top=2)) == 40
    assert len(D.sft_dialogues([export], tgx=True, top=1)) == 20
    with pytest.raises(ValueError, match='tgx-target'):
        D.sft_dialogues([export], tgx=True)


def test_jsonl_rows_survive_unicode_line_separators_inside_a_string(tmp_path):
    """JSON allows U+2028, U+2029, NEL and form feeds raw inside a string; str.splitlines() would cut such a row in two."""
    odd = 'first second third\x85fourth\x0cfifth'
    pt = tmp_path / 'pt.jsonl'
    pt.write_text(json.dumps({'text': odd}, ensure_ascii=False) + '\n' + json.dumps({'text': 'plain'}) + '\n', encoding='utf-8')
    assert D.pt_documents([pt]) == [odd, 'plain']
    sft = tmp_path / 'sft.jsonl'
    messages = [{'role': 'user', 'content': odd}, {'role': 'assistant', 'content': 'ok'}]
    sft.write_text((json.dumps({'messages': messages}, ensure_ascii=False) + '\n') * 14, encoding='utf-8')     # 14 is the least that splits
    assert D.sft_dialogues([sft]) == [{'messages': messages}] * 14


def test_target_tokens_count_what_one_pass_supervises():
    import numpy as np
    blocks = D.TokenBlocks(np.arange(1, 1002, dtype=np.uint16), 128)                 # 1001 tokens: 1000 are predicted, the last block is short
    assert blocks.target_tokens == 1000 == D.Examples.target_tokens.fget(blocks)
    mask = lambda *bits: np.array(bits, dtype=np.uint8)
    dialogues = D.Dialogues([(np.array([1, 2, 3, 4, 5], dtype=np.uint16), mask(0, 0, 1, 1, 1)), (np.array([1, 2, 3], dtype=np.uint16), mask(0, 1, 0))])
    assert dialogues.target_tokens == 4 == D.Examples.target_tokens.fget(dialogues)
    assert dialogues.longest_reply == 3 and dialogues.description['dialogues'] == 2


def write_tables(tmp_path):
    """The same rows as a Parquet file, an Arrow IPC stream (what `datasets` writes) and an Arrow IPC file."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({'text': [f'document number {i} says something' for i in range(5)] + ['']})
    pq.write_table(table, tmp_path / 'docs.parquet')
    with pa.OSFile(str(tmp_path / 'stream.arrow'), 'wb') as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    with pa.OSFile(str(tmp_path / 'file.arrow'), 'wb') as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return table.column('text').to_pylist()[:5]


@pytest.mark.parametrize('name', ['docs.parquet', 'stream.arrow', 'file.arrow'])
def test_pretraining_reads_parquet_and_arrow_tables_and_stops_at_the_limit(tmp_path, name):
    texts = write_tables(tmp_path)
    assert D.pt_documents([tmp_path / name]) == texts                       # the empty row is dropped
    assert D.pt_documents([tmp_path / name], limit=2) == texts[:2]
    assert sorted(D.pt_documents([tmp_path])) == sorted(texts * 3)         # a directory takes all three
    assert D.pt_documents([tmp_path / name], text_column='nothing') == []


def test_sft_reads_a_parquet_table_of_nested_messages_and_folds_the_thinking(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    message = pa.struct([('role', pa.string()), ('content', pa.string()), ('tool_calls', pa.string()), ('tool_call_id', pa.string())])
    rows = [[{'role': 'user', 'content': f'question {i}', 'tool_calls': None, 'tool_call_id': None},
             {'role': 'assistant', 'content': f'<think>so {i}</think>answer {i}' if i % 2 else f'answer {i}', 'tool_calls': None, 'tool_call_id': None}]
            for i in range(20)]
    pq.write_table(pa.table({'messages': pa.array(rows, pa.list_(message))}), tmp_path / 'chat.parquet')
    got = D.sft_dialogues([tmp_path / 'chat.parquet'])
    assert len(got) == 20 and len(D.sft_dialogues([tmp_path / 'chat.parquet'], limit=15)) == 15
    assert got[1]['messages'][1] == {'role': 'assistant', 'reasoning': 'so 1', 'content': 'answer 1'}   # <think> in content -> the reasoning field
    assert got[2]['messages'][1] == {'role': 'assistant', 'content': 'answer 2'}                      # None fields are gone, a plain answer is untouched
    assert got[3]['messages'][0] == {'role': 'user', 'content': 'question 3'}


def test_a_streamed_hub_dataset_needs_a_limit_and_is_cut_at_it(monkeypatch):
    streamed = []

    def fake(spec, columns):
        streamed.append(spec)
        return iter({'text': f'streamed {i}'} for i in range(1000))
    monkeypatch.setattr(D, 'hf_rows', fake)
    with pytest.raises(ValueError, match='--limit'):
        D.pt_documents(['hf:owner/name'])
    assert D.pt_documents(['hf:owner/name', 'hf:owner/other/file.jsonl'], limit=3) == ['streamed 0', 'streamed 1', 'streamed 2'] * 2
    assert streamed == ['hf:owner/name', 'hf:owner/other/file.jsonl']


def test_thinking_is_folded_only_in_an_assistant_message_without_reasoning():
    assert D.fold_thinking({'role': 'user', 'content': '<think>x</think>y'}) == {'role': 'user', 'content': '<think>x</think>y'}
    kept = {'role': 'assistant', 'reasoning': 'own', 'content': '<think>x</think>y'}
    assert D.fold_thinking(kept) == kept
    assert D.fold_thinking({'role': 'assistant', 'content': ' <think>a\nb</think>\nthe answer '}) == {'role': 'assistant', 'reasoning': 'a\nb', 'content': 'the answer'}

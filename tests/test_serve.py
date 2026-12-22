"""The OpenAI-compatible server (serve.py): the request/reply logic on its own, and the HTTP API on a tiny model."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import chat
import serve
from training import chatml as C
from .test_runtime import make_bundle, tok, variant  # noqa: F401  (fixture and helpers)


# ---------------------------------------------------------------------------- without a model
def pieces(splitter, text, step):
    out = []
    for i in range(0, len(text), step):
        out += splitter.feed(text[i:i + step])
    return out + splitter.finish()


def joined(items):
    return {kind: ''.join(t for k, t in items if k == kind) for kind in ('reasoning', 'content')}


def test_the_reply_is_cut_into_thinking_and_answer_whatever_the_size_of_the_pieces():
    call = '<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>'
    text = f'\nlet me think\n</think>\n\nthe answer {call} and more'
    for step in (1, 2, 3, 7, len(text)):
        assert joined(pieces(serve.Splitter('high'), text, step)) == {'reasoning': 'let me think\n', 'content': 'the answer  and more'}, step
    assert joined(pieces(serve.Splitter('off'), 'no thinking</think>here', 4)) == {'reasoning': '', 'content': 'no thinking</think>here'}
    assert joined(pieces(serve.Splitter('low'), 'still thinking', 5)) == {'reasoning': 'still thinking', 'content': ''}
    assert joined(pieces(serve.Splitter('off'), 'a <tool_call> never closed', 3))['content'] == 'a '


def test_a_stop_string_cuts_the_answer_even_across_pieces():
    stop = serve.StopFilter(['world'])
    out = stop.feed('hello wor') + stop.feed('ld and more') + stop.finish()
    assert out == 'hello ' and stop.done
    keep = serve.StopFilter(['xyz'])
    assert keep.feed('abxy') + keep.feed('q') + keep.finish() == 'abxyq' and not keep.done
    assert serve.StopFilter([]).feed('anything') == 'anything'


def test_messages_become_the_messages_of_the_chat_format():
    got = serve.convert_messages([
        {'role': 'developer', 'content': [{'type': 'text', 'text': 'be '}, {'type': 'text', 'text': 'brief'}]},
        {'role': 'user', 'content': 'weather?'},
        {'role': 'assistant', 'content': None, 'reasoning_content': 'need a tool', 'tool_calls': [
            {'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Paris", "days": 3}'}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': 'sunny'}])
    assert got[0] == {'role': 'system', 'content': 'be brief'}
    assert got[2] == {'role': 'assistant', 'content': '', 'reasoning': 'need a tool', 'tool_calls': [C.format_tool_call('get_weather', {'city': 'Paris', 'days': 3})]}
    assert got[3] == {'role': 'tool', 'content': 'sunny'}
    for bad, status in (([], 400), ([{'role': 'robot', 'content': 'x'}], 400), ([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}], 400)):
        with pytest.raises(serve.ApiError) as error:
            serve.convert_messages(bad)
        assert error.value.status == status
    tools = [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object'}}}]
    assert serve.convert_tools(tools, None) == C.format_tool_specs(tools) and serve.convert_tools(tools, 'none') is None and serve.convert_tools(None, None) is None


def test_the_reasoning_effort_of_a_request():
    assert serve.effort_of({}, 'off') == 'off' and serve.effort_of({}, 'high') == 'high'
    assert [serve.effort_of({'reasoning_effort': e}, 'off') for e in ('none', 'minimal', 'low', 'medium', 'high', 'xhigh')] == ['off', 'low', 'low', 'high', 'high', 'xhigh']
    assert serve.effort_of({'chat_template_kwargs': {'enable_thinking': False}}, 'high') == 'off'
    assert serve.effort_of({'chat_template_kwargs': {'enable_thinking': True}}, 'off') == 'high'
    with pytest.raises(serve.ApiError):
        serve.effort_of({'reasoning_effort': 'extreme'}, 'off')


# ---------------------------------------------------------------------------- over HTTP, on a tiny model
def http(base, path, body=None, key=None):
    headers = {'Content-Type': 'application/json', **({'Authorization': f'Bearer {key}'} if key else {})}
    request = urllib.request.Request(base + path, data=None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode()), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def events(base, path, body, key=None):
    headers = {'Content-Type': 'application/json', **({'Authorization': f'Bearer {key}'} if key else {})}
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=120) as reply:
        assert reply.headers['Content-Type'] == 'text/event-stream'
        lines = [line.decode().rstrip('\n') for line in reply]
    data = [line[6:] for line in lines if line.startswith('data: ')]
    assert data[-1] == '[DONE]'
    return [json.loads(d) for d in data[:-1]]


@pytest.fixture(scope='module')
def running(tmp_path_factory, tok):  # noqa: F811
    path = tmp_path_factory.mktemp('serve')
    model, session, meta = make_bundle(path, tok, dict(variant('default'), context_len=256), backend='cpp')
    engine = serve.Engine(session, tok, 'tiny', 256, 24, {'effort': 'off', 'temperature': 0.0, 'top_p': 1.0, 'top_k': 0})
    servers = [serve.serve(engine, '127.0.0.1', 0), serve.serve(engine, '127.0.0.1', 0, api_key='secret', cors='https://example.org')]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {'open': 'http://127.0.0.1:%d' % servers[0].server_address[1], 'locked': 'http://127.0.0.1:%d' % servers[1].server_address[1], 'engine': engine,
           'session': session, 'tok': tok}
    for server in servers:
        server.shutdown()
        server.server_close()


MESSAGES = [{'role': 'user', 'content': 'hello there my friend'}]


def direct(running, messages, max_new=12, effort='off'):
    """What chat.generate says for the same prompt, on the same session."""
    prompt = C.chat_prompt(serve.convert_messages(messages), running['tok'], 256 - max_new, None, effort)
    return chat.generate(running['session'], running['tok'], prompt, max_new, 0., 1., 0, np.random.default_rng(0))


def test_the_models_and_the_health_of_the_server(running):
    assert http(running['open'], '/health')[1] == {'status': 'ok', 'model': 'tiny'}
    status, models = http(running['open'], '/v1/models')
    assert status == 200 and models['object'] == 'list' and models['data'][0]['id'] == 'tiny' and models['data'][0]['context_length'] == 256
    assert http(running['open'], '/v1/models/tiny')[0] == 200 and http(running['open'], '/v1/models/other')[0] == 404


def test_a_chat_completion_is_what_the_model_generates(running):
    status, reply = http(running['open'], '/v1/chat/completions', {'model': 'tiny', 'messages': MESSAGES, 'max_tokens': 12, 'seed': 1})
    want = direct(running, MESSAGES)
    parsed = C.parse_reply(want['token_ids'], running['tok'], 'off')
    assert status == 200 and reply['object'] == 'chat.completion' and reply['model'] == 'tiny' and reply['id'].startswith('chatcmpl-')
    choice = reply['choices'][0]
    assert choice['message']['role'] == 'assistant' and choice['message']['content'] == parsed['content'].strip()
    assert reply['usage'] == {'prompt_tokens': want['prompt_tokens'], 'completion_tokens': len(want['token_ids']),
                              'total_tokens': want['prompt_tokens'] + len(want['token_ids'])}
    assert choice['finish_reason'] in ('stop', 'length')


def test_the_stream_says_what_the_plain_reply_says(running):
    body = {'messages': MESSAGES, 'max_tokens': 14, 'stream_options': {'include_usage': True}}
    status, plain = http(running['open'], '/v1/chat/completions', body)
    chunks = events(running['open'], '/v1/chat/completions', {**body, 'stream': True})
    assert chunks[0]['choices'][0]['delta'] == {'role': 'assistant', 'content': ''} and all(c['object'] == 'chat.completion.chunk' for c in chunks)
    assert chunks[-1]['choices'] == [] and chunks[-1]['usage'] == plain['usage']                 # include_usage: a last chunk with the numbers
    text = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks if c['choices'])
    assert text.strip() == plain['choices'][0]['message']['content']
    finals = [c['choices'][0]['finish_reason'] for c in chunks if c['choices'] and c['choices'][0]['finish_reason']]
    assert finals == [plain['choices'][0]['finish_reason']]


def test_a_stop_string_ends_the_reply_there(running):
    plain = http(running['open'], '/v1/chat/completions', {'messages': MESSAGES, 'max_tokens': 20})[1]['choices'][0]['message']['content']
    assert len(plain) > 6, plain
    stop = plain[3:5]
    status, cut = http(running['open'], '/v1/chat/completions', {'messages': MESSAGES, 'max_tokens': 20, 'stop': stop})
    assert cut['choices'][0]['message']['content'] == plain[:plain.find(stop)].strip() and cut['choices'][0]['finish_reason'] == 'stop'


def test_a_text_completion_continues_the_text(running):
    status, reply = http(running['open'], '/v1/completions', {'prompt': 'hello there', 'max_tokens': 8})
    ids = running['tok'].encode('hello there', add_special_tokens=False).ids
    want = chat.generate(running['session'], running['tok'], ids, 8, 0., 1., 0, np.random.default_rng(0))
    assert status == 200 and reply['object'] == 'text_completion' and reply['choices'][0]['text'] == want['reply']
    assert reply['usage']['prompt_tokens'] == len(ids)
    streamed = events(running['open'], '/v1/completions', {'prompt': 'hello there', 'max_tokens': 8, 'stream': True})
    assert ''.join(c['choices'][0]['text'] for c in streamed) == want['reply']


def test_the_same_request_from_several_threads_gets_the_same_answer(running):
    answers, errors = [], []

    def ask():
        try:
            answers.append(http(running['open'], '/v1/chat/completions', {'messages': MESSAGES, 'max_tokens': 10})[1]['choices'][0]['message']['content'])
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=ask) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(set(answers)) == 1 and len(answers) == 5                 # one cache, requests one after the other, no mixing up


def test_errors_are_in_the_openai_shape(running):
    base = running['open']
    for path, body, status in (('/v1/chat/completions', b'not json', 400), ('/v1/chat/completions', {}, 400), ('/v1/chat/completions', {'messages': MESSAGES, 'n': 2}, 400),
                               ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}]}, 400),
                               ('/v1/chat/completions', {'messages': MESSAGES, 'temperature': 'hot'}, 400), ('/v1/chat/completions', {'messages': MESSAGES, 'max_tokens': 0}, 400),
                               ('/v1/chat/completions', {'messages': [{'role': 'assistant', 'content': 'hi'}]}, 400), ('/v1/completions', {'prompt': 3}, 400),
                               ('/v1/embeddings', {'input': 'x'}, 404), ('/v1/nothing', {}, 404)):
        got, reply = http(base, path, body)
        assert got == status and set(reply['error']) == {'message', 'type', 'param', 'code'} and reply['error']['message'], (path, body, reply)
    assert http(base, '/v1/chat/completions', {'messages': MESSAGES, 'temperature': None, 'top_p': None, 'max_tokens': 4})[0] == 200      # null is "not given"


def test_an_api_key_is_asked_for_and_cors_is_only_on_when_given(running):
    locked = running['locked']
    assert http(locked, '/v1/models')[0] == 401 and http(locked, '/v1/models', key='wrong')[0] == 401 and http(locked, '/v1/models', key='secret')[0] == 200
    assert http(locked, '/v1/chat/completions', {'messages': MESSAGES})[1]['error']['code'] == 'invalid_api_key'
    assert http(locked, '/health')[0] == 200                                                          # health needs no key
    request = urllib.request.Request(locked + '/v1/models', method='OPTIONS')
    with urllib.request.urlopen(request) as reply:
        assert reply.status == 204 and reply.headers['Access-Control-Allow-Origin'] == 'https://example.org'
    request = urllib.request.Request(running['open'] + '/v1/models', method='OPTIONS')
    with urllib.request.urlopen(request) as reply:
        assert reply.headers['Access-Control-Allow-Origin'] is None


def test_thinking_and_tool_calls_come_back_as_reasoning_content_and_tool_calls(running, monkeypatch):
    call = C.format_tool_call('get_weather', {'city': 'Paris', 'days': 3})
    script = C.enc(running['tok'], 'they ask about the weather') + [C.END_THINK] + C.enc(running['tok'], 'Let me look. ') + [C.TOOL_CALL] + C.enc(running['tok'], call) + [C.END_TOOL_CALL, C.IM_END]
    seen = {}

    def scripted(session, tokenizer, prompt, max_new, temperature, top_p, top_k, rng, on_text=None, stop_check=None):
        seen['prompt'] = prompt
        text = tokenizer.decode(script[:-1], skip_special_tokens=False)
        for i in range(0, len(text), 5):
            on_text(text[i:i + 5])
        return {'reply': text, 'token_ids': script[:-1], 'stop_reason': 'eos', 'prompt_tokens': len(prompt), 'reused_tokens': 0}
    monkeypatch.setattr(serve.chat, 'generate', scripted)
    monkeypatch.setattr(running['engine'], 'context_len', 2048)           # one tool is 448 tokens for this byte-level tokenizer; the generation is scripted
    tools = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {'type': 'object'}}}]
    body = {'messages': [{'role': 'user', 'content': 'weather in Paris?'}], 'tools': tools, 'reasoning_effort': 'high'}
    status, reply = http(running['open'], '/v1/chat/completions', body)
    message = reply['choices'][0]['message']
    assert status == 200 and message['reasoning_content'] == 'they ask about the weather' and message['content'] == 'Let me look.'
    [tool_call] = message['tool_calls']
    assert tool_call['type'] == 'function' and tool_call['id'].startswith('call_') and tool_call['function']['name'] == 'get_weather'
    assert json.loads(tool_call['function']['arguments']) == {'city': 'Paris', 'days': 3} and reply['choices'][0]['finish_reason'] == 'tool_calls'
    assert seen['prompt'].count(C.TOOL_CALL) == 1 and seen['prompt'][-1] == C.THINK                    # the tools are in the system turn, the model is asked to think
    chunks = events(running['open'], '/v1/chat/completions', {**body, 'stream': True})
    deltas = [c['choices'][0]['delta'] for c in chunks]
    assert ''.join(d.get('reasoning_content', '') for d in deltas) == 'they ask about the weather' and ''.join(d.get('content', '') for d in deltas).strip() == 'Let me look.'
    assert [d for d in deltas if 'tool_calls' in d][0]['tool_calls'][0]['function']['name'] == 'get_weather' and chunks[-1]['choices'][0]['finish_reason'] == 'tool_calls'
    order = [next(k for k in ('role', 'reasoning_content', 'content', 'tool_calls') if k in d and d[k] not in ('',)) for d in deltas[:-1] if any(d.values())]
    assert order.index('reasoning_content') < order.index('content') < order.index('tool_calls')           # thinking, then the answer, then the calls

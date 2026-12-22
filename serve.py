#!/usr/bin/env python3
"""An OpenAI-compatible server for a .srs bundle (see pack.py), on any backend that runs on a PC (cpp, zig, cuda, go, java): the same
kernels as chat.py, behind HTTP. Standard library only, on top of what chat.py needs.

  serve.py MODEL.srs                                 http://0.0.0.0:8000/v1
  serve.py MODEL.srs --backend cuda --port 9000 --api-key SECRET --effort high

  GET  /v1/models                 POST /v1/chat/completions      POST /v1/completions      GET /health
  curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \\
       -d '{"messages": [{"role": "user", "content": "hello"}], "stream": true}'

What it understands: messages with the roles system, developer, user, assistant (also with `tool_calls` and `reasoning_content`) and tool;
`tools` (function schemas; `tool_choice: "none"` leaves them out) and the model's calls come back as `tool_calls`; the thinking comes
back as `reasoning_content`; `reasoning_effort` (none/minimal/low/medium/high/xhigh) or `chat_template_kwargs.enable_thinking`;
temperature, top_p, top_k, max_tokens / max_completion_tokens, seed, stop, stream and stream_options.include_usage. Not supported, and
answered with an error: images and audio, n > 1, embeddings.

One model, one KV cache: requests are served one at a time, in the order they arrive, and a conversation that continues the previous one
reuses its cache. A request that asks for more new tokens than half of the context is cut to half of it, and the oldest messages that do
not fit are dropped, as chat.py does.
"""
import argparse
import hmac
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from tokenizers import Tokenizer

import chat
from dynamik import BACKENDS, create
from dynamik.bundle import load_bundle
from models.config import config_from_dict
from training import chatml as C

MAX_BODY = 8 << 20
EFFORT_NAMES = {'none': 'off', 'off': 'off', 'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high', 'xhigh': 'xhigh'}


class ApiError(Exception):
    def __init__(self, status, message, kind='invalid_request_error', code=None):
        super().__init__(message)
        self.status, self.kind, self.code = status, kind, code


class ClientGone(Exception):
    pass


# ---------------------------------------------------------------------------- the request, as the model sees it
def text_of(content):
    """The text of a message content: a string, or a list of {type: text} parts."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get('type') == 'text':
                out.append(part.get('text') or '')
            else:
                kind = part.get('type') if isinstance(part, dict) else type(part).__name__
                raise ApiError(400, f"content part of type '{kind}' is not supported: this model reads text only", code='unsupported_content')
        return ''.join(out)
    raise ApiError(400, 'message content must be a string or a list of text parts')


def convert_messages(raw):
    if not isinstance(raw, list) or not raw:
        raise ApiError(400, "'messages' must be a non-empty list", code='missing_messages')
    messages = []
    for m in raw:
        if not isinstance(m, dict) or m.get('role') not in ('system', 'developer', 'user', 'assistant', 'tool'):
            raise ApiError(400, f"unknown message role {m.get('role') if isinstance(m, dict) else m!r}")
        message = {'role': 'system' if m['role'] == 'developer' else m['role'], 'content': text_of(m.get('content'))}
        if message['role'] == 'assistant':
            reasoning = m.get('reasoning_content') or m.get('reasoning')
            if reasoning:
                message['reasoning'] = reasoning if isinstance(reasoning, str) else text_of(reasoning)
            if m.get('tool_calls'):
                try:
                    message['tool_calls'] = [C.call_body(call) for call in m['tool_calls']]
                except (KeyError, ValueError, TypeError, AttributeError) as e:
                    raise ApiError(400, f'a tool call of an assistant message could not be read: {e}')
        messages.append(message)
    return messages


def convert_tools(tools, choice):
    """-> the text of the tool schemas for the system turn, or None."""
    if not tools or choice == 'none':
        return None
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ApiError(400, "'tools' must be a list of function schemas")
    return C.format_tool_specs(tools)


def effort_of(body, default):
    value = body.get('reasoning_effort')
    kwargs = body.get('chat_template_kwargs') or {}
    if value is None and 'enable_thinking' in kwargs:
        value = ('high' if default == 'off' else default) if kwargs['enable_thinking'] else 'off'
    if value is None:
        return default
    if value not in EFFORT_NAMES:
        raise ApiError(400, f"reasoning_effort must be one of {sorted(EFFORT_NAMES)}, got {value!r}")
    return EFFORT_NAMES[value]


def stop_list(stop):
    if stop is None:
        return []
    stops = [stop] if isinstance(stop, str) else stop
    if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops) or len(stops) > 4:
        raise ApiError(400, "'stop' must be a string or a list of up to 4 strings")
    return [s for s in stops if s]


# ---------------------------------------------------------------------------- the reply, cut into thinking and answer
class Splitter:
    """The text a model writes, cut into ('reasoning' | 'content', text) pieces as it arrives: the thinking up to </think> (when the effort is
    not off), then the answer. A <tool_call>...</tool_call> block is not text for the reader: it is dropped here, the ids hold it."""
    CLOSE_THINK, OPEN_CALL, CLOSE_CALL = '</think>', '<tool_call>', '</tool_call>'

    def __init__(self, effort):
        self.state = 'content' if effort == 'off' else 'think'
        self.buf = ''
        self.started = {'reasoning': False, 'content': False}

    def _emit(self, kind, text, out):
        if not self.started[kind]:
            text = text.lstrip()
            if not text:
                return
            self.started[kind] = True
        if text:
            out.append((kind, text))

    @staticmethod
    def _held(buf, tag):
        """How many characters at the end of buf may be the start of tag."""
        for n in range(min(len(tag) - 1, len(buf)), 0, -1):
            if tag.startswith(buf[-n:]):
                return n
        return 0

    def feed(self, text):
        self.buf += text
        out = []
        while True:
            if self.state == 'think':
                i = self.buf.find(self.CLOSE_THINK)
                if i >= 0:
                    self._emit('reasoning', self.buf[:i], out)
                    self.buf, self.state = self.buf[i + len(self.CLOSE_THINK):], 'content'
                    continue
                keep = self._held(self.buf, self.CLOSE_THINK)
                self._emit('reasoning', self.buf[:len(self.buf) - keep], out)
            elif self.state == 'content':
                i = self.buf.find(self.OPEN_CALL)
                if i >= 0:
                    self._emit('content', self.buf[:i], out)
                    self.buf, self.state = self.buf[i + len(self.OPEN_CALL):], 'call'
                    continue
                keep = self._held(self.buf, self.OPEN_CALL)
                self._emit('content', self.buf[:len(self.buf) - keep], out)
            else:
                i = self.buf.find(self.CLOSE_CALL)
                if i >= 0:
                    self.buf, self.state = self.buf[i + len(self.CLOSE_CALL):], 'content'
                    continue
                keep = self._held(self.buf, self.CLOSE_CALL)
            self.buf = self.buf[len(self.buf) - keep:]
            return out

    def finish(self):
        out = []
        if self.state in ('think', 'content'):
            self._emit('reasoning' if self.state == 'think' else 'content', self.buf, out)
        self.buf = ''
        return out


class StopFilter:
    """Cuts the answer at the first stop string, holding back what could still turn into one."""

    def __init__(self, stops):
        self.stops, self.buf, self.done = stops, '', False
        self.hold = max((len(s) for s in stops), default=1) - 1

    def feed(self, text):
        if not self.stops:
            return text
        if self.done:
            return ''
        self.buf += text
        cuts = [i for i in (self.buf.find(s) for s in self.stops) if i >= 0]
        if cuts:
            out, self.buf, self.done = self.buf[:min(cuts)], '', True
            return out
        safe = max(0, len(self.buf) - self.hold)
        out, self.buf = self.buf[:safe], self.buf[safe:]
        return out

    def finish(self):
        out, self.buf = ('' if self.done else self.buf), ''
        return out


def tool_call_objects(calls):
    """The calls parse_reply read -> the `tool_calls` of an OpenAI message."""
    return [{'index': i, 'id': 'call_' + secrets.token_hex(8), 'type': 'function',
             'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'], ensure_ascii=False)}} for i, call in enumerate(calls)]


# ---------------------------------------------------------------------------- the model
class Engine:
    """The loaded model behind a lock: one generation at a time (one KV cache)."""

    def __init__(self, session, tokenizer, name, context_len, reply_cap, defaults):
        self.session, self.tokenizer, self.name, self.context_len, self.reply_cap = session, tokenizer, name, context_len, reply_cap
        self.defaults = defaults
        self.lock = threading.Lock()
        self.created = int(time.time())

    def job(self, body, kind):
        """A request body -> everything a generation needs."""
        if body.get('n', 1) != 1:
            raise ApiError(400, "only n = 1 is supported", code='unsupported_parameter')
        d = self.defaults

        def number(key, kind_):
            value = body.get(key)                                  # null means "not given", as in the OpenAI API
            try:
                return d[key] if value is None else kind_(value)
            except (TypeError, ValueError):
                raise ApiError(400, f"'{key}' must be a number")
        job = {'kind': kind, 'stream': bool(body.get('stream')), 'stop': stop_list(body.get('stop')),
               'usage': bool((body.get('stream_options') or {}).get('include_usage')),
               'temperature': number('temperature', float), 'top_p': number('top_p', float), 'top_k': number('top_k', int), 'seed': body.get('seed')}
        if not 0 <= job['temperature'] <= 5 or not 0 < job['top_p'] <= 1 or job['top_k'] < 0:
            raise ApiError(400, 'temperature must be in [0, 5], top_p in (0, 1], top_k >= 0')
        wanted = next((body[k] for k in ('max_completion_tokens', 'max_tokens') if body.get(k) is not None), self.reply_cap if kind == 'chat' else 16)
        if not isinstance(wanted, int) or isinstance(wanted, bool) or wanted < 1:
            raise ApiError(400, 'max_tokens must be a positive integer')
        job['max_new'] = min(wanted, max(1, self.context_len // 2))
        if kind == 'chat':
            job['effort'] = effort_of(body, d['effort'])
            messages = convert_messages(body.get('messages'))
            tools = convert_tools(body.get('tools'), body.get('tool_choice'))
            try:
                job['prompt'] = C.chat_prompt(messages, self.tokenizer, self.context_len - job['max_new'], tools, job['effort'])
            except ValueError as e:
                raise ApiError(400, str(e), code='context_length_exceeded' if 'cap' in str(e) else None)
        else:
            prompt = body.get('prompt')
            if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
                prompt = prompt[0]
            if not isinstance(prompt, str):
                raise ApiError(400, "'prompt' must be a string")
            ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids or [C.ENDOFTEXT]
            if len(ids) >= self.context_len:
                raise ApiError(400, f'the prompt has {len(ids)} tokens, the context is {self.context_len}', code='context_length_exceeded')
            job['prompt'], job['effort'] = ids, 'off'
            job['max_new'] = min(job['max_new'], self.context_len - len(ids))
        return job

    def run(self, job, emit, gone=lambda: False):
        """Generates; emit(kind, text) gets the pieces ('reasoning', 'content'). -> the result of chat.generate with the parsed reply added."""
        splitter = Splitter(job['effort']) if job['kind'] == 'chat' else None
        stop = StopFilter(job['stop'])

        def route(kind, text):
            text = stop.feed(text) if kind == 'content' else text
            if text:
                emit(kind, text)

        def on_text(piece):
            for kind, text in (splitter.feed(piece) if splitter else [('content', piece)]):
                route(kind, text)

        with self.lock:
            rng = np.random.default_rng(job['seed'] if isinstance(job['seed'], int) else secrets.randbits(63))
            result = chat.generate(self.session, self.tokenizer, job['prompt'], job['max_new'], job['temperature'], job['top_p'], job['top_k'], rng,
                                   on_text, lambda: stop.done or gone())
        for kind, text in (splitter.finish() if splitter else []):
            route(kind, text)
        if tail := stop.finish():
            emit('content', tail)
        result['parsed'] = C.parse_reply(result['token_ids'], self.tokenizer, job['effort']) if job['kind'] == 'chat' else None
        calls = result['parsed']['tool_calls'] if result['parsed'] else []
        reason = result['stop_reason']
        result['finish_reason'] = 'tool_calls' if calls else 'stop' if reason in ('eos', 'stop') else 'length'
        return result


# ---------------------------------------------------------------------------- HTTP
def make_handler(engine, api_key=None, cors=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        server_version = 'v0id'

        def log_message(self, fmt, *args):
            sys.stderr.write(f'{self.address_string()} {fmt % args}\n')

        # ---- plumbing
        def headers_out(self, status, content_type, length=None):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            if length is not None:
                self.send_header('Content-Length', str(length))
            else:                                                  # a stream: no length, it ends when the connection closes
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
            if cors:
                self.send_header('Access-Control-Allow-Origin', cors)
                self.send_header('Vary', 'Origin')
            self.end_headers()

        def json_out(self, status, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.headers_out(status, 'application/json', len(data))
            self.wfile.write(data)

        def error_out(self, status, message, kind='invalid_request_error', code=None):
            self.json_out(status, {'error': {'message': message, 'type': kind, 'param': None, 'code': code}})

        def authorized(self):
            if not api_key:
                return True
            given = self.headers.get('Authorization', '')
            return given.startswith('Bearer ') and hmac.compare_digest(given[7:].encode(), api_key.encode())

        def body(self):
            try:
                length = int(self.headers.get('Content-Length') or 0)
            except ValueError:
                raise ApiError(400, 'bad Content-Length')
            if length > MAX_BODY:
                raise ApiError(413, f'the request is larger than {MAX_BODY >> 20} MiB')
            try:
                body = json.loads(self.rfile.read(length) or b'{}')
            except ValueError as e:
                raise ApiError(400, f'the body is not JSON: {e}')
            if not isinstance(body, dict):
                raise ApiError(400, 'the body must be a JSON object')
            return body

        def sse(self, obj):
            try:
                self.wfile.write(b'data: ' + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()) + b'\n\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise ClientGone()

        # ---- routes
        def do_OPTIONS(self):
            self.send_response(204)
            if cors:
                self.send_header('Access-Control-Allow-Origin', cors)
                self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            path = self.path.split('?')[0].rstrip('/')
            if path == '/health':
                return self.json_out(200, {'status': 'ok', 'model': engine.name})
            if not self.authorized():
                return self.error_out(401, 'Incorrect API key provided.', 'invalid_request_error', 'invalid_api_key')
            card = {'id': engine.name, 'object': 'model', 'created': engine.created, 'owned_by': 'v0id', 'context_length': engine.context_len}
            if path == '/v1/models':
                return self.json_out(200, {'object': 'list', 'data': [card]})
            if path == f'/v1/models/{engine.name}':
                return self.json_out(200, card)
            self.error_out(404, f'unknown path {path}', code='not_found')

        def do_POST(self):
            path = self.path.split('?')[0].rstrip('/')
            try:
                if not self.authorized():
                    return self.error_out(401, 'Incorrect API key provided.', 'invalid_request_error', 'invalid_api_key')
                if path not in ('/v1/chat/completions', '/v1/completions'):
                    return self.error_out(404, f'unknown path {path}' + (' (embeddings are not supported)' if 'embeddings' in path else ''), code='not_found')
                kind = 'chat' if path.endswith('chat/completions') else 'text'
                job = engine.job(self.body(), kind)
                self.stream_out(job) if job['stream'] else self.complete_out(job)
            except ApiError as e:
                self.error_out(e.status, str(e), e.kind, e.code)
            except ClientGone:
                self.close_connection = True
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as e:                                   # a bug or a numeric failure: say so, keep serving
                sys.stderr.write(f'error: {type(e).__name__}: {e}\n')
                try:
                    self.error_out(500, f'{type(e).__name__}: {e}', 'server_error')
                except OSError:
                    pass

        # ---- the answers
        def ids(self, kind):
            return ('chatcmpl-' if kind == 'chat' else 'cmpl-') + secrets.token_hex(12)

        def usage(self, job, result):
            n = len(result['token_ids'])
            return {'prompt_tokens': len(job['prompt']), 'completion_tokens': n, 'total_tokens': len(job['prompt']) + n}

        def complete_out(self, job):
            parts = {'reasoning': [], 'content': []}
            result = engine.run(job, lambda kind, text: parts[kind].append(text))
            reasoning, content = ''.join(parts['reasoning']).strip(), ''.join(parts['content']).strip()
            base = {'id': self.ids(job['kind']), 'created': int(time.time()), 'model': engine.name, 'usage': self.usage(job, result)}
            if job['kind'] == 'chat':
                message = {'role': 'assistant', 'content': content}
                if reasoning:
                    message['reasoning_content'] = reasoning
                calls = tool_call_objects(result['parsed']['tool_calls'])
                if calls:
                    message['tool_calls'] = calls
                    message['content'] = content or None
                choice = {'index': 0, 'message': message, 'finish_reason': result['finish_reason'], 'logprobs': None}
                return self.json_out(200, {**base, 'object': 'chat.completion', 'choices': [choice]})
            choice = {'index': 0, 'text': ''.join(parts['content']), 'finish_reason': result['finish_reason'], 'logprobs': None}
            self.json_out(200, {**base, 'object': 'text_completion', 'choices': [choice]})

        def stream_out(self, job):
            chat_kind = job['kind'] == 'chat'
            base = {'id': self.ids(job['kind']), 'created': int(time.time()), 'model': engine.name,
                    'object': 'chat.completion.chunk' if chat_kind else 'text_completion'}
            self.headers_out(200, 'text/event-stream')
            self.close_connection = True                        # the body runs until the connection closes
            self.wfile.flush()

            def chunk(delta=None, text=None, finish=None, **extra):
                choice = {'index': 0, 'finish_reason': finish, 'logprobs': None}
                if chat_kind:
                    choice['delta'] = delta or {}
                else:
                    choice['text'] = text or ''
                return {**base, 'choices': [choice], **extra}

            if chat_kind:
                self.sse(chunk({'role': 'assistant', 'content': ''}))

            def emit(kind, text):
                if chat_kind:
                    self.sse(chunk({'reasoning_content' if kind == 'reasoning' else 'content': text}))
                else:
                    self.sse(chunk(text=text))

            gone = [False]

            def emit_safely(kind, text):
                try:
                    emit(kind, text)
                except ClientGone:
                    gone[0] = True

            result = engine.run(job, emit_safely, lambda: gone[0])
            if gone[0]:
                return
            calls = tool_call_objects(result['parsed']['tool_calls']) if chat_kind else []
            if calls:
                self.sse(chunk({'tool_calls': calls}))
            self.sse(chunk(finish=result['finish_reason']))
            if job['usage']:
                self.sse({**base, 'choices': [], 'usage': self.usage(job, result)})
            self.sse(b'[DONE]')

    return Handler


def serve(engine, host='0.0.0.0', port=8000, api_key=None, cors=None):
    """-> a ThreadingHTTPServer (not started): server.serve_forever() runs it, server.server_address says where it listens."""
    server = ThreadingHTTPServer((host, port), make_handler(engine, api_key, cors))
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle')
    parser.add_argument('--backend', choices=[b for b in BACKENDS if b in ('cpp', 'zig', 'cuda', 'go', 'java', 'rust')], default='cpp')
    parser.add_argument('--threads', type=int, help='CPU threads (default: min(cores, 8))')
    parser.add_argument('--rebuild', action='store_true', help='regenerate and recompile the kernels')
    parser.add_argument('--host', default='0.0.0.0', help='the address to listen on (default: every interface; 127.0.0.1 for this machine only)')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--api-key', default=os.environ.get('V0ID_API_KEY'), help='require "Authorization: Bearer KEY" (default: $V0ID_API_KEY, else none)')
    parser.add_argument('--cors', metavar='ORIGIN', help='allow browser pages from ORIGIN (or *) to call the API; off by default')
    parser.add_argument('--model-name', help='the model id in the API (default: the name of the bundle)')
    parser.add_argument('--effort', choices=C.EFFORTS, default='off', help='the thinking of a request that does not say (default: off)')
    parser.add_argument('--temperature', type=float, default=.8)
    parser.add_argument('--top-p', type=float, default=.9)
    parser.add_argument('--top-k', type=int, default=40)
    args = parser.parse_args()

    t0 = time.perf_counter()
    meta, config, state, tokenizer_json = load_bundle(args.bundle)
    cfg = config_from_dict(config)
    tokenizer = Tokenizer.from_str(tokenizer_json)
    tokenizer.encode_special_tokens = True
    session = create(args.backend, cfg, state, args.bundle, threads=args.threads, rebuild=args.rebuild)
    del state
    name = args.model_name or meta.get('name') or os.path.splitext(os.path.basename(args.bundle))[0]
    engine = Engine(session, tokenizer, name, cfg.context_len, meta.get('reply_cap') or 256,
                    {'effort': args.effort, 'temperature': args.temperature, 'top_p': args.top_p, 'top_k': args.top_k})
    server = serve(engine, args.host, args.port, args.api_key, args.cors)
    host, port = server.server_address[:2]
    print(f'{name} ({meta.get("dtype")}, {args.backend}, context {cfg.context_len}) loaded in {time.perf_counter() - t0:.1f}s', file=sys.stderr)
    print(f'serving the OpenAI API on http://{host}:{port}/v1' + (' with an API key' if args.api_key else ''), file=sys.stderr)
    if not args.api_key and host not in ('127.0.0.1', 'localhost', '::1'):
        print(f'warning: no --api-key and {host} is not local: anyone who can reach port {port} can use the model', file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

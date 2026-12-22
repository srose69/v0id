// v0id text layer in plain JavaScript (browser and Node, no dependencies): a byte-level BPE tokenizer for a
// tokenizer.json, the chat prompt format, a streaming detokenizer, the sampler and the generation loop. It behaves
// like text/c/v0id_text.c, text/go and the Python training code.

// BEGIN GENERATED specials (text/gen_specials.py from training/chatml.py, do not edit)
export const ENDOFTEXT = 0, IM_START = 1, IM_END = 2, OBJECT_REF_START = 3, OBJECT_REF_END = 4, BOX_START = 5, BOX_END = 6, QUAD_START = 7, QUAD_END = 8, VISION_START = 9, VISION_END = 10, VISION_PAD = 11, IMAGE_PAD = 12, VIDEO_PAD = 13, TOOL_CALL = 14, END_TOOL_CALL = 15, FIM_PREFIX = 16, FIM_MIDDLE = 17, FIM_SUFFIX = 18, FIM_PAD = 19, REPO_NAME = 20, FILE_SEP = 21, TOOL_RESPONSE = 22, END_TOOL_RESPONSE = 23, THINK = 24, END_THINK = 25, AUDIO_START = 26, AUDIO_END = 27, TTS_PAD = 28, TTS_TEXT_BOS = 29, TTS_TEXT_EOD = 30, TTS_TEXT_BOS_SINGLE = 31, AUDIO_PAD = 32, SPECIALS = 33, PAD = ENDOFTEXT, EOS = IM_END;
export const ROLE_SYSTEM = 0, ROLE_USER = 1, ROLE_ASSISTANT = 2, ROLE_TOOL = 3;
export const EFFORTS = ["xhigh", "high", "low", "off"];
export const FMT = {SYSTEM: "system\nReasoning effort is set to ", ASSISTANT: "assistant\n", TOOL: "tool\n", NEWLINE: "\n", TOOLS_HEAD: "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", TOOLS_MID: "</tools>\n\nIf you choose to call a function, use exactly this format:\n", TOOLS_EXAMPLE: "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"};
// Every special token a model may not emit: all but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call> and </tool_call>.
export const DEFAULT_BANNED = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31, 32];
// END GENERATED specials

// What \s means in the pre-tokenizer pattern: the White_Space property (JS's own \s also has U+FEFF and lacks U+0085).
const WS = '[\\t-\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]';
const NOT_WS = `[^\\t-\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]`;
const PATTERN = new RegExp(`'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\t-\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000\\p{L}\\p{N}]+|${WS}+(?!${NOT_WS})|${WS}+`, 'gu');
const REPLACEMENT = [0xEF, 0xBF, 0xBD];
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8');

function byteTables() {
  const toChar = new Array(256), fromCode = new Map();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    const plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const code = plain ? b : 256 + n++;
    toChar[b] = String.fromCodePoint(code);
    fromCode.set(code, b);
  }
  return { toChar, fromCode };
}

// Looks at the start of bytes[i..]: {n > 0: a valid sequence of n bytes}, {n: 0, bad}: an invalid one whose maximal
// invalid prefix is `bad` bytes, {n: -1}: a valid prefix cut off by the end.
function utf8Step(p, i) {
  const b = p[i];
  let need, lo = 0x80, hi = 0xBF;
  if (b < 0x80) return { n: 1, bad: 0 };
  if (b >= 0xC2 && b <= 0xDF) need = 2;
  else if (b >= 0xE0 && b <= 0xEF) { need = 3; if (b === 0xE0) lo = 0xA0; if (b === 0xED) hi = 0x9F; }
  else if (b >= 0xF0 && b <= 0xF4) { need = 4; if (b === 0xF0) lo = 0x90; if (b === 0xF4) hi = 0x8F; }
  else return { n: 0, bad: 1 };
  for (let k = 1; k < need; k++) {
    if (i + k >= p.length) return { n: -1, bad: k };
    if (p[i + k] < lo || p[i + k] > hi) return { n: 0, bad: k };
    lo = 0x80; hi = 0xBF;
  }
  return { n: need, bad: 0 };
}

export class Tokenizer {
  constructor(json) {
    const file = typeof json === 'string' ? JSON.parse(json) : json;
    const vocab = file?.model?.vocab, merges = file?.model?.merges;
    if (!vocab || !merges || Object.keys(vocab).length < SPECIALS + 256) throw new Error('not a byte-level BPE tokenizer.json');
    const { toChar, fromCode } = byteTables();
    this.vocab = new Map(Object.entries(vocab));
    let maxId = 0;
    for (const id of this.vocab.values()) maxId = Math.max(maxId, id);
    this.bytes = new Array(maxId + 1).fill(null);
    this.maxTokenBytes = 0;
    for (const [spelling, id] of this.vocab) {
      const raw = [];
      let plain = true;
      for (const ch of spelling) {
        const b = fromCode.get(ch.codePointAt(0));
        if (b === undefined) { plain = false; break; }
        raw.push(b);
      }
      if (plain) {                            // a special token decodes to its spelling
        this.bytes[id] = Uint8Array.from(raw);
        this.maxTokenBytes = Math.max(this.maxTokenBytes, raw.length);
      }
    }
    this.byteId = toChar.map((ch) => {
      const id = this.vocab.get(ch);
      if (id === undefined) throw new Error('the vocabulary lacks a byte');
      return id;
    });
    this.ranks = new Map();
    this.merged = [];
    for (const m of merges) {
      const pair = typeof m === 'string' ? m.split(' ') : m;
      if (pair.length !== 2) continue;
      const a = this.vocab.get(pair[0]), b = this.vocab.get(pair[1]), c = this.vocab.get(pair[0] + pair[1]);
      if (a === undefined || b === undefined || c === undefined) continue;
      const key = a * 4294967296 + b;
      if (this.ranks.has(key)) continue;
      this.ranks.set(key, this.merged.length);
      this.merged.push(c);
    }
  }

  get vocabSize() { return this.bytes.length; }

  rank(a, b) { const r = this.ranks.get(a * 4294967296 + b); return r === undefined ? -1 : r; }

  word(bytes, out) {
    const m = bytes.length;
    const id = new Int32Array(m), next = new Int32Array(m), prev = new Int32Array(m);
    for (let i = 0; i < m; i++) { id[i] = this.byteId[bytes[i]]; prev[i] = i - 1; next[i] = i + 1; }
    next[m - 1] = -1;
    const heap = []; // [rank, pos, a, b], smallest rank then smallest position first
    const less = (x, y) => x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]);
    const push = (v) => {
      let i = heap.length;
      heap.push(v);
      while (i > 0) {
        const up = (i - 1) >> 1;
        if (!less(v, heap[up])) break;
        heap[i] = heap[up];
        i = up;
      }
      heap[i] = v;
    };
    const pop = () => {
      const top = heap[0], v = heap.pop();
      if (heap.length > 0) {
        let i = 0;
        for (;;) {
          const l = 2 * i + 1, r = l + 1;
          let s = i, cur = v;
          if (l < heap.length && less(heap[l], cur)) { s = l; cur = heap[l]; }
          if (r < heap.length && less(heap[r], cur)) s = r;
          if (s === i) break;
          heap[i] = heap[s];
          i = s;
        }
        heap[i] = v;
      }
      return top;
    };
    for (let i = 0; i + 1 < m; i++) {
      const r = this.rank(id[i], id[i + 1]);
      if (r >= 0) push([r, i, id[i], id[i + 1]]);
    }
    while (heap.length) {
      const [rank, l, a, b] = pop();
      const r = next[l];
      if (id[l] !== a || r < 0 || id[r] !== b) continue;
      id[l] = this.merged[rank];
      next[l] = next[r];
      if (next[r] >= 0) prev[next[r]] = l;
      id[r] = -1;
      if (prev[l] >= 0) { const pr = this.rank(id[prev[l]], id[l]); if (pr >= 0) push([pr, prev[l], id[prev[l]], id[l]]); }
      if (next[l] >= 0) { const nr = this.rank(id[l], id[next[l]]); if (nr >= 0) push([nr, l, id[l], id[next[l]]]); }
    }
    for (let i = 0; i >= 0; i = next[i]) out.push(id[i]);
  }

  // Text -> ids. The spellings of special tokens in the text are ordinary text.
  encode(text) {
    const out = [];
    for (const match of text.matchAll(PATTERN)) this.word(encoder.encode(match[0]), out);
    return out;
  }

  // ids -> text, a special token as its spelling ("<think>"), invalid byte sequences become U+FFFD.
  decode(ids) {
    const stream = new Stream();
    let text = '';
    for (const id of ids) text += stream.push(this, id);
    return text + stream.flush();
  }

  // The ids that make the model answer a conversation that ends with a user or tool message (training/chatml.py is the reference):
  // the system turn (the effort and the tools), the messages, the generation prompt. messages: [{role, text, reasoning?, calls?}] with the
  // role one of 'system', 'user', 'assistant', 'tool'; an assistant message may carry its thinking and its tool calls as finished text
  // bodies. tools: the text of the tool schemas (one JSON object and a newline each) or null. The newest messages that fit maxContext
  // tokens are kept; the newest one is cut from the left when it alone is too long. Text is plain: it never becomes a control token.
  chatPrompt(messages, maxContext = 384, { effort = 'high', tools = null } = {}) {
    const last = messages[messages.length - 1];
    if (!last || (last.role !== 'user' && last.role !== 'tool') || !strip(last.text ?? '')) throw new Error('the conversation must end with a non-empty user or tool message');
    if (!EFFORTS.includes(effort)) throw new Error(`unknown effort ${effort}`);
    for (const m of messages) if (!ROLES.includes(m.role)) throw new Error(`unknown role ${m.role}`);
    const head = [IM_START, ...this.encode(FMT.SYSTEM + effort + '.')];
    if (tools) append(head, [...this.encode(FMT.TOOLS_HEAD + tools + FMT.TOOLS_MID), TOOL_CALL, ...this.encode(FMT.TOOLS_EXAMPLE), END_TOOL_CALL]);
    head.push(IM_END, ...this.encode(FMT.NEWLINE));
    const tail = [IM_START, ...this.encode(FMT.ASSISTANT), THINK];
    if (effort === 'off') tail.push(END_THINK);
    let budget = maxContext - head.length - tail.length;
    if (budget < 1) throw new Error('the context cap leaves no room next to the system turn');
    const turns = []; // newest first
    for (let i = messages.length - 1; i >= 0; i--) {
      const ids = this.turn(messages[i]);
      if (ids.length <= budget) { turns.push(ids); budget -= ids.length; continue; }
      if (!turns.length) {                                   // the newest turn alone is too long: keep the end of its text
        const m = messages[i];
        const before = [IM_START, ...this.encode(m.role + '\n')];
        const after = [...(m.role === 'tool' ? this.encode('\n') : []), IM_END, ...this.encode(FMT.NEWLINE)];
        const room = budget - before.length - after.length;
        let content = this.encode(m.text ?? '');
        content = room > 0 ? content.slice(Math.max(0, content.length - room)) : [];
        const original = (m.text ?? '').includes('\ufffd');
        while (content.length && !original && this.decode(content).includes('\ufffd')) content = content.slice(1); // ...at a UTF-8 boundary
        if (!content.length) throw new Error('the context cap is too small to fit a character');
        turns.push([...before, ...content, ...after]);
      }
      break;
    }
    const out = head;
    for (let i = turns.length - 1; i >= 0; i--) append(out, turns[i]);
    append(out, tail);
    return out;
  }

  // One message as ids.
  turn(m) {
    const text = m.text ?? '';
    if (m.role === 'system' || m.role === 'user') return [IM_START, ...this.encode(m.role + '\n' + text), IM_END, ...this.encode(FMT.NEWLINE)];
    if (m.role === 'tool') return [IM_START, ...this.encode(FMT.TOOL + text + '\n'), IM_END, ...this.encode(FMT.NEWLINE)];
    const ids = [IM_START, ...this.encode(FMT.ASSISTANT), THINK];
    append(ids, this.encode(strip(m.reasoning ?? '')));
    ids.push(END_THINK);
    append(ids, this.encode(strip(text)));
    for (const call of m.calls ?? []) ids.push(TOOL_CALL, ...this.encode(call), END_TOOL_CALL);
    ids.push(IM_END);
    append(ids, this.encode(FMT.NEWLINE));
    return ids;
  }
}

const ROLES = ['system', 'user', 'assistant', 'tool'];

// str.strip(" \t\r\n\f\v"): ASCII whitespace only, the same in every language port.
function strip(text) {
  let a = 0, b = text.length;
  while (a < b && ' \t\r\n\f\v'.includes(text[a])) a++;
  while (b > a && ' \t\r\n\f\v'.includes(text[b - 1])) b--;
  return text.slice(a, b);
}

function append(out, ids) {
  for (let i = 0; i < ids.length; i++) out.push(ids[i]);
}

// Incremental detokenizer that never emits half a character.
export class Stream {
  constructor() { this.pending = []; }

  push(tok, id) {
    const bytes = tok.bytes[id];
    if (!bytes) return '';
    const all = Uint8Array.from([...this.pending, ...bytes]);
    this.pending = [];
    const out = [];
    for (let i = 0; i < all.length;) {
      const r = utf8Step(all, i);
      if (r.n > 0) { for (let k = 0; k < r.n; k++) out.push(all[i + k]); i += r.n; }
      else if (r.n < 0) { this.pending = Array.from(all.subarray(i)); break; }
      else { out.push(...REPLACEMENT); i += r.bad; }
    }
    return decoder.decode(Uint8Array.from(out));
  }

  flush() {
    if (!this.pending.length) return '';
    this.pending = [];
    return '�';
  }
}

// xoshiro256** seeded through splitmix64: the same stream in every language port.
export class Rng {
  constructor(seed) {
    const M = (1n << 64n) - 1n;
    let x = BigInt.asUintN(64, BigInt(seed));
    this.s = [];
    for (let i = 0; i < 4; i++) {
      x = (x + 0x9E3779B97F4A7C15n) & M;
      let z = x;
      z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M;
      z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M;
      this.s.push(z ^ (z >> 31n));
    }
  }

  next() { // a BigInt of 64 bits
    const M = (1n << 64n) - 1n, s = this.s;
    const rotl = (v, k) => ((v << BigInt(k)) | (v >> BigInt(64 - k))) & M;
    const result = (rotl((s[1] * 5n) & M, 7) * 9n) & M;
    const t = (s[1] << 17n) & M;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
  }

  uniform() { return Number(this.next() >> 11n) / 9007199254740992; }
}


// The next token from the logits: banned ids are excluded, then temperature, top-k, top-p and a draw. Ties are ordered
// by id. Returns -1 if nothing can be chosen (everything banned, or a non-finite logit).
export function sample(logits, banned, { temperature = 0.8, topP = 0.9, topK = 40 }, rng) {
  for (let i = 0; i < logits.length; i++) if (!Number.isFinite(logits[i])) return -1;
  const skip = new Uint8Array(logits.length);
  for (const b of banned) if (b >= 0 && b < skip.length) skip[b] = 1;
  const inv = temperature > 0 ? Math.fround(1 / Math.fround(temperature)) : 1;
  let limit = topK > 0 ? topK : logits.length;
  if (temperature <= 0) limit = 1;
  const small = limit <= 128;
  let c = []; // [value, id], best first
  for (let i = 0; i < logits.length; i++) {
    if (skip[i]) continue;
    const v = temperature > 0 ? Math.fround(logits[i] * inv) : logits[i];
    if (!small) { c.push([v, i]); continue; }
    if (c.length === limit && !(v > c[c.length - 1][0])) continue;
    if (c.length < limit) c.push(null);
    let j = c.length - 1;
    while (j > 0 && v > c[j - 1][0]) { c[j] = c[j - 1]; j--; }
    c[j] = [v, i];
  }
  if (!c.length) return -1;
  if (!small) { c.sort((a, b) => b[0] - a[0]); if (c.length > limit) c = c.slice(0, limit); }
  if (temperature <= 0 || c.length === 1) return c[0][1];
  const top = c[0][0];
  const prob = c.map(([v]) => Math.exp(v - top));
  const sum = prob.reduce((a, b) => a + b, 0);
  let cum = 0, kept = 0, keep = 0;
  for (let j = 0; j < c.length; j++) {
    prob[j] /= sum;
    if (j > 0 && !(cum < Math.fround(topP))) break;
    cum += prob[j];
    kept = cum;
    keep = j + 1;
  }
  const u = rng.uniform() * kept;
  let acc = 0, pick = c[keep - 1][1];
  for (let j = 0; j < keep; j++) {
    acc += prob[j];
    if (acc > u) { pick = c[j][1]; break; }
  }
  return pick;
}

// A reply as text (what generate() streams) -> { reasoning, content, toolCalls }. With the effort `off` the prompt has closed the thinking;
// otherwise the reply starts inside it (and without </think> it is all reasoning). A tool call is a <tool_call>...</tool_call> block, its
// arguments are JSON when they parse and text otherwise. From the text the control tokens cannot be told from the same words typed as text;
// training/chatml.py parse_reply, which reads the ids, is the exact one.
export function parseReply(text, effort = 'high') {
  let reasoning = null, rest = text;
  if (effort !== 'off') {
    const cut = rest.indexOf('</think>');
    if (cut >= 0) { reasoning = rest.slice(0, cut); rest = rest.slice(cut + 8); } else { reasoning = rest; rest = ''; }
  }
  const toolCalls = [];
  const content = rest.replace(/<tool_call>([\s\S]*?)<\/tool_call>/g, (_, body) => { toolCalls.push(parseCall(body)); return ''; });
  return { reasoning, content, toolCalls };
}

function parseCall(body) {
  const name = /<function=([^>\n]*)>/.exec(body)?.[1] ?? '';
  const args = {};
  for (const m of body.matchAll(/<parameter=([^>\n]*)>\n([\s\S]*?)\n<\/parameter>/g)) {
    try { args[m[1]] = JSON.parse(m[2]); } catch { args[m[1]] = m[2]; }
  }
  return { name, arguments: args };
}

// Continues the prompt with a model until <|im_end|> or <|endoftext|>, maxNew tokens or the end of the context. forward(ids, pos0, wantLogits)
// returns the next-token logits (a Float32Array) when asked. onText gets every piece of text that became complete; the
// loop yields to the event loop about every 12 ms so a page stays responsive; signal (an AbortSignal) stops it.
export async function generate({ tok, forward, contextLen, chunk = 128, prompt, maxNew = 120, sampling = {}, rng, onText, signal }) {
  if (!prompt.length || prompt.length >= contextLen) throw new Error('the prompt does not fit the context');
  let logits;
  for (let i = 0; i < prompt.length; i += chunk) {
    const end = Math.min(prompt.length, i + chunk);
    logits = forward(prompt.slice(i, end), i, end === prompt.length);
    await new Promise((r) => setTimeout(r, 0));
  }
  const stream = new Stream(), generated = [];
  let pos = prompt.length, reason = 'max_new_tokens', last = Date.now();
  for (let step = 0; step < maxNew; step++) {
    if (signal?.aborted) { reason = 'aborted'; break; }
    const id = sample(logits, DEFAULT_BANNED, sampling, rng);
    if (id < 0) throw new Error('no token can be sampled (non-finite logits)');
    if (id === IM_END || id === ENDOFTEXT) { reason = 'eos'; break; }
    generated.push(id);
    const text = stream.push(tok, id);
    if (text && onText) onText(text);
    if (step + 1 === maxNew) break;
    if (pos >= contextLen) { reason = 'context'; break; }
    logits = forward([id], pos++, true);
    if (Date.now() - last > 12) { await new Promise((r) => setTimeout(r, 0)); last = Date.now(); }
  }
  const tail = stream.flush();
  if (tail && onText) onText(tail);
  return { ids: generated, reason };
}

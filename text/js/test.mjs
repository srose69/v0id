// node --test text/js/test.mjs   (needs V0T_FIXTURES, the file tests/test_text_ports.py generates)
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Tokenizer, Stream, Rng, sample, parseReply, DEFAULT_BANNED } from './v0text.js';

const path = process.env.V0T_FIXTURES;
const skip = path ? false : 'V0T_FIXTURES is not set';
const fx = path ? JSON.parse(fs.readFileSync(path, 'utf8')) : null;
const tok = fx ? new Tokenizer(fx.tokenizer) : null;

test('encode matches the reference', { skip }, () => {
  for (const [text, ids] of fx.encode) assert.deepEqual(tok.encode(text), ids, JSON.stringify(text));
});

test('decode and the stream match the reference', { skip }, () => {
  for (const [ids, b64] of fx.decode) {
    const want = Buffer.from(b64, 'base64').toString('utf8');
    assert.equal(tok.decode(ids), want, JSON.stringify(ids));
    const st = new Stream();
    let text = '';
    for (const id of ids) text += st.push(tok, id);
    assert.equal(text + st.flush(), want);
  }
});

test('chat prompt matches the reference, errors included', { skip }, () => {
  let prompts = 0, refusals = 0;
  for (const c of fx.chat) {
    const messages = c.messages.map((m) => ({ role: m.role, text: m.text, reasoning: m.reasoning ?? undefined, calls: m.calls }));
    const options = { effort: c.effort, tools: c.tools };
    if (c.ids === null) { assert.throws(() => tok.chatPrompt(messages, c.cap, options), JSON.stringify(c.messages)); refusals++; }
    else { assert.deepEqual(tok.chatPrompt(messages, c.cap, options), c.ids, JSON.stringify([c.messages, c.cap, c.effort])); prompts++; }
  }
  assert.ok(prompts > 150 && refusals > 10, `${prompts} prompts and ${refusals} refusals`);
});

test('a reply is read back into thinking, an answer and tool calls', () => {
  const call = '<tool_call>\n<function=search>\n<parameter=q>\nv0id\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>';
  assert.deepEqual(parseReply(`let me look</think>sure${call}`), { reasoning: 'let me look', content: 'sure', toolCalls: [{ name: 'search', arguments: { q: 'v0id', n: 3 } }] });
  assert.deepEqual(parseReply('no thinking', 'off'), { reasoning: null, content: 'no thinking', toolCalls: [] });
  assert.deepEqual(parseReply('still thinking'), { reasoning: 'still thinking', content: '', toolCalls: [] });
});

test('the random stream is xoshiro256**', { skip }, () => {
  for (const c of fx.rng) {
    const r = new Rng(BigInt(c.seed));
    for (const want of c.next) assert.equal(r.next().toString(), want);
  }
});

test('the sampler draws what the reference draws', { skip }, () => {
  for (const c of fx.sample) {
    const r = new Rng(BigInt(c.seed));
    const logits = Float32Array.from(c.logits);
    const cfg = { temperature: c.temperature, topP: c.top_p, topK: c.top_k };
    for (let i = 0; i < c.draws.length; i++) assert.equal(sample(logits, c.banned, cfg, r), c.draws[i], `${JSON.stringify(cfg)} draw ${i}`);
  }
  assert.equal(sample(Float32Array.from([1, 2]), [0, 1], { temperature: 0.8, topP: 0.9, topK: 40 }, new Rng(1)), -1);
  assert.deepEqual(DEFAULT_BANNED, fx.banned);
});

// Runs an exported v0id model in the browser (or Node): the kernels as WebAssembly, the weights read in place from
// the wasm memory, the tokenizer and sampler in plain JavaScript (v0text.js).
//
//   import { loadModel } from './v0id.js';
//   const model = await loadModel('./model/');                 // a folder with model.json, v0id.wasm, weights.bin, tokenizer.json
//   const { text } = await model.chat([{ text: 'hello' }], { onText: (s) => out.append(s) });
import { Tokenizer, Rng, generate } from './v0text.js';

export class Model {
  constructor(exports, ctx, meta, tokenizer) {
    this.x = exports;
    this.ctx = ctx;
    this.meta = meta;
    this.tokenizer = tokenizer;
    this.vocab = meta.vocab_size;
    this.contextLen = meta.context_len;
    this.chunk = meta.max_tokens_per_call;
    this.idsPtr = exports.v0id_alloc(this.chunk * 4);
    this.logitsPtr = exports.v0id_alloc(this.vocab * 4);
  }

  // Processes ids at positions pos0..; the KV cache is addressed by position, so pos0 = 0 starts a new conversation.
  // Returns the next-token logits (a view into the wasm memory, valid until the next call) when wantLogits is set.
  forward(ids, pos0, wantLogits = true) {
    if (ids.length < 1 || ids.length > this.chunk || pos0 < 0 || pos0 + ids.length > this.contextLen) throw new RangeError('v0id: tokens or positions out of range');
    new Int32Array(this.x.memory.buffer, this.idsPtr, ids.length).set(ids);
    if (this.x.v0id_forward(this.ctx, this.idsPtr, ids.length, pos0, wantLogits ? 1 : 0, this.logitsPtr) !== 0) throw new Error('v0id_forward failed');
    return wantLogits ? new Float32Array(this.x.memory.buffer, this.logitsPtr, this.vocab) : null;
  }

  async run(prompt, { maxNew = 120, sampling = {}, seed = 42, onText, signal } = {}) {
    const { ids, reason } = await generate({ tok: this.tokenizer, forward: (i, p, w) => this.forward(i, p, w), contextLen: this.contextLen,
      chunk: this.chunk, prompt, maxNew, sampling, rng: new Rng(seed), onText, signal });
    return { ids, reason, text: this.tokenizer.decode(ids) };
  }

  // messages: [{ assistant: false, text }, ...] ending with a user message (older ones are dropped to fit maxContext).
  chat(messages, options = {}) {
    const prompt = this.tokenizer.chatPrompt(messages.map((m) => ({ assistant: !!m.assistant, text: m.text })), options.maxContext ?? Math.min(384, this.contextLen >> 1));
    return this.run(prompt, options);
  }

  // Raw continuation of a text (for models that were not trained as chats).
  complete(text, options = {}) {
    return this.run([2, ...this.tokenizer.encode(text)], options);
  }
}

// base: the URL of the folder. fetchFn: fetch, or anything with the same shape (the Node runner passes one that reads files).
export async function loadModel(base, { onProgress, fetchFn = globalThis.fetch.bind(globalThis) } = {}) {
  const url = (name) => new URL(name, new URL(base, globalThis.location?.href ?? 'file:///')).href;
  const get = async (name) => {
    const r = await fetchFn(url(name));
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r;
  };
  const meta = await (await get('model.json')).json();
  const { instance } = await WebAssembly.instantiate(await (await get(meta.files?.wasm ?? 'v0id.wasm')).arrayBuffer(), {});
  const x = instance.exports;
  const size = meta.weights_bytes;
  const ptr = x.v0id_alloc(size);
  if (!ptr) throw new Error('not enough memory for the weights');
  const response = await get(meta.files?.weights ?? 'weights.bin');
  let done = 0;
  if (response.body?.getReader) {
    const reader = response.body.getReader();
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      new Uint8Array(x.memory.buffer, ptr + done, value.length).set(value);
      done += value.length;
      onProgress?.(done / size);
    }
  } else {
    const bytes = new Uint8Array(await response.arrayBuffer());
    new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
    done = bytes.length;
  }
  if (done !== size) throw new Error(`weights.bin: ${done} bytes, expected ${size}`);
  const tokenizer = new Tokenizer(await (await get(meta.files?.tokenizer ?? 'tokenizer.json')).text());
  const ctx = x.v0id_create(ptr, 1);
  if (!ctx) throw new Error('v0id_create failed');
  return new Model(x, ctx, meta, tokenizer);
}

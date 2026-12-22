// Runs an exported v0id model in the browser (or Node): the kernels as WebAssembly, the weights read in place from
// the wasm memory, the tokenizer and sampler in plain JavaScript (v0text.js). When the page is cross-origin isolated
// (COOP/COEP headers; export/serve.py sends them) the kernels also run on Web Workers that share the wasm memory.
//
//   import { loadModel } from './v0id.js';
//   const model = await loadModel('./model/');                 // a folder with model.json, v0id.wasm, weights.bin, tokenizer.json
//   const { text } = await model.chat([{ text: 'hello' }], { onText: (s) => out.append(s) });
import { Tokenizer, Rng, generate, ENDOFTEXT } from './v0text.js';

const STACK = 1 << 20;      // each worker needs a stack of its own inside the shared memory
const SPIN = 400000;        // how long a worker polls before it sleeps in Atomics.wait (tokens come back to back)

export class Model {
  constructor({ x, memory, ctx, meta, tokenizer, workers = [], genIndex = 0 }) {
    this.x = x;
    this.memory = memory;
    this.ctx = ctx;
    this.meta = meta;
    this.tokenizer = tokenizer;
    this.workers = workers;
    this.genIndex = genIndex;
    this.threads = workers.length + 1;
    this.vocab = meta.vocab_size;
    this.contextLen = meta.context_len;
    this.chunk = meta.max_tokens_per_call;
    this.idsPtr = x.v0id_alloc(this.chunk * 4);
    this.logitsPtr = x.v0id_alloc(this.vocab * 4);
  }

  // Processes ids at positions pos0..; the KV cache is addressed by position, so pos0 = 0 starts a new conversation.
  // Returns the next-token logits (a view into the wasm memory, valid until the next call) when wantLogits is set.
  forward(ids, pos0, wantLogits = true) {
    if (ids.length < 1 || ids.length > this.chunk || pos0 < 0 || pos0 + ids.length > this.contextLen) throw new RangeError('v0id: tokens or positions out of range');
    new Int32Array(this.memory.buffer, this.idsPtr, ids.length).set(ids);
    const want = wantLogits ? 1 : 0;
    if (this.workers.length) {
      if (this.x.v0id_forward_begin(this.ctx, this.idsPtr, ids.length, pos0, want, this.logitsPtr) !== 0) throw new Error('v0id_forward failed');
      Atomics.notify(new Int32Array(this.memory.buffer), this.genIndex, this.workers.length);
      this.x.v0id_forward_finish(this.ctx);
    } else if (this.x.v0id_forward(this.ctx, this.idsPtr, ids.length, pos0, want, this.logitsPtr) !== 0) throw new Error('v0id_forward failed');
    return wantLogits ? new Float32Array(this.memory.buffer, this.logitsPtr, this.vocab) : null;
  }

  // Stops the workers (the page can also just be closed).
  dispose() {
    if (!this.workers.length) return;
    this.x.v0id_destroy(this.ctx);                       // marks the pool as quitting and bumps the generation
    Atomics.notify(new Int32Array(this.memory.buffer), this.genIndex, this.workers.length);
    for (const w of this.workers) w.terminate?.();
    this.workers = [];
  }

  async run(prompt, { maxNew = 120, sampling = {}, seed = 42, onText, signal } = {}) {
    const { ids, reason } = await generate({ tok: this.tokenizer, forward: (i, p, w) => this.forward(i, p, w), contextLen: this.contextLen,
      chunk: this.chunk, prompt, maxNew, sampling, rng: new Rng(seed), onText, signal });
    return { ids, reason, text: this.tokenizer.decode(ids) };
  }

  // messages: [{ role, text, reasoning?, calls? }, ...] ending with a user or tool message; the role is 'system', 'user' (the default),
  // 'assistant' or 'tool' ({ assistant: true } still means the assistant). Older messages are dropped to fit maxContext.
  // options: effort ('xhigh', 'high' (default), 'low', 'off': with off the thinking is closed before the model starts, so the reply is
  // the answer only), tools (the text of the tool schemas, one JSON object and a newline each), maxContext and what run() takes.
  // A reply with thinking reads "reasoning</think>answer"; with calls, <tool_call> and </tool_call> are in the text (see parseReply).
  chat(messages, options = {}) {
    const prompt = this.tokenizer.chatPrompt(messages.map((m) => ({ ...m, role: m.role ?? (m.assistant ? 'assistant' : 'user') })),
      options.maxContext ?? Math.min(384, this.contextLen >> 1), { effort: options.effort ?? 'high', tools: options.tools ?? null });
    return this.run(prompt, options);
  }

  // Raw continuation of a text (no template, no BOS: the first token is the first token of the text).
  complete(text, options = {}) {
    const ids = this.tokenizer.encode(text);
    return this.run(ids.length ? ids : [ENDOFTEXT], options);
  }
}

const isNode = typeof process !== 'undefined' && !!process.versions?.node && typeof window === 'undefined';

// Shared memory needs a cross-origin isolated page (or Node) and Workers.
function canUseThreads() {
  if (typeof SharedArrayBuffer === 'undefined') return false;
  return isNode || (globalThis.crossOriginIsolated === true && typeof Worker !== 'undefined');
}

async function startWorker(module, memory, ctx, tid, stackTop, genIndex) {
  const job = { module, memory, ctx, tid, stackTop, genIndex, spin: SPIN };
  let worker;
  if (isNode) {
    const { Worker } = await import('node:worker_threads');
    worker = new Worker(new URL('./v0id-worker.js', import.meta.url), { workerData: job });
    worker.unref();
    await new Promise((resolve, reject) => { worker.once('message', resolve); worker.once('error', reject); });
  } else {
    worker = new Worker(new URL('./v0id-worker.js', import.meta.url), { type: 'module' });
    await new Promise((resolve, reject) => { worker.onmessage = resolve; worker.onerror = reject; worker.postMessage(job); });
  }
  return worker;
}

// base: the URL of the folder. fetchFn: fetch, or anything with the same shape (the Node runner passes one that reads
// files). threads: 'auto' (all the cores up to 8 when the page can share memory), 1 to stay on one thread, or a number.
export async function loadModel(base, { onProgress, fetchFn = globalThis.fetch.bind(globalThis), threads = 'auto' } = {}) {
  const url = (name) => new URL(name, new URL(base, globalThis.location?.href ?? 'file:///')).href;
  const get = async (name) => {
    const r = await fetchFn(url(name));
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r;
  };
  const meta = await (await get('model.json')).json();
  const cores = globalThis.navigator?.hardwareConcurrency ?? 1;
  const count = threads === 'auto' ? Math.min(cores, 8) : Number(threads);
  const shared = count > 1 && !!meta.files?.wasm_mt && canUseThreads();
  const module = await WebAssembly.compile(await (await get(shared ? meta.files.wasm_mt : meta.files?.wasm ?? 'v0id.wasm')).arrayBuffer());
  const memory = shared ? new WebAssembly.Memory({ initial: 256, maximum: 32768, shared: true }) : null;
  const { exports: x } = await WebAssembly.instantiate(module, shared ? { env: { memory } } : {});
  const mem = memory ?? x.memory;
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
      new Uint8Array(mem.buffer, ptr + done, value.length).set(value);
      done += value.length;
      onProgress?.(done / size);
    }
  } else {
    const bytes = new Uint8Array(await response.arrayBuffer());
    new Uint8Array(mem.buffer, ptr, bytes.length).set(bytes);
    done = bytes.length;
  }
  if (done !== size) throw new Error(`weights.bin: ${done} bytes, expected ${size}`);
  const tokenizer = new Tokenizer(await (await get(meta.files?.tokenizer ?? 'tokenizer.json')).text());
  const ctx = x.v0id_create(ptr, shared ? count : 1);
  if (!ctx) throw new Error('v0id_create failed');
  const workers = [];
  let genIndex = 0;
  if (shared) {
    genIndex = x.v0id_pool_gen(ctx) >> 2;
    for (let tid = 1; tid < x.v0id_threads(ctx); tid++) {
      const stack = x.v0id_alloc(STACK);
      workers.push(await startWorker(module, memory, ctx, tid, stack + STACK, genIndex));
    }
  }
  return new Model({ x, memory: mem, ctx, meta, tokenizer, workers, genIndex });
}

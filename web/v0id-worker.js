// A worker of the threaded build: instantiates the same module on the same shared memory and runs its share of every
// forward call. It sleeps in Atomics.wait between calls (after polling for a moment, because tokens follow each other).
// Used by v0id.js in browsers (a module worker) and in Node (worker_threads).
async function run({ module, memory, ctx, tid, stackTop, genIndex, spin }, announce) {
  const { exports: x } = await WebAssembly.instantiate(module, { env: { memory } });
  x.__stack_pointer.value = stackTop;                  // a private stack inside the shared memory
  const gen = new Int32Array(memory.buffer);
  let seen = Atomics.load(gen, genIndex);
  announce();
  for (;;) {
    let n = 0;
    while (Atomics.load(gen, genIndex) === seen && n++ < spin);
    if (Atomics.load(gen, genIndex) === seen) Atomics.wait(gen, genIndex, seen);
    seen = Atomics.load(gen, genIndex);
    if (x.v0id_worker_step(ctx, tid) === 1) break;
  }
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof process === 'undefined') {
  self.onmessage = (e) => run(e.data, () => self.postMessage('ready'));
} else {
  const { workerData, parentPort } = await import('node:worker_threads');
  run(workerData, () => parentPort.postMessage('ready'));
}

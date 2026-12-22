// node cli.mjs FOLDER --message "hello" [--system "..."] [--effort xhigh|high|low|off] | --prompt "text" [--threads N] [--tokens N] [--temperature T] [--top-p P] [--top-k K] [--seed S] [--ids]
// Runs an exported web model from disk with the same code the page uses.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadModel } from './v0id.js';

const args = process.argv.slice(2);
const folder = path.resolve(args.shift() ?? '.');
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i < 0 ? fallback : args[i + 1]; };
const readFile = (url) => new Response(fs.readFileSync(fileURLToPath(url)));
const model = await loadModel(pathToFileURL(folder + path.sep).href, { threads: opt('threads', 'auto'), fetchFn: async (url) => readFile(url) });
const options = { maxNew: Number(opt('tokens', 120)), seed: Number(opt('seed', 42)), effort: opt('effort', 'high'),
  sampling: { temperature: Number(opt('temperature', 0.8)), topP: Number(opt('top-p', 0.9)), topK: Number(opt('top-k', 40)) } };
const ids = args.includes('--ids');
if (!ids) options.onText = (s) => process.stdout.write(s);
const messages = [...(opt('system', null) !== null ? [{ role: 'system', text: opt('system') }] : []), { role: 'user', text: opt('message') }];
const result = opt('message', null) !== null ? await model.chat(messages, options) : await model.complete(opt('prompt', ''), options);
console.log(ids ? JSON.stringify(result.ids) : '');
console.error(`[${result.ids.length} tokens, ${model.threads} thread${model.threads > 1 ? 's' : ''}, stopped: ${result.reason}]`);
model.dispose();
process.stdout.write('', () => process.exit(0));

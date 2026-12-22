// <v0id-chat src="./model/"></v0id-chat>: a small chat box that loads a v0id model from the folder in `src` and runs
// it in the page. Attributes: src (required), title, placeholder, max-new (default 120), temperature (0.8),
// top-p (0.9), top-k (40), system (a system message), effort (off by default: the model answers at once; xhigh, high or low let it think
// first, and the box shows "thinking…" until the answer starts). Style it through the CSS variables --v0id-bg, --v0id-fg, --v0id-accent,
// --v0id-border.
import { loadModel } from './v0id.js';
import { parseReply } from './v0text.js';

const STYLE = `
:host { display: block; font: 15px/1.45 system-ui, sans-serif; color: var(--v0id-fg, #1c1c1c); }
.box { display: flex; flex-direction: column; gap: 8px; max-width: 42rem; padding: 12px; border: 1px solid var(--v0id-border, #d0d0d0); border-radius: 10px; background: var(--v0id-bg, #fff); }
.log { display: flex; flex-direction: column; gap: 6px; min-height: 8rem; max-height: 24rem; overflow-y: auto; }
.msg { padding: 6px 10px; border-radius: 8px; white-space: pre-wrap; word-break: break-word; max-width: 90%; }
.user { align-self: flex-end; background: var(--v0id-accent, #2f6fed); color: #fff; }
.bot { align-self: flex-start; background: rgba(127,127,127,.15); }
.row { display: flex; gap: 6px; }
textarea { flex: 1; resize: vertical; min-height: 2.4rem; font: inherit; padding: 6px 8px; border: 1px solid var(--v0id-border, #d0d0d0); border-radius: 8px; background: transparent; color: inherit; }
button { font: inherit; padding: 0 14px; border-radius: 8px; border: 0; background: var(--v0id-accent, #2f6fed); color: #fff; cursor: pointer; }
button:disabled { opacity: .5; cursor: default; }
.status { font-size: 12px; opacity: .7; }
`;

class V0idChat extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) return;
    const root = this.attachShadow({ mode: 'open' });
    root.innerHTML = `<style>${STYLE}</style><div class="box"><div class="log"></div><div class="row"><textarea rows="2"></textarea><button class="send" disabled>Send</button><button class="stop" hidden>Stop</button></div><div class="status"></div></div>`;
    this.log = root.querySelector('.log');
    this.input = root.querySelector('textarea');
    this.send = root.querySelector('.send');
    this.stop = root.querySelector('.stop');
    this.status = root.querySelector('.status');
    this.input.placeholder = this.getAttribute('placeholder') ?? 'Write a message';
    this.history = [];
    this.send.onclick = () => this.ask();
    this.stop.onclick = () => this.abort?.abort();
    this.input.onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.ask(); } };
    this.status.textContent = 'loading the model…';
    loadModel(this.getAttribute('src'), { onProgress: (p) => { this.status.textContent = `loading the model… ${Math.round(p * 100)}%`; } })
      .then((model) => { this.model = model; this.send.disabled = false; this.status.textContent = `${model.meta.name ?? 'model'} is ready, running in this page`; })
      .catch((e) => { this.status.textContent = `could not load the model: ${e.message}`; });
  }

  bubble(kind, text) {
    const el = document.createElement('div');
    el.className = `msg ${kind}`;
    el.textContent = text;
    this.log.append(el);
    this.log.scrollTop = this.log.scrollHeight;
    return el;
  }

  async ask() {
    const text = this.input.value.trim();
    if (!text || !this.model || this.busy) return;
    this.busy = true;
    this.input.value = '';
    this.send.disabled = true;
    this.stop.hidden = false;
    this.history.push({ role: 'user', text });
    this.bubble('user', text);
    const reply = this.bubble('bot', '…');
    let shown = '';
    this.abort = new AbortController();
    const started = performance.now();
    try {
      const num = (name, fallback) => (this.hasAttribute(name) ? Number(this.getAttribute(name)) : fallback);
      const effort = this.getAttribute('effort') ?? 'off';
      const system = this.getAttribute('system');
      const result = await this.model.chat(system ? [{ role: 'system', text: system }, ...this.history] : this.history, {
        maxNew: num('max-new', 120), signal: this.abort.signal, seed: Date.now() % 2 ** 31, effort,
        sampling: { temperature: num('temperature', 0.8), topP: num('top-p', 0.9), topK: num('top-k', 40) },
        onText: (s) => {
          shown += s;
          reply.textContent = effort === 'off' ? shown : (shown.includes('</think>') ? parseReply(shown, effort).content : 'thinking…');
          this.log.scrollTop = this.log.scrollHeight;
        },
      });
      const parsed = parseReply(shown, effort);
      if (effort !== 'off') reply.textContent = parsed.content || ' ';
      this.history.push({ role: 'assistant', text: parsed.content || ' ', reasoning: parsed.reasoning ?? undefined });
      this.status.textContent = `${result.ids.length} tokens, ${(result.ids.length / (Math.max(performance.now() - started, 1) / 1000)).toFixed(1)} tokens/s (${result.reason})`;
    } catch (e) {
      reply.textContent = `error: ${e.message}`;
      this.history.pop();
    } finally {
      this.busy = false;
      this.send.disabled = false;
      this.stop.hidden = true;
      this.input.focus();
    }
  }
}

customElements.define('v0id-chat', V0idChat);

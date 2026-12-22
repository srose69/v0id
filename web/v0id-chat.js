// <v0id-chat src="./model/"></v0id-chat>: a small chat box that loads a v0id model from the folder in `src` and runs
// it in the page. Attributes: src (required), placeholder, max-new (default 120), temperature (0.8), top-p (0.9), top-k (40),
// system (a system message), effort (how much the model thinks before it answers: off (the default), low, high or xhigh; the box has a
// selector too). A model that thinks shows its thinking live in a block that folds when the answer starts; a tool call it makes is shown
// as a chip (the page runs no tools). Style it through the CSS variables --v0id-bg, --v0id-fg, --v0id-accent, --v0id-border.
import { loadModel } from './v0id.js';
import { parseReply, EFFORTS } from './v0text.js';

const STYLE = `
:host { display: block; font: 15px/1.45 system-ui, sans-serif; color: var(--v0id-fg, #1c1c1c); }
.box { display: flex; flex-direction: column; gap: 8px; max-width: 42rem; padding: 12px; border: 1px solid var(--v0id-border, #d0d0d0); border-radius: 10px; background: var(--v0id-bg, #fff); }
.log { display: flex; flex-direction: column; gap: 6px; min-height: 8rem; max-height: 24rem; overflow-y: auto; }
.msg { padding: 6px 10px; border-radius: 8px; white-space: pre-wrap; word-break: break-word; max-width: 90%; }
.user { align-self: flex-end; background: var(--v0id-accent, #2f6fed); color: #fff; }
.bot { align-self: flex-start; background: rgba(127,127,127,.15); display: flex; flex-direction: column; gap: 4px; }
.think { font-size: 13px; opacity: .8; border-left: 2px solid rgba(127,127,127,.5); padding-left: 8px; }
.think summary { cursor: pointer; user-select: none; }
.think .why { white-space: pre-wrap; margin-top: 2px; font-style: italic; }
.answer:empty, .calls:empty { display: none; }
.call { display: inline-block; margin: 2px 4px 0 0; padding: 1px 8px; font: 12px/1.6 ui-monospace, monospace; border-radius: 10px; border: 1px solid var(--v0id-accent, #2f6fed); color: var(--v0id-accent, #2f6fed); }
.row { display: flex; gap: 6px; }
textarea { flex: 1; resize: vertical; min-height: 2.4rem; font: inherit; padding: 6px 8px; border: 1px solid var(--v0id-border, #d0d0d0); border-radius: 8px; background: transparent; color: inherit; }
select { font: inherit; font-size: 13px; padding: 0 4px; border-radius: 8px; border: 1px solid var(--v0id-border, #d0d0d0); background: transparent; color: inherit; }
button { font: inherit; padding: 0 14px; border-radius: 8px; border: 0; background: var(--v0id-accent, #2f6fed); color: #fff; cursor: pointer; }
button:disabled { opacity: .5; cursor: default; }
.status { font-size: 12px; opacity: .7; }
`;

class V0idChat extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) return;
    const root = this.attachShadow({ mode: 'open' });
    const effort = EFFORTS.includes(this.getAttribute('effort')) ? this.getAttribute('effort') : 'off';
    const options = ['off', 'low', 'high', 'xhigh'].map((e) => `<option value="${e}"${e === effort ? ' selected' : ''}>${e === 'off' ? 'no thinking' : `think: ${e}`}</option>`).join('');
    root.innerHTML = `<style>${STYLE}</style><div class="box"><div class="log"></div><div class="row"><textarea rows="2"></textarea><select class="effort" title="how much the model thinks before it answers">${options}</select><button class="send" disabled>Send</button><button class="stop" hidden>Stop</button></div><div class="status"></div></div>`;
    this.log = root.querySelector('.log');
    this.input = root.querySelector('textarea');
    this.effort = root.querySelector('.effort');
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

  // The bubble of a reply: the thinking (a block that can be folded), the answer, the tool calls.
  botBubble() {
    const el = document.createElement('div');
    el.className = 'msg bot';
    el.innerHTML = '<details class="think" open hidden><summary>Thinking…</summary><div class="why"></div></details><div class="answer">…</div><div class="calls"></div>';
    this.log.append(el);
    return { el, think: el.querySelector('.think'), summary: el.querySelector('summary'), why: el.querySelector('.why'), answer: el.querySelector('.answer'),
      calls: el.querySelector('.calls'), folded: false };
  }

  // Shows what the model has written so far.
  show(bot, shown, effort) {
    const parsed = parseReply(shown, effort);
    if (effort === 'off') {
      bot.answer.textContent = parsed.content;
    } else {
      const closed = shown.includes('</think>');
      bot.think.hidden = false;
      bot.why.textContent = (parsed.reasoning ?? '').trim();
      bot.summary.textContent = closed ? 'Thought' : 'Thinking…';
      if (closed && !bot.folded) { bot.think.open = false; bot.folded = true; }          // fold it once the answer starts
      bot.answer.textContent = closed ? parsed.content : '';
    }
    bot.calls.replaceChildren(...parsed.toolCalls.map((call) => {
      const chip = document.createElement('span');
      chip.className = 'call';
      chip.textContent = `${call.name}(${Object.entries(call.arguments).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join(', ')})`;
      return chip;
    }));
    this.log.scrollTop = this.log.scrollHeight;
    return parsed;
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
    const bot = this.botBubble();
    let shown = '';
    this.abort = new AbortController();
    const started = performance.now();
    const effort = this.effort.value;
    try {
      const num = (name, fallback) => (this.hasAttribute(name) ? Number(this.getAttribute(name)) : fallback);
      const system = this.getAttribute('system');
      const result = await this.model.chat(system ? [{ role: 'system', text: system }, ...this.history] : this.history, {
        maxNew: num('max-new', 120), signal: this.abort.signal, seed: Date.now() % 2 ** 31, effort,
        sampling: { temperature: num('temperature', 0.8), topP: num('top-p', 0.9), topK: num('top-k', 40) },
        onText: (s) => { shown += s; this.show(bot, shown, effort); },
      });
      const parsed = this.show(bot, shown, effort);
      if (!bot.answer.textContent && !bot.calls.childNodes.length) bot.answer.textContent = ' ';
      if (effort !== 'off' && !shown.includes('</think>')) bot.summary.textContent = 'Thinking (stopped before an answer)';
      this.history.push({ role: 'assistant', text: parsed.content || ' ', reasoning: parsed.reasoning ?? undefined });
      this.status.textContent = `${result.ids.length} tokens, ${(result.ids.length / (Math.max(performance.now() - started, 1) / 1000)).toFixed(1)} tokens/s (${result.reason})`;
    } catch (e) {
      bot.answer.textContent = `error: ${e.message}`;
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

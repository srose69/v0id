import java.util.Vector;
import javax.microedition.lcdui.Canvas;
import javax.microedition.lcdui.Font;
import javax.microedition.lcdui.Graphics;
import v0text.Generate;
import v0text.Rng;
import v0text.Tokenizer;

/**
 * The chat screen: a header with the model and its state, message bubbles (yours on the right, the model's on the left) with word
 * wrap, the reply growing token by token, an animated "typing" indicator before the first token, scrolling with the keys or a drag,
 * a footer with speed and context use. Plain MIDP 2.0 / CLDC 1.1 (no string concatenation, no collections but Vector).
 */
public final class ChatCanvas extends Canvas implements Runnable {
    /** One message and how it is laid out for the current width. */
    private static final class Msg {
        final boolean mine;
        final StringBuffer text = new StringBuffer();
        Vector lines = new Vector();
        int width = -1, textLen = -1;

        Msg(boolean mine, String t) {
            this.mine = mine;
            text.append(t);
        }
    }

    /** Thrown out of the model to end a generation the user stopped. */
    private static final class Stopped extends RuntimeException {}

    private static final int BG = 0xF2F4F7, ACCENT = 0x2F6FED, HEAD = 0x1D2433, INK = 0x1D2433, PALE = 0x8A93A5, EDGE = 0xD0D5DD;

    private final ChatEngine engine;
    private final Tokenizer tok;
    private final String title;
    private final Vector msgs = new Vector();
    private final Font font = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_PLAIN, Font.SIZE_SMALL);
    private final Font bold = Font.getFont(Font.FACE_PROPORTIONAL, Font.STYLE_BOLD, Font.SIZE_SMALL);
    private int scroll;                 // pixels scrolled up from the bottom
    private boolean follow = true;
    private volatile boolean busy, stopped;
    private volatile int phase;         // animation of the typing dots
    private int tokens, speed10;        // tokens of the last reply, tokens/s x 10
    private String status;
    private int dragY;

    public ChatCanvas(ChatEngine engine, Tokenizer tok, String title) {
        this.engine = engine;
        this.tok = tok;
        this.title = title;
        this.status = "Ready";
    }

    public boolean busy() { return busy; }

    public void stop() { stopped = true; }

    public void setStatus(String s) {
        status = s;
        repaint();
    }

    // ---------------------------------------------------------------- generation

    private String pending;

    /** Adds your message and starts the reply on a thread of its own. */
    public void send(String text) {
        if (busy || text == null || text.trim().length() == 0) return;
        msgs.addElement(new Msg(true, text.trim()));
        msgs.addElement(new Msg(false, ""));
        pending = text;
        busy = true;
        stopped = false;
        follow = true;
        status = "Thinking...";
        new Thread(this).start();
        repaint();
    }

    public void run() {
        Msg reply = (Msg) msgs.elementAt(msgs.size() - 1);
        long start = System.currentTimeMillis();
        Thread dots = new Thread(new Runnable() {
            public void run() {
                while (busy) {
                    phase++;
                    repaint();
                    try {
                        Thread.sleep(350);
                    } catch (InterruptedException e) {
                        return;
                    }
                }
            }
        });
        dots.start();
        try {
            int n = msgs.size() - 1;
            int[] roles = new int[n];
            String[] texts = new String[n];
            for (int i = 0; i < n; i++) {
                Msg m = (Msg) msgs.elementAt(i);
                roles[i] = m.mine ? Tokenizer.ROLE_USER : Tokenizer.ROLE_ASSISTANT;
                texts[i] = m.text.toString();
            }
            // effort off: the thinking is closed before the model starts, so the screen shows the answer only
            int[] prompt = tok.chatPrompt(roles, texts, null, null, Tokenizer.EFFORT_OFF, null, Math.min(192, engine.contextLen() / 2));
            tokens = 0;
            Generate.Result r = Generate.run(tok, new Generate.Forward() {
                public void forward(int[] ids, int pos0, boolean want, float[] logits) {
                    if (stopped) throw new Stopped();
                    engine.forward(ids, pos0, want, logits);
                }
            }, engine.vocab(), engine.contextLen(), Math.min(16, engine.chunk()), prompt, 120, 0.8f, 0.9f, 40, new Rng(System.currentTimeMillis()),
                new Generate.Sink() {
                    public void text(String s) {
                        reply.text.append(s);
                        tokens++;
                        status = "Writing...";
                        repaint();
                    }
                });
            tokens = r.ids.length;
            long ms = System.currentTimeMillis() - start;
            speed10 = ms > 0 ? (int) (r.ids.length * 10000L / ms) : 0;
            System.out.println(new StringBuffer().append("tok/s ").append(speed10 / 10).append('.').append(speed10 % 10).append(" tokens ").append(r.ids.length).append(" ms ").append(ms).toString());
            status = r.reason;
        } catch (Stopped e) {
            status = "Stopped";
        } catch (Throwable t) {
            status = "Error";
            reply.text.append(t.toString());
        } finally {
            if (reply.text.length() == 0) reply.text.append(" ");
            busy = false;
            repaint();
        }
    }

    // ---------------------------------------------------------------- layout

    private void layout(Msg m, int maxWidth) {
        if (m.width == maxWidth && m.textLen == m.text.length()) return;
        m.width = maxWidth;
        m.textLen = m.text.length();
        m.lines = new Vector();
        String s = m.text.toString();
        int start = 0, n = s.length();
        for (;;) {                                         // paragraphs
            int nl = s.indexOf('\n', start);
            String para = nl < 0 ? s.substring(start) : s.substring(start, nl);
            wrap(m.lines, para, maxWidth);
            if (nl < 0) break;
            start = nl + 1;
        }
    }

    /** Greedy word wrap; a word wider than a line is cut. */
    private void wrap(Vector out, String para, int maxWidth) {
        StringBuffer line = new StringBuffer();
        int i = 0, n = para.length();
        while (i < n) {
            int j = i;
            while (j < n && para.charAt(j) != ' ') j++;
            String word = para.substring(i, j);
            i = j + 1;
            if (word.length() == 0) continue;
            String joined = line.length() == 0 ? word : new StringBuffer().append(line.toString()).append(' ').append(word).toString();
            if (font.stringWidth(joined) <= maxWidth) {
                line.setLength(0);
                line.append(joined);
                continue;
            }
            if (line.length() > 0) {
                out.addElement(line.toString());
                line.setLength(0);
            }
            while (font.stringWidth(word) > maxWidth && word.length() > 1) {
                int cut = 1;
                while (cut < word.length() && font.substringWidth(word, 0, cut + 1) <= maxWidth) cut++;
                out.addElement(word.substring(0, cut));
                word = word.substring(cut);
            }
            line.append(word);
        }
        out.addElement(line.toString());
    }

    // ---------------------------------------------------------------- drawing

    protected void paint(Graphics g) {
        int w = getWidth(), h = getHeight();
        int fh = font.getHeight(), pad = 5, headH = bold.getHeight() + 8, footH = fh + 4, gap = 6;
        g.setColor(BG);
        g.fillRect(0, 0, w, h);
        int bubbleMax = w * 78 / 100 - 2 * pad;
        int total = gap;
        for (int i = 0; i < msgs.size(); i++) {
            Msg m = (Msg) msgs.elementAt(i);
            layout(m, bubbleMax);
            total += m.lines.size() * fh + 2 * pad + gap;
        }
        int view = h - headH - footH;
        int maxScroll = total > view ? total - view : 0;
        if (follow) scroll = 0;
        if (scroll > maxScroll) scroll = maxScroll;
        if (scroll < 0) scroll = 0;
        int y = headH + gap - (total > view ? maxScroll - scroll : 0);
        if (total <= view) y = headH + gap;
        g.setClip(0, headH, w, view);
        for (int i = 0; i < msgs.size(); i++) {
            Msg m = (Msg) msgs.elementAt(i);
            int lines = m.lines.size(), bh = lines * fh + 2 * pad, bw = 0;
            for (int k = 0; k < lines; k++) {
                int lw = font.stringWidth((String) m.lines.elementAt(k));
                if (lw > bw) bw = lw;
            }
            boolean typing = !m.mine && busy && i == msgs.size() - 1 && m.text.length() == 0;
            if (typing) bw = font.stringWidth("...");
            bw += 2 * pad;
            int x = m.mine ? w - bw - 6 : 6;
            if (y + bh >= headH && y <= headH + view) {
                if (m.mine) {
                    g.setColor(ACCENT);
                    g.fillRoundRect(x, y, bw, bh, 12, 12);
                } else {
                    g.setColor(0xFFFFFF);
                    g.fillRoundRect(x, y, bw, bh, 12, 12);
                    g.setColor(EDGE);
                    g.drawRoundRect(x, y, bw - 1, bh - 1, 12, 12);
                }
                g.setFont(font);
                g.setColor(m.mine ? 0xFFFFFF : INK);
                if (typing) {
                    int dots = phase % 4;
                    g.drawString(dots == 0 ? "   " : dots == 1 ? ".  " : dots == 2 ? ".. " : "...", x + pad, y + pad, Graphics.TOP | Graphics.LEFT);
                } else {
                    for (int k = 0; k < lines; k++) g.drawString((String) m.lines.elementAt(k), x + pad, y + pad + k * fh, Graphics.TOP | Graphics.LEFT);
                }
            }
            y += bh + gap;
        }
        g.setClip(0, 0, w, h);
        // header
        g.setColor(HEAD);
        g.fillRect(0, 0, w, headH);
        g.setFont(bold);
        g.setColor(0xFFFFFF);
        g.drawString(title, 6, 4, Graphics.TOP | Graphics.LEFT);
        g.setFont(font);
        g.setColor(busy ? 0x7FDBA0 : 0xA9B2C3);
        g.drawString(status, w - 6, 4, Graphics.TOP | Graphics.RIGHT);
        // footer
        g.setColor(0xFFFFFF);
        g.fillRect(0, h - footH, w, footH);
        g.setColor(EDGE);
        g.drawLine(0, h - footH, w, h - footH);
        g.setColor(PALE);
        StringBuffer f = new StringBuffer();
        if (msgs.size() == 0) f.append("Press OK to write");
        else if (speed10 > 0 && !busy) f.append(speed10 / 10).append('.').append(speed10 % 10).append(" tok/s  ").append(tokens).append(" tokens");
        else f.append(tokens).append(" tokens");
        g.drawString(f.toString(), 6, h - footH + 2, Graphics.TOP | Graphics.LEFT);
        if (maxScroll > 0) {                                   // a scroll bar
            int th = Math.max(8, view * view / total);
            int ty = headH + (view - th) * (maxScroll - scroll) / maxScroll;
            g.setColor(EDGE);
            g.fillRect(w - 3, ty, 2, th);
        }
    }

    // ---------------------------------------------------------------- input

    protected void keyPressed(int key) { navigate(getGameAction(key)); }

    protected void keyRepeated(int key) { navigate(getGameAction(key)); }

    private void navigate(int action) {
        int step = font.getHeight() * 2;
        if (action == UP) {
            follow = false;
            scroll += step;
        } else if (action == DOWN) {
            scroll -= step;
            if (scroll <= 0) {
                scroll = 0;
                follow = true;
            }
        } else if (action == FIRE && listener != null) {
            listener.write();
        }
        repaint();
    }

    protected void pointerPressed(int x, int y) { dragY = y; }

    protected void pointerDragged(int x, int y) {
        follow = false;
        scroll += y - dragY;
        if (scroll <= 0) {
            scroll = 0;
            follow = true;
        }
        dragY = y;
        repaint();
    }

    /** Called when the user presses the fire / OK key. */
    public interface Listener {
        void write();
    }

    private Listener listener;

    public void setListener(Listener l) { listener = l; }
}

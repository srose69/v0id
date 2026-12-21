import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.util.Vector;
import javax.microedition.lcdui.Command;
import javax.microedition.lcdui.CommandListener;
import javax.microedition.lcdui.Display;
import javax.microedition.lcdui.Displayable;
import javax.microedition.lcdui.Form;
import javax.microedition.lcdui.StringItem;
import javax.microedition.lcdui.TextField;
import javax.microedition.midlet.MIDlet;
import v0id.Model;
import v0text.Generate;
import v0text.Rng;
import v0text.Tokenizer;

/**
 * A chat with a v0id model on a feature phone (Java ME, CLDC 1.1 + MIDP 2.0): the weights and the tokenizer are read from the
 * JAR, the model runs on one thread, the reply appears token by token. Everything here is the CLDC subset: no collections
 * but Vector, no string concatenation (it would pull in StringBuilder), no generics.
 */
public final class V0idMidlet extends MIDlet implements CommandListener, Runnable {
    private final Form form = new Form("v0id");
    private final TextField input = new TextField("You", "", 200, TextField.ANY);
    private final StringItem log = new StringItem("", "");
    private final Command send = new Command("Send", Command.OK, 1);
    private final Command stop = new Command("Stop", Command.STOP, 2);
    private final Command exit = new Command("Exit", Command.EXIT, 3);
    private final Vector history = new Vector(); // alternating user / assistant texts, the last is the user's
    private Model model;
    private Tokenizer tokenizer;
    private volatile boolean stopped, busy;
    private final StringBuffer shown = new StringBuffer();

    /** Thrown out of the model to end a generation the user stopped. */
    private static final class Stopped extends RuntimeException {}

    public void startApp() {
        if (model != null) return;
        form.append(log);
        form.addCommand(exit);
        form.setCommandListener(this);
        Display.getDisplay(this).setCurrent(form);
        log.setText("Loading the model...");
        new Thread(this).start();
    }

    public void pauseApp() {}

    public void destroyApp(boolean unconditional) {}

    private static byte[] read(String name, int size) throws java.io.IOException {
        InputStream in = V0idMidlet.class.getResourceAsStream(name);
        try {
            if (size > 0) {
                byte[] data = new byte[size];
                int got = 0;
                while (got < size) {
                    int n = in.read(data, got, size - got);
                    if (n < 0) break;
                    got += n;
                }
                return data;
            }
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] chunk = new byte[2048];
            for (int n; (n = in.read(chunk, 0, chunk.length)) > 0;) out.write(chunk, 0, n);
            return out.toByteArray();
        } finally {
            in.close();
        }
    }

    /** Loads the model (first call), then answers the last message. */
    public void run() {
        try {
            if (model == null) {
                tokenizer = new Tokenizer(read("/tokenizer.bin", 0));
                model = new Model(read("/weights.bin", Model.BLOB_BYTES));
                form.insert(0, input);
                form.addCommand(send);
                log.setText("Ready. Type a message and press Send.");
                return;
            }
            answer();
        } catch (Throwable t) {
            log.setText(t.toString());
        } finally {
            busy = false;
        }
    }

    private void answer() {
        int n = history.size();
        boolean[] assistant = new boolean[n];
        String[] texts = new String[n];
        for (int i = 0; i < n; i++) {
            assistant[i] = ((n - 1 - i) & 1) == 1;
            texts[i] = (String) history.elementAt(i);
        }
        int[] prompt = tokenizer.chatPrompt(assistant, texts, Math.min(192, Model.CONTEXT_LEN / 2));
        shown.setLength(0);
        stopped = false;
        final Model m = model;
        try {
            Generate.run(tokenizer, new Generate.Forward() {
            public void forward(int[] ids, int pos0, boolean want, float[] logits) {
                if (stopped) throw new Stopped();
                m.forward(ids, pos0, want, logits);
            }
            }, Model.VOCAB, Model.CONTEXT_LEN, 16, prompt, 120, 0.8f, 0.9f, 40, new Rng(System.currentTimeMillis()), new Generate.Sink() {
                public void text(String s) {
                    shown.append(s);
                    log.setText(shown.toString());
                }
            });
        } catch (Stopped e) {
            // the user pressed Stop: keep what was generated so far
        }
        history.addElement(shown.toString().length() > 0 ? shown.toString() : " ");
        form.removeCommand(stop);
        form.addCommand(send);
    }

    public void commandAction(Command c, Displayable d) {
        if (c == exit) {
            destroyApp(true);
            notifyDestroyed();
        } else if (c == stop) {
            stopped = true;
        } else if (c == send && !busy && model != null && input.getString().trim().length() > 0) {
            busy = true;
            history.addElement(input.getString());
            input.setString("");
            form.removeCommand(send);
            form.addCommand(stop);
            log.setText("...");
            new Thread(this).start();
        }
    }
}

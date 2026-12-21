import javax.microedition.lcdui.Command;
import javax.microedition.lcdui.CommandListener;
import javax.microedition.lcdui.Display;
import javax.microedition.lcdui.Displayable;
import javax.microedition.lcdui.TextBox;
import javax.microedition.lcdui.TextField;
import javax.microedition.midlet.MIDlet;
import v0id.Model;
import v0id.WeightSource;
import v0text.Tokenizer;

/**
 * A chat with a v0id model that lives entirely on this phone: the weights come from the JAR (or, if the JAR was kept small, from the
 * record store) into one byte[] in RAM, the tokenizer from the JAR. The screen is ChatCanvas.
 */
public final class V0idMidlet extends MIDlet implements CommandListener, ChatCanvas.Listener, Runnable {
    private final Command write = new Command("Write", Command.OK, 1);
    private final Command stop = new Command("Stop", Command.STOP, 2);
    private final Command exit = new Command("Exit", Command.EXIT, 3);
    private final Command send = new Command("Send", Command.OK, 1);
    private final Command cancel = new Command("Cancel", Command.CANCEL, 2);
    private ChatCanvas canvas;
    private TextBox box;
    private Model model;
    private Tokenizer tokenizer;

    public void startApp() {
        if (canvas != null) return;
        new Thread(this).start();
    }

    public void pauseApp() {}

    public void destroyApp(boolean unconditional) {}

    public void run() {
        Display display = Display.getDisplay(this);
        final Model[] holder = new Model[1];
        try {
            tokenizer = new Tokenizer(V0idWeights.resource(this, "/tokenizer.bin"));
            boolean offload = "true".equals(getAppProperty("Weights-Offload")) || V0idWeights.tooBig(Model.BLOB_BYTES);
            WeightSource weights = V0idWeights.open(this, "/weights.bin", "v0id-weights", Model.BLOB_BYTES, offload);
            if (weights == null) throw new RuntimeException("no weights in the JAR or the record store");
            model = new Model(weights);
            holder[0] = model;
        } catch (Throwable t) {
            t.printStackTrace();
            canvas = new ChatCanvas(null, null, "v0id");
            canvas.setStatus(t.toString());
            canvas.addCommand(exit);
            canvas.setCommandListener(this);
            display.setCurrent(canvas);
            return;
        }
        canvas = new ChatCanvas(new ChatEngine() {
            public void forward(int[] ids, int pos0, boolean want, float[] logits) { holder[0].forward(ids, pos0, want, logits); }

            public int vocab() { return Model.VOCAB; }

            public int contextLen() { return Model.CONTEXT_LEN; }

            public int chunk() { return Model.MAX_TOKENS_PER_CALL; }
        }, tokenizer, "v0id");
        canvas.addCommand(write);
        canvas.addCommand(stop);
        canvas.addCommand(exit);
        canvas.setCommandListener(this);
        canvas.setListener(this);
        display.setCurrent(canvas);
    }

    public void write() {
        if (canvas.busy()) return;
        box = new TextBox("Message", "", 240, TextField.ANY);
        box.addCommand(send);
        box.addCommand(cancel);
        box.setCommandListener(this);
        Display.getDisplay(this).setCurrent(box);
    }

    public void commandAction(Command c, Displayable d) {
        if (c == exit) {
            notifyDestroyed();
        } else if (c == write) {
            write();
        } else if (c == stop) {
            canvas.stop();
        } else if (c == send) {
            String text = box.getString();
            Display.getDisplay(this).setCurrent(canvas);
            canvas.send(text);
        } else if (c == cancel) {
            Display.getDisplay(this).setCurrent(canvas);
        }
    }
}

import java.io.DataInputStream;
import java.io.DataOutputStream;
import javax.microedition.io.Connector;
import javax.microedition.io.StreamConnection;
import javax.microedition.lcdui.Command;
import javax.microedition.lcdui.CommandListener;
import javax.microedition.lcdui.Display;
import javax.microedition.lcdui.Displayable;
import javax.microedition.lcdui.TextBox;
import javax.microedition.lcdui.TextField;
import javax.microedition.midlet.MIDlet;
import v0id.ModelInfo;
import v0id.ShardClient;
import v0text.Tokenizer;

/**
 * The chat screen of a model whose layers live on other devices: this phone holds the tokenizer and the screen, the first shard is at
 * the address in the JAD attribute Shard-First (socket://host:port, or btspp://... on Bluetooth). Nothing of the model is stored here.
 */
public final class V0idClientMidlet extends MIDlet implements CommandListener, ChatCanvas.Listener, Runnable {
    private final Command write = new Command("Write", Command.OK, 1);
    private final Command stop = new Command("Stop", Command.STOP, 2);
    private final Command exit = new Command("Exit", Command.EXIT, 3);
    private final Command send = new Command("Send", Command.OK, 1);
    private final Command cancel = new Command("Cancel", Command.CANCEL, 2);
    private ChatCanvas canvas;
    private TextBox box;
    private StreamConnection link;

    public void startApp() {
        if (canvas != null) return;
        canvas = new ChatCanvas(null, null, "v0id");
        canvas.addCommand(exit);
        canvas.setCommandListener(this);
        Display.getDisplay(this).setCurrent(canvas);
        canvas.setStatus("Connecting...");
        new Thread(this).start();
    }

    public void pauseApp() {}

    public void destroyApp(boolean unconditional) {
        try {
            if (link != null) link.close();
        } catch (java.io.IOException e) {
            // closing anyway
        }
    }

    public void run() {
        try {
            Tokenizer tok = new Tokenizer(V0idWeights.resource(this, "/tokenizer.bin"));
            String url = getAppProperty("Shard-First");
            if (url == null) throw new RuntimeException("set Shard-First in the JAD");
            link = (StreamConnection) Connector.open(url);
            final ShardClient client = new ShardClient(new DataInputStream(link.openInputStream()), new DataOutputStream(link.openOutputStream()), ModelInfo.VOCAB);
            ChatCanvas next = new ChatCanvas(new ChatEngine() {
                public void forward(int[] ids, int pos0, boolean want, float[] logits) { client.forward(ids, pos0, want, logits); }

                public int vocab() { return ModelInfo.VOCAB; }

                public int contextLen() { return ModelInfo.CONTEXT_LEN; }

                public int chunk() { return ModelInfo.CHUNK; }
            }, tok, ModelInfo.NAME);
            next.addCommand(write);
            next.addCommand(stop);
            next.addCommand(exit);
            next.setCommandListener(this);
            next.setListener(this);
            canvas = next;
            Display.getDisplay(this).setCurrent(canvas);
        } catch (Throwable t) {
            canvas.setStatus("No connection");
        }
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
            destroyApp(true);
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

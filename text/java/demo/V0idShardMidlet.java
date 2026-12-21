import java.io.DataInputStream;
import java.io.DataOutputStream;
import javax.microedition.io.Connector;
import javax.microedition.io.StreamConnection;
import javax.microedition.io.StreamConnectionNotifier;
import javax.microedition.lcdui.Command;
import javax.microedition.lcdui.CommandListener;
import javax.microedition.lcdui.Display;
import javax.microedition.lcdui.Displayable;
import javax.microedition.lcdui.Form;
import javax.microedition.lcdui.StringItem;
import javax.microedition.midlet.MIDlet;
import v0id.Shard;
import v0id.WeightSource;
import v0id.ShardServer;

/**
 * One shard of a model split by layers, on this phone: it holds the weights of its layers in RAM (from the JAR, from the record store, or
 * received over the network the first time and kept in the record store), listens on the port of the JAD attribute Shard-Listen,
 * and passes the hidden state on to the address in Shard-Next (empty for the last shard).
 */
public final class V0idShardMidlet extends MIDlet implements CommandListener, Runnable {
    private final Form form = new Form("v0id shard");
    private final StringItem info = new StringItem("", "");
    private final Command exit = new Command("Exit", Command.EXIT, 1);
    private final StringBuffer log = new StringBuffer();
    private StreamConnectionNotifier notifier;
    private boolean started;

    public void startApp() {
        if (started) return;
        started = true;
        form.append(info);
        form.addCommand(exit);
        form.setCommandListener(this);
        Display.getDisplay(this).setCurrent(form);
        new Thread(this).start();
    }

    public void pauseApp() {}

    public void destroyApp(boolean unconditional) {
        try {
            if (notifier != null) notifier.close();
        } catch (java.io.IOException e) {
            // closing anyway
        }
    }

    public void commandAction(Command c, Displayable d) {
        destroyApp(true);
        notifyDestroyed();
    }

    private void say(String s) {
        log.append(s).append('\n');
        info.setText(log.toString());
    }

    public void run() {
        try {
            String port = getAppProperty("Shard-Listen");
            String next = getAppProperty("Shard-Next");
            if (port == null) port = "5001";
            say("v0id shard");
            boolean offload = "true".equals(getAppProperty("Weights-Offload")) || V0idWeights.tooBig(Shard.BLOB_BYTES);
            WeightSource weights = V0idWeights.open(this, "/weights.bin", "v0id-shard", Shard.BLOB_BYTES, offload);
            notifier = (StreamConnectionNotifier) Connector.open("socket://:".concat(port));
            if (weights == null) {
                say("waiting for weights on port ".concat(port));
                StreamConnection c = notifier.acceptAndOpen();
                DataInputStream in = new DataInputStream(c.openInputStream());
                if (in.readInt() == V0idWeights.OP_WEIGHTS) {
                    byte[] received = V0idWeights.receive(in);
                    V0idWeights.toRms("v0id-shard", received);
                    received = null;
                    weights = V0idWeights.open(this, "/weights.bin", "v0id-shard", Shard.BLOB_BYTES, offload);
                    say("weights received and stored");
                }
                in.close();
                c.close();
            }
            if (weights == null) throw new RuntimeException("no weights");
            Shard shard = new Shard(weights);
            weights = null;
            say(offload ? "weights stay in the record store" : "weights are in RAM");
            DataInputStream nextIn = null;
            DataOutputStream nextOut = null;
            if (next != null && next.length() > 0) {
                StreamConnection n = (StreamConnection) Connector.open(next);
                nextIn = new DataInputStream(n.openInputStream());
                nextOut = new DataOutputStream(n.openOutputStream());
                say("next shard connected");
            }
            say("ready on port ".concat(port));
            StreamConnection up = notifier.acceptAndOpen();
            say("serving");
            new ShardServer(shard, new DataInputStream(up.openInputStream()), new DataOutputStream(up.openOutputStream()), nextIn, nextOut).serve();
            say("stopped");
        } catch (Throwable t) {
            say(t.toString());
        }
    }
}

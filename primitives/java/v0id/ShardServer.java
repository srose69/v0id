package v0id;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

/**
 * Runs one shard: reads a request from the previous stage (the client for the first shard), runs its layers, passes the hidden state
 * to the next shard and relays the answer back. The streams can come from anywhere (sockets, Bluetooth, pipes).
 */
public final class ShardServer {
    private final ShardProcessor shard;
    private final DataInputStream in, nextIn;
    private final DataOutputStream out, nextOut;

    /** nextIn / nextOut are null for the last shard. */
    public ShardServer(ShardProcessor shard, DataInputStream in, DataOutputStream out, DataInputStream nextIn, DataOutputStream nextOut) {
        this.shard = shard;
        this.in = in;
        this.out = out;
        this.nextIn = nextIn;
        this.nextOut = nextOut;
    }

    /** Serves until the peer says quit. */
    public void serve() throws IOException {
        ShardState st = shard.newState();
        while (Wire.readRequest(in, st)) {
            shard.process(st);
            if (nextOut != null && !st.finished) {
                Wire.writeRequest(nextOut, st);
                st.nlogits = Wire.readResponse(nextIn, st.logits);
            }
            Wire.writeResponse(out, st.logits, st.nlogits);
        }
        if (nextOut != null) Wire.writeQuit(nextOut);
    }
}

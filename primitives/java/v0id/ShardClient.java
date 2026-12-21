package v0id;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

/** The caller's side of a sharded model: forward(...) has the signature of Model.forward and the same meaning. */
public final class ShardClient {
    private final DataInputStream in;
    private final DataOutputStream out;
    private final ShardState st = new ShardState(0, 0, 0);
    private final int vocab;

    public ShardClient(DataInputStream in, DataOutputStream out, int vocab) {
        this.in = in;
        this.out = out;
        this.vocab = vocab;
    }

    public void forward(int[] ids, int pos0, boolean wantLogits, float[] logits) {
        st.T = ids.length;
        st.pos0 = pos0;
        st.want = wantLogits;
        st.ids = ids;
        try {
            Wire.writeRequest(out, st);
            int n = Wire.readResponse(in, logits);
            if (wantLogits && n != vocab) throw new RuntimeException("the shards returned no logits");
        } catch (IOException e) {
            throw new RuntimeException("shard link failed");
        }
    }

    public void close() {
        try {
            Wire.writeQuit(out);
        } catch (IOException e) {
            // already gone
        }
    }
}

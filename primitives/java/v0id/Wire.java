package v0id;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

/** The frames shards exchange (CLDC: Data streams only). A request carries a ShardState, a response the logits. */
public final class Wire {
    private Wire() {}

    public static final int OP_FORWARD = 1, OP_QUIT = 2;

    public static void writeRequest(DataOutputStream out, ShardState s) throws IOException {
        out.writeInt(OP_FORWARD);
        out.writeInt(s.T);
        out.writeInt(s.pos0);
        out.writeInt(s.want ? 1 : 0);
        out.writeInt(s.ids.length);
        for (int i = 0; i < s.ids.length; i++) out.writeInt(s.ids[i]);
        out.writeInt(s.tc);
        out.writeInt(s.p0);
        out.writeInt(s.prow0);
        out.writeInt(s.pstep);
        out.writeInt(s.finished ? 1 : 0);
        out.writeInt(s.nx);
        for (int i = 0; i < s.nx; i++) out.writeFloat(s.x[i]);
        out.writeInt(s.nple);
        for (int i = 0; i < s.nple; i++) out.writeFloat(s.ple[i]);
        out.flush();
    }

    /** Reads a request into s; false when the peer said to quit. */
    public static boolean readRequest(DataInputStream in, ShardState s) throws IOException {
        int op = in.readInt();
        if (op != OP_FORWARD) return false;
        s.T = in.readInt();
        s.pos0 = in.readInt();
        s.want = in.readInt() == 1;
        int n = in.readInt();
        if (s.ids.length != n) s.ids = new int[n];
        for (int i = 0; i < n; i++) s.ids[i] = in.readInt();
        s.tc = in.readInt();
        s.p0 = in.readInt();
        s.prow0 = in.readInt();
        s.pstep = in.readInt();
        s.finished = in.readInt() == 1;
        s.nx = in.readInt();
        if (s.nx > s.x.length) throw new IOException("hidden state too large");
        for (int i = 0; i < s.nx; i++) s.x[i] = in.readFloat();
        s.nple = in.readInt();
        if (s.nple > s.ple.length) throw new IOException("per-layer inputs too large");
        for (int i = 0; i < s.nple; i++) s.ple[i] = in.readFloat();
        return true;
    }

    public static void writeQuit(DataOutputStream out) throws IOException {
        out.writeInt(OP_QUIT);
        out.flush();
    }

    public static void writeResponse(DataOutputStream out, float[] logits, int n) throws IOException {
        out.writeInt(n);
        for (int i = 0; i < n; i++) out.writeFloat(logits[i]);
        out.flush();
    }

    /** Reads the logits of a response into logits; returns how many (0 when none were asked for). */
    public static int readResponse(DataInputStream in, float[] logits) throws IOException {
        int n = in.readInt();
        if (n > logits.length) throw new IOException("too many logits");
        for (int i = 0; i < n; i++) logits[i] = in.readFloat();
        return n;
    }
}

package v0id;

/** The routed experts of a layer followed by the shared one: gate-up matrix, down matrix, mask bits. */
public final class Experts {
    public final Mat[] w, down;
    public final int[] bits; // offsets of the [row][mask][K/8] mask bytes in the blob
    public final byte[] blob;

    public Experts(int n, byte[] blob) {
        w = new Mat[n];
        down = new Mat[n];
        bits = new int[n];
        this.blob = blob;
    }
}

package v0id;

/** One thread: loops run inline. */
public final class SerialPar extends Par {
    public SerialPar(int maxK) { super(0, maxK); }

    public void pfor(int n, int grain, Task t) {
        for (int i = 0; i < n; i++) t.run(i);
    }
}

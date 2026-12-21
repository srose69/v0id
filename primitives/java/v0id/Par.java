package v0id;

/**
 * What a kernel needs from the machine it runs on: split a loop over the threads (or not) and per-thread scratch.
 * SerialPar runs everything inline (Java ME); the SE package adds a pool of threads.
 */
public abstract class Par {
    /** One iteration of a parallel loop. */
    public interface Task {
        void run(int i);
    }

    public final int tid;
    /** One decoded weight row. */
    public final float[] buf;
    /** Per-window attention outputs and the query of one head. */
    public final float[] ow = new float[16 * 256];
    public final float[] qv = new float[256];
    /** The window gate of one head. */
    public final float[] gl = new float[16];

    protected Par(int tid, int maxK) {
        this.tid = tid;
        this.buf = new float[maxK + 16];
    }

    /** Calls t.run(i) for i in [0, n); with several threads every thread must make the same sequence of pfor calls. */
    public abstract void pfor(int n, int grain, Task t);
}

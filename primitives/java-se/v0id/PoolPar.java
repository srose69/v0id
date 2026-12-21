package v0id;

/** The per-thread handle of a Pool. Every thread must make the same sequence of pfor calls. */
public final class PoolPar extends Par {
    private final Pool pool;
    private int call;

    public PoolPar(Pool pool, int tid, int maxK) {
        super(tid, maxK);
        this.pool = pool;
    }

    public void pfor(int n, int grain, Task t) {
        if (n == 0) return;
        if (pool.n == 1) {
            for (int i = 0; i < n; i++) t.run(i);
            return;
        }
        java.util.concurrent.atomic.AtomicInteger ctr = pool.counters[call & 3];
        if (tid == 0) pool.counters[(call + 2) & 3].set(0);
        call++;
        for (;;) {
            int first = ctr.getAndAdd(grain);
            if (first >= n) break;
            int last = Base.min(first + grain, n);
            for (int i = first; i < last; i++) t.run(i);
        }
        pool.barrier();
    }
}

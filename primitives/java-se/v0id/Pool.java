package v0id;

import java.util.concurrent.atomic.AtomicInteger;

/**
 * An SPMD thread pool: every thread runs the same function, big stages are split with PoolPar.pfor and ended by a spin
 * barrier, small computations are repeated per thread (cheaper than a barrier). Java SE only.
 */
public final class Pool {
    /** What the threads run. */
    public interface Body {
        void run(int tid);
    }

    final int n;
    private volatile Body body;
    private volatile int gen;
    private volatile boolean quit;
    private final AtomicInteger done = new AtomicInteger();
    private final AtomicInteger arrived = new AtomicInteger();
    private volatile int bgen;
    final AtomicInteger[] counters = {new AtomicInteger(), new AtomicInteger(), new AtomicInteger(), new AtomicInteger()};
    private final Object lock = new Object();
    private int sleepers;
    private final Thread[] threads;
    private static final int SPIN = 200000;

    public Pool(int n) {
        this.n = n < 1 ? 1 : n;
        threads = new Thread[this.n - 1];
        for (int i = 0; i < threads.length; i++) {
            final int tid = i + 1;
            threads[i] = new Thread("v0id-" + tid) {
                public void run() { worker(tid); }
            };
            threads[i].setDaemon(true);
            threads[i].start();
        }
    }

    public int threads() { return n; }

    private void worker(int tid) {
        int seen = 0;
        for (;;) {
            int spins = 0;
            while (gen == seen) {
                if (++spins > SPIN) {
                    synchronized (lock) {
                        sleepers++;
                        while (gen == seen) {
                            try {
                                lock.wait();
                            } catch (InterruptedException e) {
                                return;
                            }
                        }
                        sleepers--;
                    }
                } else if ((spins & 1023) == 0) {
                    Thread.yield();
                }
            }
            seen = gen;
            if (quit) return;
            body.run(tid);
            done.incrementAndGet();
        }
    }

    /** Runs b on every thread (the caller is thread 0) and waits for all of them. */
    public void run(Body b) {
        body = b;
        done.set(0);
        for (int i = 0; i < counters.length; i++) counters[i].set(0);
        gen = gen + 1;
        synchronized (lock) {
            if (sleepers > 0) lock.notifyAll();
        }
        b.run(0);
        int spins = 0;
        while (done.get() != n - 1) {
            if ((++spins & 1023) == 0) Thread.yield();
        }
    }

    void barrier() {
        if (n == 1) return;
        int g = bgen;
        if (arrived.incrementAndGet() == n) {
            arrived.set(0);
            bgen = g + 1;
            return;
        }
        int spins = 0;
        while (bgen == g) {
            if ((++spins & 1023) == 0) Thread.yield();
        }
    }

    public void stop() {
        quit = true;
        gen = gen + 1;
        synchronized (lock) {
            lock.notifyAll();
        }
    }
}

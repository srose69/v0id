package v0text;

/** Next-token sampling: banned ids, temperature, top-k, top-p, a draw. Ties are ordered by id. */
public final class Sampler {
    private Sampler() {}

    /** Every special token but <eos>: ids a chat model must never emit. */
    public static final int[] DEFAULT_BANNED = {0, 1, 2, 3, 5, 6};

    /** exp(x) for doubles to ~1e-16 (CLDC has no Math.exp): range reduction by ln 2, a Taylor series, scaling by 2^k. */
    static double expd(double x) {
        if (x < -745.0) return 0.0;
        if (x > 709.0) return Double.POSITIVE_INFINITY;
        double k = Math.floor(x * 1.4426950408889634 + 0.5);
        double r = (x - k * 0.6931471803691238) - k * 1.9082149292705877e-10;
        double term = 1.0, sum = 1.0;
        for (int i = 1; i <= 14; i++) {
            term *= r / i;
            sum += term;
        }
        int ki = (int) k;
        if (ki < -1000) return sum * Double.longBitsToDouble((long) (ki + 1000 + 1023) << 52) * Double.longBitsToDouble((long) (-1000 + 1023) << 52);
        return sum * Double.longBitsToDouble((long) (ki + 1023) << 52);
    }

    /** Returns the token, or -1 if nothing can be chosen (everything banned, or a non-finite logit). */
    public static int sample(float[] logits, int[] banned, float temperature, float topP, int topK, Rng rng) {
        int n = logits.length;
        for (int i = 0; i < n; i++) if (Float.isNaN(logits[i]) || Float.isInfinite(logits[i])) return -1;
        boolean[] skip = new boolean[n];
        for (int i = 0; i < banned.length; i++) if (banned[i] >= 0 && banned[i] < n) skip[banned[i]] = true;
        float inv = temperature > 0f ? 1.0f / temperature : 1.0f;
        int limit = topK > 0 ? topK : n;
        if (temperature <= 0f) limit = 1;
        boolean small = limit <= 128;
        int cap = small ? limit : n, k = 0;
        float[] cv = new float[cap];
        int[] ci = new int[cap];
        for (int i = 0; i < n; i++) {
            if (skip[i]) continue;
            float v = temperature > 0f ? logits[i] * inv : logits[i];
            if (!small) {
                cv[k] = v;
                ci[k++] = i;
                continue;
            }
            if (k == limit && !(v > cv[k - 1])) continue;
            if (k < limit) k++;
            int j = k - 1;
            while (j > 0 && v > cv[j - 1]) {
                cv[j] = cv[j - 1];
                ci[j] = ci[j - 1];
                j--;
            }
            cv[j] = v;
            ci[j] = i;
        }
        if (k == 0) return -1;
        if (!small) {
            sort(cv, ci, k);
            if (k > limit) k = limit;
        }
        if (temperature <= 0f || k == 1) return ci[0];
        double top = cv[0];
        double[] prob = new double[k];
        double sum = 0.0;
        for (int j = 0; j < k; j++) {
            prob[j] = expd((double) cv[j] - top);
            sum += prob[j];
        }
        double cum = 0.0, kept = 0.0;
        int keep = 0;
        for (int j = 0; j < k; j++) {
            prob[j] /= sum;
            if (j > 0 && !(cum < (double) topP)) break;
            cum += prob[j];
            kept = cum;
            keep = j + 1;
        }
        double u = rng.uniform() * kept, acc = 0.0;
        int pick = ci[keep - 1];
        for (int j = 0; j < keep; j++) {
            acc += prob[j];
            if (acc > u) {
                pick = ci[j];
                break;
            }
        }
        return pick;
    }

    /** Sorts the first k entries by value, highest first, the lower id first among equals (a stable insertion-merge sort). */
    private static void sort(float[] v, int[] id, int k) {
        float[] tv = new float[k];
        int[] ti = new int[k];
        for (int width = 1; width < k; width *= 2) {
            for (int lo = 0; lo < k; lo += 2 * width) {
                int mid = min(lo + width, k), hi = min(lo + 2 * width, k), a = lo, b = mid, o = lo;
                while (a < mid && b < hi) {
                    boolean takeA = v[a] > v[b] || (v[a] == v[b] && id[a] < id[b]);
                    if (takeA) { tv[o] = v[a]; ti[o++] = id[a++]; } else { tv[o] = v[b]; ti[o++] = id[b++]; }
                }
                while (a < mid) { tv[o] = v[a]; ti[o++] = id[a++]; }
                while (b < hi) { tv[o] = v[b]; ti[o++] = id[b++]; }
            }
            System.arraycopy(tv, 0, v, 0, k);
            System.arraycopy(ti, 0, id, 0, k);
        }
    }

    private static int min(int a, int b) { return a < b ? a : b; }
}

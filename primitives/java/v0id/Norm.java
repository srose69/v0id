package v0id;

/** RMSNorm, manifold hyper-connections (mHC) and the plain / gated residual updates. */
public final class Norm {
    private Norm() {}

    public static final int MAX_STREAMS = 16;

    public static void rmsnormRows(int D, float[] x, int xo, float[] w, int T, float eps, float[] out, int oo) {
        for (int t = 0; t < T; t++) {
            int xp = xo + t * D;
            float s = 0f;
            for (int j = 0; j < D; j++) s += x[xp + j] * x[xp + j];
            float r = 1.0f / Base.sqrtf(s / (float) D + eps);
            int op = oo + t * D;
            for (int j = 0; j < D; j++) out[op + j] = x[xp + j] * r * w[j];
        }
    }

    /** pre/post [T][S], res [T][S][S] from the RMS-normalized flattened state. */
    public static void mhcMaps(int S, int D, int iters, MhcW m, float[] x, int T, float eps, float[] scratch, float[] pre,
                               float[] post, float[] res, Par par) {
        if (S > MAX_STREAMS) throw new IllegalArgumentException("too many mHC streams");
        int N = S * (S + 2), SD = S * D;
        int normed = 0, dyn = T * SD;
        for (int t = 0; t < T; t++) {
            int xp = t * SD;
            float s = 0f;
            for (int j = 0; j < SD; j++) s += x[xp + j] * x[xp + j];
            float r = 1.0f / Base.sqrtf(s / (float) SD + eps);
            for (int j = 0; j < SD; j++) scratch[normed + xp + j] = x[xp + j] * r;
        }
        Gemm.rows(m.w, SD, 0, N, scratch, normed, SD, T, scratch, dyn, N, null, 0, par.buf);
        float seps = 1e-6f;
        float[][] a = new float[S][S];
        for (int t = 0; t < T; t++) {
            int d = dyn + t * N;
            for (int s = 0; s < S; s++) {
                pre[t * S + s] = Base.sigmoid(m.alpha[0] * scratch[d + s] + m.bias[s]);
                post[t * S + s] = 2.0f * Base.sigmoid(m.alpha[1] * scratch[d + S + s] + m.bias[S + s]);
            }
            for (int i = 0; i < S; i++) {
                float top = -1e30f;
                for (int j = 0; j < S; j++) {
                    a[i][j] = m.alpha[2] * scratch[d + 2 * S + i * S + j] + m.bias[2 * S + i * S + j];
                    if (a[i][j] > top) top = a[i][j];
                }
                float tot = 0f;
                for (int j = 0; j < S; j++) {
                    a[i][j] = Base.expf(a[i][j] - top);
                    tot += a[i][j];
                }
                for (int j = 0; j < S; j++) a[i][j] = a[i][j] / tot + seps;
            }
            for (int it = 0; it < iters; it++) {
                if (it > 0) {
                    for (int i = 0; i < S; i++) {
                        float tot = 0f;
                        for (int j = 0; j < S; j++) tot += a[i][j];
                        for (int j = 0; j < S; j++) a[i][j] /= tot + seps;
                    }
                }
                for (int j = 0; j < S; j++) {
                    float tot = 0f;
                    for (int i = 0; i < S; i++) tot += a[i][j];
                    for (int i = 0; i < S; i++) a[i][j] /= tot + seps;
                }
            }
            for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) res[(t * S + i) * S + j] = a[i][j];
        }
    }

    public static void mhcMix(int S, int D, float[] pre, float[] x, int T, float[] out) {
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < D; j++) out[t * D + j] = 0f;
            for (int s = 0; s < S; s++) {
                float p = pre[t * S + s];
                int xs = (t * S + s) * D;
                for (int j = 0; j < D; j++) out[t * D + j] += p * x[xs + j];
            }
        }
    }

    /** out[t][o] = sum_i res[t][i][o] x[t][i] + post[t][o] branch[t]; out must not alias x. */
    public static void mhcMerge(int S, int D, float[] x, int xo, float[] res, int ro, float[] post, int po, float[] branch, int T,
                                float[] out) {
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < S; o++) {
                int dst = (t * S + o) * D;
                float p = post[po + t * S + o];
                for (int j = 0; j < D; j++) out[dst + j] = p * branch[t * D + j];
                for (int i = 0; i < S; i++) {
                    float r = res[ro + (t * S + i) * S + o];
                    int xs = xo + (t * S + i) * D;
                    for (int j = 0; j < D; j++) out[dst + j] += r * x[xs + j];
                }
            }
        }
    }

    public static void plainMerge(int D, float[] x, int xo, float[] branch, int T, float[] out) {
        int n = T * D;
        for (int i = 0; i < n; i++) out[i] = x[xo + i] + branch[i];
    }

    /** The GTrXL output gate: x + sigmoid(W x + b) * branch. */
    public static void gateMerge(int D, Mat gate, float[] bias, float[] x, int xo, float[] branch, int T, float[] scratch,
                                 float[] out, Par par) {
        Gemm.rows(gate, D, 0, D, x, xo, D, T, scratch, 0, D, bias, 0, par.buf);
        int n = T * D;
        for (int i = 0; i < n; i++) out[i] = x[xo + i] + Base.sigmoid(scratch[i]) * branch[i];
    }

    public static void addInto(float[] x, float[] y, int n) {
        for (int i = 0; i < n; i++) x[i] += y[i];
    }
}

package v0id;

public final class Gemm {
    private Gemm() {}

    /** Rows [j0, j1) of W for T token rows: y[yo + t*ldy + j - yoff] = W[j].x[t] (+ bias[j]). */
    public static void rows(Mat m, int K, int j0, int j1, float[] x, int xo, int ldx, int T, float[] y, int yo, int ldy,
                            float[] bias, int yoff, float[] buf) {
        for (int j = j0; j < j1; j++) {
            float[] w;
            int wo;
            if (m.w != null) {
                w = m.w;
                wo = j * K;
            } else {
                m.decode(j, K, buf);
                w = buf;
                wo = 0;
            }
            float bj = bias != null ? bias[j] : 0f;
            for (int t = 0; t < T; t++) y[yo + t * ldy + j - yoff] = Base.dot(w, wo, x, xo + t * ldx, K) + bj;
        }
    }

    /** y = x W^T over all rows in blocks of `grain` rows, split over the threads. */
    public static void par(final Par par, final Mat m, final int K, final int rows, final float[] x, final int xo, final int ldx,
                           final int T, final float[] y, final int yo, final int ldy, final float[] bias, final int grain) {
        par.pfor((rows + grain - 1) / grain, 1, new Par.Task() {
            public void run(int b) {
                rows(m, K, b * grain, Base.min(rows, (b + 1) * grain), x, xo, ldx, T, y, yo, ldy, bias, 0, par.buf);
            }
        });
    }
}

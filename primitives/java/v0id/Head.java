package v0id;

/** Read-out, final norm and the ALBERT head vector. */
public final class Head {
    private Head() {}

    /** Last row: mHC read-out (or the single stream), final RMSNorm, dense, GELU, LayerNorm -> y[E]. */
    public static void vector(int S, int D, int E, boolean mhc, Mat hcW, float[] hcA, float[] hcB, float[] finalNorm, Mat dense,
                              float[] denseB, float[] lnW, float[] lnB, float eps, float[] x, float[] tmpNx, float[] tmpH,
                              float[] tmpHn, float[] y, Par par) {
        if (mhc) {
            float ss = 0f;
            for (int j = 0; j < S * D; j++) ss += x[j] * x[j];
            float r = 1.0f / Base.sqrtf(ss / (float) (S * D) + eps);
            for (int j = 0; j < S * D; j++) tmpNx[j] = x[j] * r;
            float[] lg = new float[S];
            Gemm.rows(hcW, S * D, 0, S, tmpNx, 0, S * D, 1, lg, 0, S, null, 0, par.buf);
            for (int j = 0; j < D; j++) tmpH[j] = 0f;
            for (int s = 0; s < S; s++) {
                float g = Base.sigmoid(hcA[0] * lg[s] + hcB[s]);
                for (int j = 0; j < D; j++) tmpH[j] += g * x[s * D + j];
            }
        } else {
            System.arraycopy(x, 0, tmpH, 0, D);
        }
        Norm.rmsnormRows(D, tmpH, 0, finalNorm, 1, eps, tmpHn, 0);
        Gemm.rows(dense, D, 0, E, tmpHn, 0, D, 1, y, 0, E, denseB, 0, par.buf);
        float mean = 0f;
        for (int j = 0; j < E; j++) {
            y[j] = Base.gelu(y[j]);
            mean += y[j];
        }
        mean /= (float) E;
        float variance = 0f;
        for (int j = 0; j < E; j++) variance += (y[j] - mean) * (y[j] - mean);
        float inv = 1.0f / Base.sqrtf(variance / (float) E + eps);
        for (int j = 0; j < E; j++) y[j] = (y[j] - mean) * inv * lnW[j] + lnB[j];
    }
}

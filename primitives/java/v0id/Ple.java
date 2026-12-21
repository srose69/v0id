package v0id;

/** Per-layer embeddings: inputs and the gated read after a layer. */
public final class Ple {
    private Ple() {}

    /** ple_in[t][l] = (rmsnorm(proj * dim^-1/2) * w + lookup * sqrt(PD)) / sqrt(2). */
    public static void inputs(int NPL, int PD, int D, int T, float[] proj, float[] lookup, float[] w, float eps, float[] out) {
        float dimScale = 1.0f / Base.sqrtf((float) D);
        float lookScale = Base.sqrtf((float) PD);
        float invSqrt2 = 0.70710678118654752f;
        for (int t = 0; t < T; t++) {
            for (int l = 0; l < NPL; l++) {
                int base = (t * NPL + l) * PD;
                float ss = 0f;
                for (int j = 0; j < PD; j++) {
                    float v = proj[base + j] * dimScale;
                    ss += v * v;
                }
                float r = 1.0f / Base.sqrtf(ss / (float) PD + eps);
                for (int j = 0; j < PD; j++) out[base + j] = (proj[base + j] * dimScale * r * w[j] + lookup[base + j] * lookScale) * invSqrt2;
            }
        }
    }

    /** x += RMSNorm(out_proj(gelu(gate(x)) * ple_in)) on every stream row. */
    public static void read(Par par, int D, int PD, int S, int NPL, Mat pg, Mat po, float[] pn, float[] x, int Tc, float[] pleIn,
                            int slot, int prow0, int pstep, float eps, float[] shPg, float[] g2, float[] shPo, float[] tmp) {
        Gemm.par(par, pg, D, PD, x, 0, D, Tc * S, shPg, 0, PD, null, 8);
        for (int r = 0; r < Tc * S; r++) {
            int pl = ((prow0 + (r / S) * pstep) * NPL + slot) * PD;
            for (int j = 0; j < PD; j++) g2[r * PD + j] = Base.gelu(shPg[r * PD + j]) * pleIn[pl + j];
        }
        Gemm.par(par, po, PD, D, g2, 0, PD, Tc * S, shPo, 0, D, null, 8);
        Norm.rmsnormRows(D, shPo, 0, pn, Tc * S, eps, tmp, 0);
        Norm.addInto(x, tmp, Tc * S * D);
    }
}

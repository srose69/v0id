package v0id;

/** SwiMGLU (1-bit masks) and the routed / dense FFN stages. */
public final class Moe {
    private Moe() {}

    /** laneMask[b * 8 + i] is 1 when bit i of b is set. */
    private static final float[] LANE = new float[256 * 8];

    static {
        for (int b = 0; b < 256; b++) for (int i = 0; i < 8; i++) LANE[b * 8 + i] = ((b >> i) & 1) == 1 ? 1f : 0f;
    }

    /**
     * The hidden value of one row of one SwiMGLU for one token: sum_m silu(g_m) (full - g_m), full = W[j].x and
     * g_m = (W[j] * M_m).x. w is the decoded row; mb[mo ..] its four masks ([mask][K/8] bytes, 8 weights per byte).
     */
    public static float swimgluRow(float[] w, int wo, float[] x, int xo, byte[] mb, int mo, int K) {
        int kb = K / 8;
        float full = 0f, g0 = 0f, g1 = 0f, g2 = 0f, g3 = 0f;
        for (int c = 0; c < kb; c++) {
            int l0 = (mb[mo + c] & 255) * 8, l1 = (mb[mo + kb + c] & 255) * 8, l2 = (mb[mo + 2 * kb + c] & 255) * 8,
                l3 = (mb[mo + 3 * kb + c] & 255) * 8;
            for (int i = 0; i < 8; i++) {
                float p = w[wo + c * 8 + i] * x[xo + c * 8 + i];
                full += p;
                g0 += p * LANE[l0 + i];
                g1 += p * LANE[l1 + i];
                g2 += p * LANE[l2 + i];
                g3 += p * LANE[l3 + i];
            }
        }
        return Base.silu(g0) * (full - g0) + Base.silu(g1) * (full - g1) + Base.silu(g2) * (full - g2) + Base.silu(g3) * (full - g3);
    }

    /**
     * Routes the tokens (E routed experts, topk each) and appends the shared expert (index E) if shared. E == 0 is a
     * dense FFN: one expert, all tokens, weight 1.
     */
    public static void route(int D, int E, int topk, boolean shared, int ne, Mat router, float[] bias, float[] h, int T,
                             float[] scratch, FfnLists L, Par par) {
        for (int e = 0; e < ne; e++) L.cnt[e] = 0;
        if (E > 0) {
            Gemm.rows(router, D, 0, E, h, 0, D, T, scratch, 0, E, null, 0, par.buf);
            float[] s = L.s, sel = L.sel;
            boolean[] taken = L.taken;
            for (int t = 0; t < T; t++) {
                float total = 0f;
                for (int e = 0; e < E; e++) {
                    s[e] = Base.sigmoid(scratch[t * E + e]);
                    sel[e] = s[e] + bias[e];
                    taken[e] = false;
                }
                for (int k = 0; k < topk; k++) {
                    int best = E;
                    for (int e = 0; e < E; e++) if (!taken[e] && (best == E || sel[e] > sel[best])) best = e;
                    taken[best] = true;
                    L.pick[t][k] = best;
                    total += s[best];
                }
                if (total < 1e-9f) total = 1e-9f;
                for (int k = 0; k < topk; k++) {
                    int e = L.pick[t][k];
                    L.rows[e][L.cnt[e]] = t;
                    L.wts[e][L.cnt[e]] = s[e] / total;
                    L.cnt[e]++;
                }
            }
        }
        if (E == 0 || shared) {
            for (int t = 0; t < T; t++) {
                L.rows[ne - 1][t] = t;
                L.wts[ne - 1][t] = 1f;
            }
            L.cnt[ne - 1] = T;
        }
    }

    /**
     * Stage 1 computes the hidden rows of every used expert, stage 2 the down projections and the weighted sum into
     * out[T][D]. hidden is shared scratch [ne][KMAXT][H].
     */
    public static void experts(final Par par, final int D, final int H, final int ne, final Experts X, final FfnLists L, final float[] h,
                               final int T, final float[] hidden, final float[] out) {
        final int JB = H / 8;
        final int[] first = new int[ne];
        int items = 0;
        for (int e = 0; e < ne; e++) {
            first[e] = items;
            if (L.cnt[e] > 0) items += JB;
        }
        par.pfor(items, 1, new Par.Task() {
            public void run(int it) {
                int e = 0;
                while (e + 1 < ne && !(L.cnt[e] > 0 && it >= first[e] && it < first[e] + JB)) e++;
                int jb = it - first[e];
                int cnt = L.cnt[e];
                for (int r = 0; r < 8; r++) {
                    int j = jb * 8 + r;
                    Mat m = X.w[e];
                    float[] w;
                    int wo;
                    if (m.w != null) {
                        w = m.w;
                        wo = j * D;
                    } else {
                        m.decode(j, D, par.buf);
                        w = par.buf;
                        wo = 0;
                    }
                    int mo = X.bits[e] + j * 4 * (D / 8);
                    for (int i = 0; i < cnt; i++) {
                        int row = L.rows[e][i];
                        hidden[(e * Base.KMAXT + i) * H + j] = swimgluRow(w, wo, h, row * D, X.blob, mo, D);
                    }
                }
            }
        });
        par.pfor(D / 8, 1, new Par.Task() {
            public void run(int db) {
                float[] acc = new float[T * 8];
                float[] yb = new float[Base.KMAXT * 8];
                for (int e = 0; e < ne; e++) {
                    int cnt = L.cnt[e];
                    if (cnt == 0) continue;
                    Gemm.rows(X.down[e], H, db * 8, db * 8 + 8, hidden, e * Base.KMAXT * H, H, cnt, yb, 0, 8, null, db * 8, par.buf);
                    for (int i = 0; i < cnt; i++) {
                        int row = L.rows[e][i];
                        float wt = L.wts[e][i];
                        for (int r = 0; r < 8; r++) acc[row * 8 + r] += wt * yb[i * 8 + r];
                    }
                }
                for (int t = 0; t < T; t++) System.arraycopy(acc, t * 8, out, t * D + db * 8, 8);
            }
        });
    }
}

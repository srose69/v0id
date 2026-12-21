package v0id;

/**
 * RoPE, softmax attention of one head, and the three parallel stages of an attention layer (projections, K/V cache
 * write, attention over every window with the timescale gate).
 */
public final class Attention {
    private Attention() {}

    public static void ropePairs(int HD, float[] v, int vo, float[] cs, int co, float[] sn, int so) {
        for (int i = 0; i < HD / 2; i++) {
            float a = v[vo + 2 * i], b = v[vo + 2 * i + 1];
            v[vo + 2 * i] = a * cs[co + i] - b * sn[so + i];
            v[vo + 2 * i + 1] = a * sn[so + i] + b * cs[co + i];
        }
    }

    /** Softmax attention of one query head over keys [start, end) of one kv head (base offsets ko, vo); out[oo..] is written. */
    public static void attend(int HD, float[] q, int qo, float[] kc, int ko, float[] vc, int vo, int start, int end, float[] scores,
                              float[] out, int oo) {
        int n = end - start;
        if (n <= 0) { // no visible key: the attention contributes zero
            for (int i = 0; i < HD; i++) out[oo + i] = 0f;
            return;
        }
        float top = -1e30f;
        for (int p = 0; p < n; p++) {
            float s = Base.dot(kc, ko + (start + p) * HD, q, qo, HD);
            scores[p] = s;
            if (s > top) top = s;
        }
        float sum = 0f;
        for (int p = 0; p < n; p++) {
            float e = Base.expf(scores[p] - top);
            scores[p] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < HD; i++) out[oo + i] = 0f;
        for (int p = 0; p < n; p++) {
            float w = scores[p] * inv;
            int vp = vo + (start + p) * HD;
            for (int i = 0; i < HD; i++) out[oo + i] += w * vc[vp + i];
        }
    }

    /** Stage 1: q (rows r0.. of h), and k, v for all rows when this layer owns K/V. */
    public static void project(final Par par, final int D, final int H, final int KVH, final int HD, final boolean owns, final Mat wq,
                               final Mat wk, final Mat wv, final float[] h, final int r0, final int Tc, final float[] q,
                               final float[] k, final float[] v) {
        final int QB = H * HD / 8, KB = KVH * HD / 8;
        par.pfor(QB + (owns ? 2 * KB : 0), 1, new Par.Task() {
            public void run(int it) {
                if (it < QB) Gemm.rows(wq, D, it * 8, it * 8 + 8, h, r0 * D, D, Tc - r0, q, 0, H * HD, null, 0, par.buf);
                else if (it < QB + KB) Gemm.rows(wk, D, (it - QB) * 8, (it - QB) * 8 + 8, h, 0, D, Tc, k, 0, KVH * HD, null, 0, par.buf);
                else Gemm.rows(wv, D, (it - QB - KB) * 8, (it - QB - KB) * 8 + 8, h, 0, D, Tc, v, 0, KVH * HD, null, 0, par.buf);
            }
        });
    }

    /** Stage 2: rotate k and store k, v into the cache slots of positions p0 + t * pstep. */
    public static void cache(Par par, final int KVH, final int HD, final int KEV, final int KOFF, final float[] k, final float[] v,
                             final float[] kc, final float[] vc, final float[] cs, final float[] sn, final int p0, final int pstep,
                             final int capSlots, int Tc) {
        par.pfor(Tc * KVH, 1, new Par.Task() {
            public void run(int it) {
                int t = it / KVH, g = it % KVH;
                int pos = p0 + t * pstep;
                int at = (g * capSlots + (pos - KOFF) / KEV) * HD;
                System.arraycopy(k, t * KVH * HD + g * HD, kc, at, HD);
                ropePairs(HD, kc, at, cs, pos * (HD / 2), sn, pos * (HD / 2));
                System.arraycopy(v, t * KVH * HD + g * HD, vc, at, HD);
            }
        });
    }

    /** Stage 3: attention per (query row, head) over every window, mixed by the gate when there are several. */
    public static void core(final Par par, final int D, final int H, final int KVH, final int HD, final int KEV, final int KOFF,
                            final int[] windows, final float[] scores, final float[] q, final float[] kc, final float[] vc,
                            final float[] cs, final float[] sn, final Mat gw, final float[] gb, final float[] h, final int r0,
                            final int p0, final int pstep, final int capSlots, int Tq, final float[] att) {
        final int NW = windows.length;
        final float scale = 1.0f / Base.sqrtf((float) HD);
        par.pfor(Tq * H, 1, new Par.Task() {
            public void run(int it) {
                int tq = it / H, hh = it % H;
                int t = r0 + tq;
                int qpos = p0 + t * pstep;
                int g = hh / (H / KVH);
                float[] qv = par.qv;
                System.arraycopy(q, (tq * H + hh) * HD, qv, 0, HD);
                ropePairs(HD, qv, 0, cs, qpos * (HD / 2), sn, qpos * (HD / 2));
                for (int d = 0; d < HD; d++) qv[d] *= scale;
                int kbase = g * capSlots * HD;
                float[] ow = par.ow;
                int ke = qpos >= KOFF ? (qpos - KOFF) / KEV + 1 : 0; // cached slots at or before qpos
                for (int wi = 0; wi < NW; wi++) {
                    int low = qpos + 1 > windows[wi] ? qpos + 1 - windows[wi] : 0;
                    int ks = low > KOFF ? (low - KOFF + KEV - 1) / KEV : 0;
                    attend(HD, qv, 0, kc, kbase, vc, kbase, ks, Base.max(ks, ke), scores, ow, wi * HD);
                }
                int dst = (tq * H + hh) * HD;
                if (NW == 1) {
                    System.arraycopy(ow, 0, att, dst, HD);
                    return;
                }
                float[] gl = par.gl;
                float top = -1e30f;
                for (int wi = 0; wi < NW; wi++) {
                    float acc = gb[hh * NW + wi] + Base.dot(gw.w, (hh * NW + wi) * D, h, t * D, D);
                    gl[wi] = acc;
                    if (acc > top) top = acc;
                }
                float sum = 0f;
                for (int wi = 0; wi < NW; wi++) {
                    gl[wi] = Base.expf(gl[wi] - top);
                    sum += gl[wi];
                }
                for (int d = 0; d < HD; d++) {
                    float acc = 0f;
                    for (int wi = 0; wi < NW; wi++) acc += gl[wi] / sum * ow[wi * HD + d];
                    att[dst + d] = acc;
                }
            }
        });
    }
}

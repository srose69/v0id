package v0id;

/**
 * A [rows][K] row-major matrix in its stored format, read in place from the weight blob. NVFP4 (Q4): per row K/2 code
 * bytes (byte b of a 16-block holds element b in the low nibble and b+8 in the high one), one scale byte per 16 and a
 * 256-entry table lut[scale byte]. Rows are decoded one at a time into a scratch row, never expanded in memory,
 * unless the caller asks for an expanded float copy (faster, 4 bytes per weight).
 */
public final class Mat {
    public static final int F32 = 0, F16 = 1, Q4 = 2;

    public final int fmt;
    public final byte[] b;
    public final int off, soff;
    public final float[] lut;
    /** The whole matrix as floats, or null. */
    public float[] w;
    /** A token table read row by row straight from a WeightSource (offload mode): where it is, and room for one row. */
    private WeightSource src;
    private int srcOff;
    private byte[] rowBytes;

    private static final float[] E2M1 = {0f, .5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0f, -.5f, -1f, -1.5f, -2f, -3f, -4f, -6f};

    private Mat(int fmt, byte[] b, int off, int soff, float[] lut) {
        this.fmt = fmt;
        this.b = b;
        this.off = off;
        this.soff = soff;
        this.lut = lut;
    }

    public static int i32(byte[] b, int o) {
        return (b[o] & 255) | (b[o + 1] & 255) << 8 | (b[o + 2] & 255) << 16 | (b[o + 3] & 255) << 24;
    }

    public static float f32(byte[] b, int o) { return Float.intBitsToFloat(i32(b, o)); }

    public static float[] vec(byte[] b, int off, int n) {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = f32(b, off + 4 * i);
        return v;
    }

    /** expand: keep a float copy of the matrix (f32 and f16 only). */
    public static Mat f32(byte[] b, int off, int rows, int cols, boolean expand) {
        Mat m = new Mat(F32, b, off, 0, null);
        if (expand) m.w = vec(b, off, rows * cols);
        return m;
    }

    public static Mat f16(byte[] b, int off, int rows, int cols, boolean expand) {
        Mat m = new Mat(F16, b, off, 0, null);
        if (expand) {
            m.w = new float[rows * cols];
            for (int i = 0; i < m.w.length; i++) m.w[i] = half(b[off + 2 * i] & 255 | (b[off + 2 * i + 1] & 255) << 8);
        }
        return m;
    }

    /** A table that is never loaded whole: gather() reads the one row it needs from the source (f32 or f16 only). */
    public static Mat streamed(WeightSource source, int fmt, int absOff, int rows, int cols) {
        Mat m = new Mat(fmt, null, absOff, 0, null);
        m.src = source;
        m.srcOff = absOff;
        m.rowBytes = new byte[cols * (fmt == F32 ? 4 : 2)];
        return m;
    }

    public static Mat q4(byte[] b, int off, int soff, int loff, int rows, int cols) {
        return new Mat(Q4, b, off, soff, vec(b, loff, 256));
    }

    static float half(int h) {
        int sign = (h & 0x8000) << 16;
        int exp = (h >> 10) & 31;
        int man = h & 0x3ff;
        if (exp == 0) {
            if (man == 0) return Float.intBitsToFloat(sign);
            int e = 113;
            while ((man & 0x400) == 0) {
                man <<= 1;
                e--;
            }
            return Float.intBitsToFloat(sign | e << 23 | (man & 0x3ff) << 13);
        }
        if (exp == 31) return Float.intBitsToFloat(sign | 0x7f800000 | man << 13);
        return Float.intBitsToFloat(sign | (exp + 112) << 23 | man << 13);
    }

    /** Row j (K values) into out[0, K). */
    public void decode(int j, int K, float[] out) {
        if (fmt == F32) {
            int o = off + j * K * 4;
            for (int i = 0; i < K; i++) out[i] = f32(b, o + 4 * i);
        } else if (fmt == F16) {
            int o = off + j * K * 2;
            for (int i = 0; i < K; i++) out[i] = half(b[o + 2 * i] & 255 | (b[o + 2 * i + 1] & 255) << 8);
        } else {
            int c = off + j * (K / 2), s = soff + j * (K / 16);
            for (int blk = 0; blk < K / 16; blk++) {
                float sc = lut[b[s + blk] & 255];
                int o = blk * 16;
                for (int i = 0; i < 8; i++) {
                    int v = b[c + blk * 8 + i] & 255;
                    out[o + i] = E2M1[v & 15] * sc;
                    out[o + i + 8] = E2M1[v >> 4] * sc;
                }
            }
        }
    }

    /** Embedding-style lookup: row id of n values into out[oo..]. */
    public void gather(int id, float[] out, int oo, int n) {
        if (fmt == Q4) throw new IllegalArgumentException("embedding tables cannot be NVFP4");
        if (src != null) {
            src.read(srcOff + id * rowBytes.length, rowBytes, 0, rowBytes.length);
            for (int i = 0; i < n; i++) {
                out[oo + i] = fmt == F32 ? f32(rowBytes, 4 * i) : half(rowBytes[2 * i] & 255 | (rowBytes[2 * i + 1] & 255) << 8);
            }
        } else if (w != null) {
            System.arraycopy(w, id * n, out, oo, n);
        } else if (fmt == F32) {
            for (int i = 0; i < n; i++) out[oo + i] = f32(b, off + (id * n + i) * 4);
        } else {
            int o = off + id * n * 2;
            for (int i = 0; i < n; i++) out[oo + i] = half(b[o + 2 * i] & 255 | (b[o + 2 * i + 1] & 255) << 8);
        }
    }
}

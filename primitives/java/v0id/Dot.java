package v0id;

/** The dot product every kernel ends in. Here the plain version, four accumulators (Java SE swaps in a faster Dot). */
final class Dot {
    private Dot() {}

    static float dot(float[] a, int ao, float[] x, int xo, int n) {
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            a0 += a[ao + i] * x[xo + i];
            a1 += a[ao + i + 1] * x[xo + i + 1];
            a2 += a[ao + i + 2] * x[xo + i + 2];
            a3 += a[ao + i + 3] * x[xo + i + 3];
        }
        for (; i < n; i++) a0 += a[ao + i] * x[xo + i];
        return (a0 + a1) + (a2 + a3);
    }
}

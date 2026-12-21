package v0id;

/**
 * The dot product every kernel ends in. If the class v0id.VectorDot is on the class path (it needs the incubator module
 * jdk.incubator.vector: javac and java --add-modules jdk.incubator.vector) it does the work with SIMD vectors; otherwise
 * the plain loop below does.
 */
final class Dot {
    private Dot() {}

    /** The vector version, when there is one. */
    interface Impl {
        float dot(float[] a, int ao, float[] x, int xo, int n);
    }

    private static final Impl VECTOR = load();

    private static Impl load() {
        try {
            return (Impl) Class.forName("v0id.VectorDot").getDeclaredConstructor().newInstance();
        } catch (Throwable t) {
            return null;
        }
    }

    /** Whether the SIMD version is in use. */
    public static boolean vectorized() { return VECTOR != null; }

    static float dot(float[] a, int ao, float[] x, int xo, int n) {
        Impl v = VECTOR;
        if (v != null) return v.dot(a, ao, x, xo, n);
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

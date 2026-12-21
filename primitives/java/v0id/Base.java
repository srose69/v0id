package v0id;

/**
 * Scalar math shared by every kernel. Written for CLDC 1.1 (Java ME): no generics, no collections, and none of
 * Math.exp / Math.tanh / Math.pow, which CLDC does not have.
 */
public final class Base {
    private Base() {}

    /** Token rows one forward call may carry. */
    public static final int KMAXT = 128;

    /** exp(x) with ~1e-7 relative error (Cephes polynomial, the one the C++, Zig and Go kernels use). */
    public static float expf(float x) {
        if (x > 88.3762626647949f) x = 88.3762626647949f;
        else if (x < -88.3762626647949f) x = -88.3762626647949f;
        float t = x * 1.44269504088896341f + 0.5f;
        int fi = (int) t;
        if ((float) fi > t) fi--;
        float fx = (float) fi;
        x -= fx * 0.693359375f;
        x -= fx * -2.12194440e-4f;
        float z = x * x;
        float y = 1.9875691500e-4f;
        y = y * x + 1.3981999507e-3f;
        y = y * x + 8.3334519073e-3f;
        y = y * x + 4.1665795894e-2f;
        y = y * x + 1.6666665459e-1f;
        y = y * x + 5.0000001201e-1f;
        y = y * z + x + 1.0f;
        return y * Float.intBitsToFloat((fi + 127) << 23);
    }

    public static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

    public static float silu(float x) { return x * sigmoid(x); }

    /** The tanh approximation of GELU, computed through exp like the vector kernels do. */
    public static float gelu(float x) {
        float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        if (u > 10f) u = 10f;
        else if (u < -10f) u = -10f;
        float e = expf(u + u);
        return 0.5f * x * (1.0f + (e - 1.0f) / (e + 1.0f));
    }

    public static float sqrtf(float x) { return (float) Math.sqrt((double) x); }

    /** sum_i a[ao + i] * x[xo + i], i < n. */
    public static float dot(float[] a, int ao, float[] x, int xo, int n) {
        return Dot.dot(a, ao, x, xo, n);
    }

    public static int min(int a, int b) { return a < b ? a : b; }

    public static int max(int a, int b) { return a > b ? a : b; }
}

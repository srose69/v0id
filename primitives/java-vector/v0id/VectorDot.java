package v0id;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/** The dot product with SIMD vectors (Java's Vector API, an incubator module: --add-modules jdk.incubator.vector). */
public final class VectorDot implements Dot.Impl {
    private static final VectorSpecies<Float> SP = FloatVector.SPECIES_PREFERRED;

    public float dot(float[] a, int ao, float[] x, int xo, int n) {
        int step = SP.length();
        int i = 0;
        FloatVector s0 = FloatVector.zero(SP), s1 = FloatVector.zero(SP);
        for (; i + 2 * step <= n; i += 2 * step) {
            s0 = FloatVector.fromArray(SP, a, ao + i).fma(FloatVector.fromArray(SP, x, xo + i), s0);
            s1 = FloatVector.fromArray(SP, a, ao + i + step).fma(FloatVector.fromArray(SP, x, xo + i + step), s1);
        }
        for (; i + step <= n; i += step) s0 = FloatVector.fromArray(SP, a, ao + i).fma(FloatVector.fromArray(SP, x, xo + i), s0);
        float r = s0.add(s1).reduceLanes(VectorOperators.ADD);
        for (; i < n; i++) r += a[ao + i] * x[xo + i];
        return r;
    }
}

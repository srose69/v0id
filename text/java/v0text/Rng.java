package v0text;

/** xoshiro256** seeded through splitmix64: the same stream in every language port of the text layer. */
public final class Rng {
    private final long[] s = new long[4];

    public Rng(long seed) {
        for (int i = 0; i < 4; i++) {
            seed += 0x9E3779B97F4A7C15L;
            long z = seed;
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
            s[i] = z ^ (z >>> 31);
        }
    }

    private static long rotl(long x, int k) { return (x << k) | (x >>> (64 - k)); }

    /** The next 64 random bits. */
    public long next() {
        long result = rotl(s[1] * 5, 7) * 9;
        long t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    /** A number in [0, 1) with 53 random bits. */
    public double uniform() { return (double) (next() >>> 11) * (1.0 / 9007199254740992.0); }
}

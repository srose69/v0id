package v0id;

/** The weights as a byte[] in RAM: a model built from it uses the array in place (no buffer, no reading). */
public final class ArraySource implements WeightSource {
    private final byte[] data;

    public ArraySource(byte[] data) { this.data = data; }

    public byte[] data() { return data; }

    public void read(int offset, byte[] dst, int dstOff, int len) { System.arraycopy(data, offset, dst, dstOff, len); }

    public int length() { return data.length; }
}

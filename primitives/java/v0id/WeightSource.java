package v0id;

/**
 * Where the weights are, when they are not all in RAM: a source answers "give me these bytes". A phone that cannot hold a model in its heap keeps
 * the weights in persistent storage (the record store) and reads one layer at a time into a single buffer (Model / Shard offload mode).
 */
public interface WeightSource {
    /** Copies len bytes starting at offset of the weight blob into dst[dstOff...]. */
    void read(int offset, byte[] dst, int dstOff, int len);

    /** The size of the blob in bytes. */
    int length();
}

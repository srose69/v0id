package v0id;

/** What travels between the shards of a model split by layers: the ids (to the first shard), the hidden state, the per-layer
 * embedding inputs the later shards still need, and what the last shard sends back. */
public final class ShardState {
    public int T, pos0;
    public boolean want;
    public int[] ids = new int[0];
    /** Where the layers of the earlier shards left the schedule: live rows, position of the first, its row in the PLE inputs, row stride. */
    public int tc, p0, prow0, pstep;
    /** The earlier shards ended this call (nothing after the last K/V owner is needed when no logits are wanted). */
    public boolean finished;
    public final float[] x;
    public int nx;
    public final float[] ple;
    public int nple;
    public final float[] logits;
    public int nlogits;

    public ShardState(int maxX, int maxPle, int vocab) {
        x = new float[maxX];
        ple = new float[maxPle];
        logits = new float[vocab];
    }
}

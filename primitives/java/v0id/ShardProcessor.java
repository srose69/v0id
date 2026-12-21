package v0id;

/** What a generated shard offers to the server. */
public interface ShardProcessor {
    ShardState newState();

    /** Runs this shard's layers on st: the first shard reads st.ids, the others st.x / st.ple; the last fills st.logits. */
    void process(ShardState st);
}

package v0id;

/** Routing state of one layer: per expert the token rows it handles and their weights. */
public final class FfnLists {
    public final int[] cnt;
    public final int[][] rows;
    public final float[][] wts;
    public final int[][] pick;
    final float[] s, sel;
    final boolean[] taken;

    public FfnLists(int ne, int topk) {
        cnt = new int[ne];
        rows = new int[ne][Base.KMAXT];
        wts = new float[ne][Base.KMAXT];
        pick = new int[Base.KMAXT][topk < 1 ? 1 : topk];
        s = new float[ne];
        sel = new float[ne];
        taken = new boolean[ne];
    }
}

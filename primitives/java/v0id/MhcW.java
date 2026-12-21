package v0id;

/** The weights that produce the stream maps of one sublayer (manifold hyper-connections). */
public final class MhcW {
    public final Mat w;
    public final float[] alpha, bias;

    public MhcW(Mat w, float[] alpha, float[] bias) {
        this.w = w;
        this.alpha = alpha;
        this.bias = bias;
    }
}

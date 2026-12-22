package v0text;

/** The generation loop over any model: a Forward and a Sink are all it needs. */
public final class Generate {
    private Generate() {}

    /** One call of a model's forward pass (the signature of v0id.Model.forward). */
    public interface Forward {
        void forward(int[] ids, int pos0, boolean wantLogits, float[] logits);
    }

    /** Receives every piece of text that became complete. */
    public interface Sink {
        void text(String s);
    }

    /** What happened: the generated ids and why it stopped ("eos", "max_new_tokens", "context"). */
    public static final class Result {
        public int[] ids;
        public String reason;
    }

    public static Result run(Tokenizer tok, Forward model, int vocab, int contextLen, int chunk, int[] prompt, int maxNew, float temperature,
                             float topP, int topK, Rng rng, Sink sink) {
        if (prompt.length == 0 || prompt.length >= contextLen) throw new IllegalArgumentException("the prompt does not fit the context");
        float[] logits = new float[vocab];
        for (int i = 0; i < prompt.length; i += chunk) {
            int end = i + chunk < prompt.length ? i + chunk : prompt.length;
            int[] part = new int[end - i];
            System.arraycopy(prompt, i, part, 0, part.length);
            model.forward(part, i, end == prompt.length, logits);
        }
        Stream stream = new Stream();
        Tokenizer.Ints out = new Tokenizer.Ints();
        int pos = prompt.length;
        String reason = "max_new_tokens";
        for (int step = 0; step < maxNew; step++) {
            int id = Sampler.sample(logits, Tokenizer.BANNED, temperature, topP, topK, rng);
            if (id < 0) throw new RuntimeException("no token can be sampled (non-finite logits)");
            if (id == Tokenizer.IM_END || id == Tokenizer.ENDOFTEXT) {
                reason = "eos";
                break;
            }
            out.add(id);
            String s = stream.push(tok, id);
            if (s.length() > 0 && sink != null) sink.text(s);
            if (step + 1 == maxNew) break;
            if (pos >= contextLen) {
                reason = "context";
                break;
            }
            model.forward(new int[] {id}, pos++, true, logits);
        }
        String tail = stream.flush();
        if (tail.length() > 0 && sink != null) sink.text(tail);
        Result r = new Result();
        r.ids = out.toArray();
        r.reason = reason;
        return r;
    }
}

// A chat with an exported v0id model, and the shortest example of embedding one in a Java program.
//
//   javac -d classes $(find src -name '*.java') && java -cp classes Chat --message "hello"
//   java -cp classes Chat --message "hello" --system "Answer in one line." --effort off
//   java -cp classes Chat --prompt "Once upon a time" --tokens 80 --threads 8
import java.nio.file.Files;
import java.nio.file.Paths;
import v0id.Model;
import v0text.Generate;
import v0text.Rng;
import v0text.Tokenizer;

public final class Chat {
    public static void main(String[] args) throws Exception {
        String weights = "weights.bin", tokenizer = "tokenizer.bin", message = null, prompt = null, system = null, effort = "high";
        int tokens = 120, topK = 40, threads = 4;
        float temperature = 0.8f, topP = 0.9f;
        long seed = 42;
        boolean ids = false;
        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if (a.equals("--weights")) weights = args[++i];
            else if (a.equals("--tokenizer")) tokenizer = args[++i];
            else if (a.equals("--message")) message = args[++i];
            else if (a.equals("--prompt")) prompt = args[++i];
            else if (a.equals("--system")) system = args[++i];
            else if (a.equals("--effort")) effort = args[++i];
            else if (a.equals("--tokens")) tokens = Integer.parseInt(args[++i]);
            else if (a.equals("--temperature")) temperature = Float.parseFloat(args[++i]);
            else if (a.equals("--top-p")) topP = Float.parseFloat(args[++i]);
            else if (a.equals("--top-k")) topK = Integer.parseInt(args[++i]);
            else if (a.equals("--seed")) seed = Long.parseLong(args[++i]);
            else if (a.equals("--threads")) threads = Integer.parseInt(args[++i]);
            else if (a.equals("--ids")) ids = true;
        }
        if (message == null && prompt == null) {
            System.err.println("give --message or --prompt");
            System.exit(2);
        }
        Tokenizer tok = new Tokenizer(Files.readAllBytes(Paths.get(tokenizer)));
        final Model model = new Model(Files.readAllBytes(Paths.get(weights)), threads);
        int[] start;
        if (message != null) {
            int level = effort.equals("xhigh") ? Tokenizer.EFFORT_XHIGH : effort.equals("low") ? Tokenizer.EFFORT_LOW : effort.equals("off") ? Tokenizer.EFFORT_OFF : Tokenizer.EFFORT_HIGH;
            int[] roles = system == null ? new int[] {Tokenizer.ROLE_USER} : new int[] {Tokenizer.ROLE_SYSTEM, Tokenizer.ROLE_USER};
            String[] texts = system == null ? new String[] {message} : new String[] {system, message};
            start = tok.chatPrompt(roles, texts, null, null, level, null, Math.min(384, Model.CONTEXT_LEN / 2));
        } else {
            start = tok.encode(prompt);                                // raw text: no BOS, the first token is the first token of the text
            if (start.length == 0) start = new int[] {Tokenizer.ENDOFTEXT};
        }
        final boolean quiet = ids;
        Generate.Result r = Generate.run(tok, new Generate.Forward() {
            public void forward(int[] in, int pos0, boolean want, float[] logits) { model.forward(in, pos0, want, logits); }
        }, Model.VOCAB, Model.CONTEXT_LEN, Model.MAX_TOKENS_PER_CALL, start, tokens, temperature, topP, topK, new Rng(seed), new Generate.Sink() {
            public void text(String s) {
                if (!quiet) System.out.print(s);
            }
        });
        if (ids) {
            StringBuffer sb = new StringBuffer("[");
            for (int i = 0; i < r.ids.length; i++) sb.append(i > 0 ? "," : "").append(r.ids[i]);
            System.out.println(sb.append("]"));
        } else {
            System.out.println();
        }
        System.err.println("[" + r.ids.length + " tokens, stopped: " + r.reason + "]");
        model.close();
    }
}

// java TextCheck tokenizer.bin fixtures.txt  -- runs the text layer against the reference (tests/text_fixtures.py to_lines).
import java.io.*;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import v0text.*;

public final class TextCheck {
    static int failures, checks, prompts, refusals;

    static byte[] unhex(String s) {
        byte[] b = new byte[s.length() / 2];
        for (int i = 0; i < b.length; i++) b[i] = (byte) Integer.parseInt(s.substring(2 * i, 2 * i + 2), 16);
        return b;
    }

    static String text(String hex) { return new String(unhex(hex), StandardCharsets.UTF_8); }

    static int[] ints(String csv) {
        if (csv.isEmpty()) return new int[0];
        String[] p = csv.split(",");
        int[] r = new int[p.length];
        for (int i = 0; i < p.length; i++) r[i] = Integer.parseInt(p[i]);
        return r;
    }

    static void check(boolean ok, String what) {
        checks++;
        if (!ok && failures++ < 5) System.out.println("FAIL " + what);
    }

    public static void main(String[] args) throws Exception {
        Tokenizer tok = new Tokenizer(Files.readAllBytes(Paths.get(args[0])));
        for (String line : Files.readAllLines(Paths.get(args[1]), StandardCharsets.UTF_8)) {
            String[] f = line.split("\t", -1);
            if (f[0].equals("ENC")) {
                check(Arrays.equals(tok.encode(text(f[1])), ints(f[2])), "encode " + f[1]);
            } else if (f[0].equals("DEC")) {
                int[] ids = ints(f[1]);
                String want = text(f[2]);
                check(tok.decode(ids, ids.length).equals(want), "decode " + f[1]);
                Stream st = new Stream();
                StringBuffer sb = new StringBuffer();
                for (int id : ids) sb.append(st.push(tok, id));
                check(sb.append(st.flush()).toString().equals(want), "stream " + f[1]);
            } else if (f[0].equals("CHAT")) {
                // CHAT cap effort tools|- ids|- messages, a message being role:text:reasoning|-:call+call|- (all text in hex)
                int cap = Integer.parseInt(f[1]), effort = Integer.parseInt(f[2]);
                String tools = f[3].equals("-") ? null : text(f[3]);
                String[] ms = f[5].split(",", -1);
                int[] roles = new int[ms.length];
                String[] texts = new String[ms.length], reasonings = new String[ms.length];
                String[][] calls = new String[ms.length][];
                for (int i = 0; i < ms.length; i++) {
                    String[] p = ms[i].split(":", -1);
                    roles[i] = Integer.parseInt(p[0]);
                    texts[i] = text(p[1]);
                    reasonings[i] = p[2].equals("-") ? null : text(p[2]);
                    if (!p[3].equals("-")) {
                        String[] c = p[3].split("\\+");
                        calls[i] = new String[c.length];
                        for (int k = 0; k < c.length; k++) calls[i][k] = text(c[k]);
                    }
                }
                try {
                    int[] got = tok.chatPrompt(roles, texts, reasonings, calls, effort, tools, cap);
                    check(!f[4].equals("-") && Arrays.equals(got, ints(f[4])), "chat " + line);
                    prompts++;
                } catch (IllegalArgumentException e) {
                    check(f[4].equals("-"), "chat error " + line);
                    refusals++;
                }
            } else if (f[0].equals("RNG")) {
                Rng r = new Rng(new BigInteger(f[1]).longValue());
                String[] want = f[2].split(",");
                for (int i = 0; i < want.length; i++) check(new BigInteger(Long.toUnsignedString(r.next())).equals(new BigInteger(want[i])), "rng " + f[1] + " #" + i);
            } else if (f[0].equals("SAMPLE")) {
                float temperature = Float.intBitsToFloat((int) Long.parseLong(f[1], 16)), topP = Float.intBitsToFloat((int) Long.parseLong(f[2], 16));
                int topK = Integer.parseInt(f[3]);
                Rng r = new Rng(new BigInteger(f[4]).longValue());
                String[] bits = f[5].split(",");
                float[] logits = new float[bits.length];
                for (int i = 0; i < bits.length; i++) logits[i] = Float.intBitsToFloat((int) Long.parseLong(bits[i], 16));
                int[] banned = ints(f[6]), draws = ints(f[7]);
                for (int i = 0; i < draws.length; i++) check(Sampler.sample(logits, banned, temperature, topP, topK, r) == draws[i], "sample " + f[1] + " draw " + i);
            }
        }
        check(prompts > 150 && refusals > 10, "the fixtures hold " + prompts + " prompts and " + refusals + " refusals");
        System.out.println(checks + " checks, " + failures + " failed");
        System.exit(failures == 0 ? 0 : 1);
    }
}

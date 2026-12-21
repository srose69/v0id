// java TextCheck tokenizer.bin fixtures.txt  -- runs the text layer against the reference (tests/text_fixtures.py to_lines).
import java.io.*;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import v0text.*;

public final class TextCheck {
    static int failures, checks;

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
                int cap = Integer.parseInt(f[1]);
                int[] roles = ints(f[3]);
                String[] hex = f[4].split(",");
                boolean[] assistant = new boolean[roles.length];
                String[] texts = new String[roles.length];
                for (int i = 0; i < roles.length; i++) {
                    assistant[i] = roles[i] == 1;
                    texts[i] = text(hex[i]);
                }
                try {
                    int[] got = tok.chatPrompt(assistant, texts, cap);
                    check(!f[2].equals("-") && Arrays.equals(got, ints(f[2])), "chat " + line);
                } catch (IllegalArgumentException e) {
                    check(f[2].equals("-"), "chat error " + line);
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
        System.out.println(checks + " checks, " + failures + " failed");
        System.exit(failures == 0 ? 0 : 1);
    }
}

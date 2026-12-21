package v0text;

/**
 * An incremental detokenizer that never emits half a character: invalid sequences become U+FFFD (one per maximal invalid
 * prefix, like the tokenizers library), an unfinished tail is held back.
 */
public final class Stream {
    private final byte[] pending = new byte[4];
    private int n;

    /** The text that token id completes (possibly empty). */
    public String push(Tokenizer tok, int id) {
        if (id < 0 || id >= tok.bytes.length || tok.bytes[id] == null) return "";
        byte[] t = tok.bytes[id];
        byte[] all = new byte[n + t.length];
        System.arraycopy(pending, 0, all, 0, n);
        System.arraycopy(t, 0, all, n, t.length);
        n = 0;
        StringBuffer sb = new StringBuffer();
        int i = 0;
        while (i < all.length) {
            int need = length(all, i);
            if (need > 0) {
                sb.append(decode(all, i, need));
                i += need;
            } else if (need < 0) { // cut off by the end
                n = all.length - i;
                System.arraycopy(all, i, pending, 0, n);
                break;
            } else {
                sb.append('�');
                i += bad;
            }
        }
        return sb.toString();
    }

    /** U+FFFD for an unfinished tail. */
    public String flush() {
        if (n == 0) return "";
        n = 0;
        return "�";
    }

    private int bad;

    /** The length of the valid sequence at i; 0 if invalid (bad = length of the maximal invalid prefix); -1 if it is cut off by the end. */
    private int length(byte[] p, int i) {
        int b = p[i] & 255;
        int need, lo = 0x80, hi = 0xBF;
        if (b < 0x80) return 1;
        if (b >= 0xC2 && b <= 0xDF) {
            need = 2;
        } else if (b >= 0xE0 && b <= 0xEF) {
            need = 3;
            if (b == 0xE0) lo = 0xA0;
            if (b == 0xED) hi = 0x9F;
        } else if (b >= 0xF0 && b <= 0xF4) {
            need = 4;
            if (b == 0xF0) lo = 0x90;
            if (b == 0xF4) hi = 0x8F;
        } else {
            bad = 1;
            return 0;
        }
        for (int k = 1; k < need; k++) {
            if (i + k >= p.length) return -1;
            int c = p[i + k] & 255;
            if (c < lo || c > hi) {
                bad = k;
                return 0;
            }
            lo = 0x80;
            hi = 0xBF;
        }
        return need;
    }

    private static String decode(byte[] p, int i, int len) {
        int c = p[i] & 255;
        if (len == 2) c = (c & 31) << 6 | (p[i + 1] & 63);
        else if (len == 3) c = (c & 15) << 12 | (p[i + 1] & 63) << 6 | (p[i + 2] & 63);
        else if (len == 4) c = (c & 7) << 18 | (p[i + 1] & 63) << 12 | (p[i + 2] & 63) << 6 | (p[i + 3] & 63);
        if (c < 0x10000) return String.valueOf((char) c);
        c -= 0x10000;
        return new StringBuffer().append((char) (0xD800 + (c >> 10))).append((char) (0xDC00 + (c & 0x3ff))).toString();
    }
}

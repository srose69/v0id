package v0text;

/**
 * A byte-level BPE tokenizer read from tokenizer.bin (see dynamik/tokbin.py), the chat prompt format and the decoder. Written
 * for CLDC 1.1 (Java ME): arrays only, no collections, no generics, no regular expressions, and it behaves like
 * text/c/v0id_text.c, text/go and the Python training code.
 */
public final class Tokenizer {
    // BEGIN GENERATED specials (text/gen_specials.py from training/chatml.py, do not edit)
    public static final int ENDOFTEXT = 0;
    public static final int IM_START = 1;
    public static final int IM_END = 2;
    public static final int OBJECT_REF_START = 3;
    public static final int OBJECT_REF_END = 4;
    public static final int BOX_START = 5;
    public static final int BOX_END = 6;
    public static final int QUAD_START = 7;
    public static final int QUAD_END = 8;
    public static final int VISION_START = 9;
    public static final int VISION_END = 10;
    public static final int VISION_PAD = 11;
    public static final int IMAGE_PAD = 12;
    public static final int VIDEO_PAD = 13;
    public static final int TOOL_CALL = 14;
    public static final int END_TOOL_CALL = 15;
    public static final int FIM_PREFIX = 16;
    public static final int FIM_MIDDLE = 17;
    public static final int FIM_SUFFIX = 18;
    public static final int FIM_PAD = 19;
    public static final int REPO_NAME = 20;
    public static final int FILE_SEP = 21;
    public static final int TOOL_RESPONSE = 22;
    public static final int END_TOOL_RESPONSE = 23;
    public static final int THINK = 24;
    public static final int END_THINK = 25;
    public static final int AUDIO_START = 26;
    public static final int AUDIO_END = 27;
    public static final int TTS_PAD = 28;
    public static final int TTS_TEXT_BOS = 29;
    public static final int TTS_TEXT_EOD = 30;
    public static final int TTS_TEXT_BOS_SINGLE = 31;
    public static final int AUDIO_PAD = 32;
    public static final int SPECIALS = 33, PAD = ENDOFTEXT, EOS = IM_END;
    public static final int ROLE_SYSTEM = 0, ROLE_USER = 1, ROLE_ASSISTANT = 2, ROLE_TOOL = 3;
    public static final int EFFORT_XHIGH = 0, EFFORT_HIGH = 1, EFFORT_LOW = 2, EFFORT_OFF = 3;
    static final String FMT_SYSTEM = "system\nReasoning effort is set to ";
    static final String FMT_ASSISTANT = "assistant\n";
    static final String FMT_TOOL = "tool\n";
    static final String FMT_NEWLINE = "\n";
    static final String FMT_TOOLS_HEAD = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    static final String FMT_TOOLS_MID = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
    static final String FMT_TOOLS_EXAMPLE = "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
    static final String[] EFFORTS = {"xhigh", "high", "low", "off"};
    /** Every special token a model may not emit: all but <|im_end|>, <|endoftext|>, <think>, </think>, <tool_call> and </tool_call>. */
    public static final int[] BANNED = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31, 32};
    // END GENERATED specials

    private final int nVocab;
    private final int[] byteId = new int[256];
    final byte[][] bytes;           // raw bytes of every token (a special token: its spelling), null for a token without any
    private final int[] mergeA, mergeB, mergeC;
    private final int[] slotA, slotB, slotRank;
    private final int slotMask;
    private final int[] letters, numbers; // ranges lo0, hi0, lo1, hi1, ...
    private int maxTokenBytes;

    private static int i32(byte[] d, int o) {
        return (d[o] & 255) << 24 | (d[o + 1] & 255) << 16 | (d[o + 2] & 255) << 8 | (d[o + 3] & 255);
    }

    /** Parses a tokenizer.bin. */
    public Tokenizer(byte[] d) {
        if (d.length < 12 || i32(d, 0) != 0x56305442) throw new IllegalArgumentException("not a tokenizer.bin");
        nVocab = i32(d, 4);
        int nMerges = i32(d, 8);
        int o = 12;
        for (int i = 0; i < 256; i++, o += 4) byteId[i] = i32(d, o);
        bytes = new byte[nVocab][];
        for (int i = 0; i < nVocab; i++) {
            int len = (d[o] & 255) << 8 | (d[o + 1] & 255);
            o += 2;
            if (len != 0xFFFF) {
                bytes[i] = new byte[len];
                System.arraycopy(d, o, bytes[i], 0, len);
                o += len;
                if (len > maxTokenBytes) maxTokenBytes = len;
            }
        }
        mergeA = new int[nMerges];
        mergeB = new int[nMerges];
        mergeC = new int[nMerges];
        int size = 1;
        while (size < nMerges * 2 + 2) size <<= 1;
        slotMask = size - 1;
        slotA = new int[size];
        slotB = new int[size];
        slotRank = new int[size];
        for (int i = 0; i < size; i++) slotRank[i] = -1;
        for (int r = 0; r < nMerges; r++, o += 12) {
            mergeA[r] = i32(d, o);
            mergeB[r] = i32(d, o + 4);
            mergeC[r] = i32(d, o + 8);
            int h = hash(mergeA[r], mergeB[r]) & slotMask;
            while (slotRank[h] >= 0) h = (h + 1) & slotMask;
            slotA[h] = mergeA[r];
            slotB[h] = mergeB[r];
            slotRank[h] = r;
        }
        int nl = i32(d, o);
        o += 4;
        letters = new int[nl * 2];
        for (int i = 0; i < nl * 2; i++, o += 4) letters[i] = i32(d, o);
        int nn = i32(d, o);
        o += 4;
        numbers = new int[nn * 2];
        for (int i = 0; i < nn * 2; i++, o += 4) numbers[i] = i32(d, o);
    }

    public int vocabSize() { return nVocab; }

    public int maxTokenBytes() { return maxTokenBytes; }

    private static int hash(int a, int b) {
        int h = a * 0x9E3779B1 + b * 0x85EBCA6B;
        return (h ^ (h >>> 15)) & 0x7fffffff;
    }

    private int rank(int a, int b) {
        int h = hash(a, b) & slotMask;
        while (slotRank[h] >= 0) {
            if (slotA[h] == a && slotB[h] == b) return slotRank[h];
            h = (h + 1) & slotMask;
        }
        return -1;
    }

    private static boolean inRanges(int[] r, int c) {
        int lo = 0, hi = r.length / 2 - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            if (c < r[mid * 2]) hi = mid - 1;
            else if (c > r[mid * 2 + 1]) lo = mid + 1;
            else return true;
        }
        return false;
    }

    private boolean isLetter(int c) { return c < 128 ? ((c | 32) >= 'a' && (c | 32) <= 'z') : inRanges(letters, c); }

    private boolean isNumber(int c) { return c < 128 ? (c >= '0' && c <= '9') : inRanges(numbers, c); }

    /** White_Space, the class of \s in the pre-tokenizer pattern. */
    static boolean isSpace(int c) {
        return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028
            || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }

    /** The end (in code points) of the pre-token starting at i: 's 't 'm 'd 're 've 'll, ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`, \s+(?!\S), \s+. */
    private int pieceEnd(int[] cp, int n, int i) {
        if (cp[i] == '\'' && i + 1 < n) {
            int c1 = cp[i + 1], c2 = i + 2 < n ? cp[i + 2] : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return i + 2;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return i + 3;
        }
        int j = cp[i] == ' ' ? i + 1 : i;
        int e;
        if (j < n && isLetter(cp[j])) {
            for (e = j; e < n && isLetter(cp[e]); e++) { }
            return e;
        }
        if (j < n && isNumber(cp[j])) {
            for (e = j; e < n && isNumber(cp[e]); e++) { }
            return e;
        }
        if (j < n && !isSpace(cp[j])) {
            for (e = j; e < n && !isSpace(cp[e]) && !isLetter(cp[e]) && !isNumber(cp[e]); e++) { }
            return e;
        }
        for (e = i; e < n && isSpace(cp[e]); e++) { }
        if (e < n && e - i > 1) e--;
        return e;
    }

    /** A growable list of ints. */
    static final class Ints {
        int[] a = new int[64];
        int n;

        void add(int v) {
            if (n == a.length) {
                int[] g = new int[n * 2];
                System.arraycopy(a, 0, g, 0, n);
                a = g;
            }
            a[n++] = v;
        }

        int[] toArray() {
            int[] r = new int[n];
            System.arraycopy(a, 0, r, 0, n);
            return r;
        }
    }

    private void word(byte[] w, int from, int to, Ints out) {
        int m = to - from;
        int[] id = new int[m], next = new int[m], prev = new int[m];
        for (int i = 0; i < m; i++) {
            id[i] = byteId[w[from + i] & 255];
            prev[i] = i - 1;
            next[i] = i + 1;
        }
        next[m - 1] = -1;
        int cap = 3 * m + 4, hn = 0;
        int[] hr = new int[cap], hp = new int[cap], ha = new int[cap], hb = new int[cap];
        for (int i = 0; i + 1 < m; i++) {
            int r = rank(id[i], id[i + 1]);
            if (r >= 0) hn = push(hr, hp, ha, hb, hn, r, i, id[i], id[i + 1]);
        }
        while (hn > 0) {
            int r0 = hr[0], l = hp[0], a = ha[0], b = hb[0];
            hn--;
            if (hn > 0) { // sift the last entry down from the root
                int vr = hr[hn], vp = hp[hn], va = ha[hn], vb = hb[hn], i = 0;
                for (;;) {
                    int lc = 2 * i + 1, rc = lc + 1, s = i, cr = vr, cp = vp;
                    if (lc < hn && (hr[lc] < cr || (hr[lc] == cr && hp[lc] < cp))) { s = lc; cr = hr[lc]; cp = hp[lc]; }
                    if (rc < hn && (hr[rc] < cr || (hr[rc] == cr && hp[rc] < cp))) s = rc;
                    if (s == i) break;
                    hr[i] = hr[s]; hp[i] = hp[s]; ha[i] = ha[s]; hb[i] = hb[s];
                    i = s;
                }
                hr[i] = vr; hp[i] = vp; ha[i] = va; hb[i] = vb;
            }
            int r = next[l];
            if (id[l] != a || r < 0 || id[r] != b) continue; // stale entry
            id[l] = mergeC[r0];
            next[l] = next[r];
            if (next[r] >= 0) prev[next[r]] = l;
            id[r] = -1;
            if (prev[l] >= 0) {
                int pr = rank(id[prev[l]], id[l]);
                if (pr >= 0) hn = push(hr, hp, ha, hb, hn, pr, prev[l], id[prev[l]], id[l]);
            }
            if (next[l] >= 0) {
                int nr = rank(id[l], id[next[l]]);
                if (nr >= 0) hn = push(hr, hp, ha, hb, hn, nr, l, id[l], id[next[l]]);
            }
        }
        for (int i = 0; i >= 0; i = next[i]) {
            out.add(id[i]);
            if (next[i] < 0) break;
        }
    }

    private static int push(int[] hr, int[] hp, int[] ha, int[] hb, int hn, int r, int p, int a, int b) {
        int i = hn;
        while (i > 0) {
            int up = (i - 1) >> 1;
            if (!(r < hr[up] || (r == hr[up] && p < hp[up]))) break;
            hr[i] = hr[up]; hp[i] = hp[up]; ha[i] = ha[up]; hb[i] = hb[up];
            i = up;
        }
        hr[i] = r; hp[i] = p; ha[i] = a; hb[i] = b;
        return hn + 1;
    }

    /** Text -> ids. The spellings of special tokens in the text are ordinary text. */
    public int[] encode(String text) {
        int len = text.length();
        int[] cp = new int[len];
        int[] at = new int[len + 1];
        byte[] u8 = new byte[len * 3 + 4];
        int n = 0, b = 0;
        for (int i = 0; i < len; i++) {
            int c = text.charAt(i);
            if (c >= 0xD800 && c < 0xDC00 && i + 1 < len && text.charAt(i + 1) >= 0xDC00 && text.charAt(i + 1) < 0xE000) {
                c = 0x10000 + ((c - 0xD800) << 10) + (text.charAt(i + 1) - 0xDC00);
                i++;
            } else if (c >= 0xD800 && c < 0xE000) {
                c = 0xFFFD; // a lone surrogate
            }
            cp[n] = c;
            at[n++] = b;
            if (c < 0x80) {
                u8[b++] = (byte) c;
            } else if (c < 0x800) {
                u8[b++] = (byte) (0xC0 | (c >> 6));
                u8[b++] = (byte) (0x80 | (c & 63));
            } else if (c < 0x10000) {
                u8[b++] = (byte) (0xE0 | (c >> 12));
                u8[b++] = (byte) (0x80 | ((c >> 6) & 63));
                u8[b++] = (byte) (0x80 | (c & 63));
            } else {
                u8[b++] = (byte) (0xF0 | (c >> 18));
                u8[b++] = (byte) (0x80 | ((c >> 12) & 63));
                u8[b++] = (byte) (0x80 | ((c >> 6) & 63));
                u8[b++] = (byte) (0x80 | (c & 63));
            }
        }
        at[n] = b;
        Ints out = new Ints();
        for (int i = 0; i < n;) {
            int e = pieceEnd(cp, n, i);
            word(u8, at[i], at[e], out);
            i = e;
        }
        return out.toArray();
    }

    /** ids -> text; a special token is its spelling ("&lt;think&gt;"), invalid byte sequences become U+FFFD. */
    public String decode(int[] ids, int count) {
        Stream st = new Stream();
        StringBuffer sb = new StringBuffer();
        for (int i = 0; i < count; i++) sb.append(st.push(this, ids[i]));
        sb.append(st.flush());
        return sb.toString();
    }

    private static boolean isAsciiSpace(char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == 0x0B;
    }

    /** str.strip(" \t\r\n\f\v"): ASCII whitespace only, the same in every language port. */
    static String strip(String s) {
        int a = 0, b = s.length();
        while (a < b && isAsciiSpace(s.charAt(a))) a++;
        while (b > a && isAsciiSpace(s.charAt(b - 1))) b--;
        return s.substring(a, b);
    }

    private static String cat(String a, String b, String c) {
        return new StringBuffer().append(a).append(b).append(c).toString();
    }

    private static String roleName(int role) {
        return role == ROLE_SYSTEM ? "system" : role == ROLE_USER ? "user" : role == ROLE_ASSISTANT ? "assistant" : "tool";
    }

    private void enc(Ints out, String text) {
        if (text.length() == 0) return;
        int[] ids = encode(text);
        for (int i = 0; i < ids.length; i++) out.add(ids[i]);
    }

    private static int[] slice(int[] a, int from) {
        int[] r = new int[a.length - from];
        System.arraycopy(a, from, r, 0, r.length);
        return r;
    }

    /** One message as ids. reasoning and calls may be null. */
    private int[] turn(int role, String text, String reasoning, String[] calls) {
        Ints out = new Ints();
        out.add(IM_START);
        if (role == ROLE_SYSTEM || role == ROLE_USER) {
            enc(out, cat(roleName(role), "\n", text));
        } else if (role == ROLE_TOOL) {
            enc(out, cat(FMT_TOOL, text, "\n"));
        } else {
            enc(out, FMT_ASSISTANT);
            out.add(THINK);
            enc(out, strip(reasoning == null ? "" : reasoning));
            out.add(END_THINK);
            enc(out, strip(text));
            if (calls != null) {
                for (int i = 0; i < calls.length; i++) {
                    out.add(TOOL_CALL);
                    enc(out, calls[i]);
                    out.add(END_TOOL_CALL);
                }
            }
        }
        out.add(IM_END);
        enc(out, FMT_NEWLINE);
        return out.toArray();
    }

    /**
     * The ids that make the model answer a conversation that ends with a user or tool message (training/chatml.py is the reference): the
     * system turn (the effort and the tools), the newest messages that fit cap tokens, the generation prompt. roles are ROLE_*; reasonings
     * (assistant thinking) and calls (assistant tool calls as finished text bodies) may be null or hold nulls; tools is the text of the tool
     * schemas (one JSON object and a newline each) or null. When the newest message alone is too long its text is cut from the left.
     * Text is plain: it never becomes a control token. Throws IllegalArgumentException when no prompt can be built.
     */
    public int[] chatPrompt(int[] roles, String[] texts, String[] reasonings, String[][] calls, int effort, String tools, int cap) {
        int count = roles.length;
        if (count == 0 || effort < 0 || effort > 3) throw new IllegalArgumentException("conversation");
        for (int i = 0; i < count; i++) {
            if (roles[i] < 0 || roles[i] > 3) throw new IllegalArgumentException("role");
        }
        int lastRole = roles[count - 1];
        if (lastRole != ROLE_USER && lastRole != ROLE_TOOL) throw new IllegalArgumentException("the conversation must end with a user or tool message");
        if (strip(texts[count - 1]).length() == 0) throw new IllegalArgumentException("empty message");
        Ints h = new Ints();
        h.add(IM_START);
        enc(h, cat(FMT_SYSTEM, EFFORTS[effort], "."));
        if (tools != null && tools.length() > 0) {
            enc(h, cat(FMT_TOOLS_HEAD, tools, FMT_TOOLS_MID));
            h.add(TOOL_CALL);
            enc(h, FMT_TOOLS_EXAMPLE);
            h.add(END_TOOL_CALL);
        }
        h.add(IM_END);
        enc(h, FMT_NEWLINE);
        Ints t = new Ints();
        t.add(IM_START);
        enc(t, FMT_ASSISTANT);
        t.add(THINK);
        if (effort == EFFORT_OFF) t.add(END_THINK);
        int budget = cap - h.n - t.n;
        if (budget < 1) throw new IllegalArgumentException("the context cap is too small");
        int[][] turns = new int[count][]; // newest first
        int used = 0;
        for (int m = count - 1; m >= 0; m--) {
            int[] ids = turn(roles[m], texts[m], reasonings == null ? null : reasonings[m], calls == null ? null : calls[m]);
            if (ids.length <= budget) {
                turns[used++] = ids;
                budget -= ids.length;
                continue;
            }
            if (used == 0) { // the newest turn alone is too long: keep the end of its text
                Ints before = new Ints();
                before.add(IM_START);
                enc(before, cat(roleName(roles[m]), "\n", ""));
                Ints after = new Ints();
                if (roles[m] == ROLE_TOOL) enc(after, "\n");
                after.add(IM_END);
                enc(after, FMT_NEWLINE);
                int room = budget - before.n - after.n;
                int[] content = encode(texts[m]);
                content = room <= 0 ? new int[0] : content.length > room ? slice(content, content.length - room) : content;
                boolean original = texts[m].indexOf('�') >= 0;
                while (content.length > 0 && !original && decode(content, content.length).indexOf('�') >= 0) content = slice(content, 1); // ...at a UTF-8 boundary
                if (content.length == 0) throw new IllegalArgumentException("the context cap is too small to fit a character");
                int[] cut = new int[before.n + content.length + after.n];
                System.arraycopy(before.a, 0, cut, 0, before.n);
                System.arraycopy(content, 0, cut, before.n, content.length);
                System.arraycopy(after.a, 0, cut, before.n + content.length, after.n);
                turns[used++] = cut;
            }
            break;
        }
        Ints out = new Ints();
        for (int i = 0; i < h.n; i++) out.add(h.a[i]);
        for (int k = used - 1; k >= 0; k--) {
            for (int i = 0; i < turns[k].length; i++) out.add(turns[k][i]);
        }
        for (int i = 0; i < t.n; i++) out.add(t.a[i]);
        return out.toArray();
    }
}

package v0text;

/**
 * A byte-level BPE tokenizer read from tokenizer.bin (see dynamik/tokbin.py), the chat prompt format and the decoder. Written
 * for CLDC 1.1 (Java ME): arrays only, no collections, no generics, no regular expressions, and it behaves like
 * text/c/v0id_text.c, text/go and the Python training code.
 */
public final class Tokenizer {
    public static final int PAD = 0, UNK = 1, BOS = 2, SEP = 3, EOS = 4, USER = 5, ASSISTANT = 6, SPECIALS = 7;

    private final int nVocab;
    private final int[] byteId = new int[256];
    final byte[][] bytes;           // raw bytes of every token, null for special tokens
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

    /** ids -> text; special tokens are skipped, invalid byte sequences become U+FFFD. */
    public String decode(int[] ids, int count) {
        Stream st = new Stream();
        StringBuffer sb = new StringBuffer();
        for (int i = 0; i < count; i++) sb.append(st.push(this, ids[i]));
        sb.append(st.flush());
        return sb.toString();
    }

    private static boolean blank(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!(isSpace(c) || (c >= 0x1C && c <= 0x1F))) return false;
        }
        return true;
    }

    /**
     * BOS (ROLE text SEP)* ASSISTANT for a conversation that ends with a user message; the newest messages are kept when
     * maxContext tokens are not enough. assistant[i] says whether message i is the assistant's.
     */
    public int[] chatPrompt(boolean[] assistant, String[] texts, int maxContext) {
        int count = texts.length;
        if (count == 0 || maxContext < 5) throw new IllegalArgumentException("the context cap is too small");
        if (assistant[count - 1]) throw new IllegalArgumentException("the conversation must end with a user message");
        for (int i = 0; i < count; i++) if (blank(texts[i])) throw new IllegalArgumentException("empty message");
        int[][] segments = new int[count][];
        int used = 0, remaining = maxContext - 2, total = 0;
        for (int m = count - 1; m >= 0; m--) {
            int[] content = encode(texts[m]);
            int from = 0, n = content.length;
            if (n + 2 > remaining) {
                if (used > 0) break;
                from = n - (remaining - 2); // the end of a long immediate parent...
                n = remaining - 2;
                boolean original = texts[m].indexOf('�') >= 0;
                while (n > 0 && !original) { // ...starting at a UTF-8 boundary
                    int[] part = new int[n];
                    System.arraycopy(content, from, part, 0, n);
                    if (decode(part, n).indexOf('�') < 0) break;
                    from++;
                    n--;
                }
                if (n <= 0) throw new IllegalArgumentException("the context cap is too small");
            }
            int[] seg = new int[n + 2];
            seg[0] = assistant[m] ? ASSISTANT : USER;
            System.arraycopy(content, from, seg, 1, n);
            seg[n + 1] = SEP;
            segments[used++] = seg;
            remaining -= n + 2;
            total += n + 2;
        }
        int[] prompt = new int[total + 2];
        prompt[0] = BOS;
        int p = 1;
        for (int s = used - 1; s >= 0; s--) {
            System.arraycopy(segments[s], 0, prompt, p, segments[s].length);
            p += segments[s].length;
        }
        prompt[p] = ASSISTANT;
        return prompt;
    }
}

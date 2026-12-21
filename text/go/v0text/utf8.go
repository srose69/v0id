package v0text

// utf8Result is the outcome of looking at the start of a byte string: n > 0 a valid sequence of n bytes;
// n == 0 an invalid one whose maximal invalid prefix is bad bytes long; n < 0 a valid prefix cut off by the end.
type utf8Result struct {
	n   int
	bad int
}

func utf8Step(p []byte) utf8Result {
	b := p[0]
	var need int
	lo, hi := byte(0x80), byte(0xBF)
	switch {
	case b < 0x80:
		return utf8Result{n: 1}
	case b >= 0xC2 && b <= 0xDF:
		need = 2
	case b >= 0xE0 && b <= 0xEF:
		need = 3
		if b == 0xE0 {
			lo = 0xA0
		}
		if b == 0xED {
			hi = 0x9F
		}
	case b >= 0xF0 && b <= 0xF4:
		need = 4
		if b == 0xF0 {
			lo = 0x90
		}
		if b == 0xF4 {
			hi = 0x8F
		}
	default:
		return utf8Result{bad: 1}
	}
	for i := 1; i < need; i++ {
		if i >= len(p) {
			return utf8Result{n: -1, bad: i}
		}
		if p[i] < lo || p[i] > hi {
			return utf8Result{bad: i}
		}
		lo, hi = 0x80, 0xBF
	}
	return utf8Result{n: need}
}

func decodeRune(b []byte) rune {
	switch len(b) {
	case 1:
		return rune(b[0])
	case 2:
		return rune(b[0]&31)<<6 | rune(b[1]&63)
	case 3:
		return rune(b[0]&15)<<12 | rune(b[1]&63)<<6 | rune(b[2]&63)
	}
	return rune(b[0]&7)<<18 | rune(b[1]&63)<<12 | rune(b[2]&63)<<6 | rune(b[3]&63)
}

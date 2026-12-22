package v0text

var replacement = []byte{0xEF, 0xBF, 0xBD}

// Stream is an incremental detokenizer that never emits half a character: invalid sequences become U+FFFD (one per
// maximal invalid prefix, like Rust's from_utf8_lossy and the tokenizers library), an unfinished tail is held back.
type Stream struct {
	pending []byte
}

func (st *Stream) feed(data []byte, out []byte) []byte {
	all := append(st.pending, data...)
	st.pending = nil
	for i := 0; i < len(all); {
		r := utf8Step(all[i:])
		switch {
		case r.n > 0:
			out = append(out, all[i:i+r.n]...)
			i += r.n
		case r.n < 0:
			st.pending = append([]byte(nil), all[i:]...)
			return out
		default:
			out = append(out, replacement...)
			i += r.bad
		}
	}
	return out
}

// Push adds a token and appends the characters that became complete to out.
func (st *Stream) Push(t *Tokenizer, id int32, out []byte) []byte {
	if id < 0 || int(id) >= len(t.bytes) || t.bytes[id] == nil {
		return out
	}
	return st.feed(t.bytes[id], out)
}

// Flush appends U+FFFD for an unfinished tail.
func (st *Stream) Flush(out []byte) []byte {
	if len(st.pending) > 0 {
		out = append(out, replacement...)
		st.pending = nil
	}
	return out
}

// Decode turns ids into UTF-8 text; a special token becomes its spelling ("<think>").
func (t *Tokenizer) Decode(ids []int32) string {
	var st Stream
	var out []byte
	for _, id := range ids {
		out = st.Push(t, id, out)
	}
	return string(st.Flush(out))
}

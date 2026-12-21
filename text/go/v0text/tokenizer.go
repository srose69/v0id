// Package v0text is the text layer of v0id in plain Go: a byte-level BPE tokenizer (a Hugging Face tokenizer.json),
// the chat prompt format, a streaming detokenizer and the sampler. It behaves like text/c/v0id_text.c and like the
// Python training code, and needs nothing but the standard library.
package v0text

import (
	"container/heap"
	"encoding/json"
	"errors"
	"unicode"
)

// The special tokens, always ids 0..6.
const (
	PAD = iota
	UNK
	BOS
	SEP
	EOS
	USER
	ASSISTANT
	Specials
)

// Tokenizer is a loaded tokenizer.json.
type Tokenizer struct {
	vocab        map[string]int32
	bytes        [][]byte // raw bytes of every token, nil for special tokens
	maxTokenByte int
	byteID       [256]int32
	ranks        map[uint64]int32
	merged       []int32
}

type tokenizerFile struct {
	AddedTokens []struct {
		ID      int  `json:"id"`
		Special bool `json:"special"`
	} `json:"added_tokens"`
	Model struct {
		Vocab  map[string]int  `json:"vocab"`
		Merges json.RawMessage `json:"merges"`
	} `json:"model"`
}

// byteTables is the GPT-2 byte <-> printable code point mapping.
func byteTables() (toRune [256]rune, fromRune map[rune]byte) {
	fromRune = make(map[rune]byte, 256)
	n := 0
	for b := 0; b < 256; b++ {
		plain := (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
		if plain {
			toRune[b] = rune(b)
		} else {
			toRune[b] = rune(256 + n)
			n++
		}
		fromRune[toRune[b]] = byte(b)
	}
	return
}

// Load parses a tokenizer.json.
func Load(data []byte) (*Tokenizer, error) {
	var f tokenizerFile
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, err
	}
	if len(f.Model.Vocab) < Specials+256 || len(f.Model.Merges) == 0 {
		return nil, errors.New("v0text: not a byte-level BPE tokenizer.json")
	}
	toRune, fromRune := byteTables()
	t := &Tokenizer{vocab: make(map[string]int32, len(f.Model.Vocab)), ranks: map[uint64]int32{}}
	maxID := 0
	for s, id := range f.Model.Vocab {
		t.vocab[s] = int32(id)
		if id > maxID {
			maxID = id
		}
	}
	t.bytes = make([][]byte, maxID+1)
	for s, id := range f.Model.Vocab {
		raw := make([]byte, 0, len(s))
		plain := true
		for _, r := range s {
			b, ok := fromRune[r]
			if !ok {
				plain = false
				break
			}
			raw = append(raw, b)
		}
		if plain && id >= Specials {
			t.bytes[id] = raw
			if len(raw) > t.maxTokenByte {
				t.maxTokenByte = len(raw)
			}
		}
	}
	for _, a := range f.AddedTokens {
		if a.Special && a.ID < len(t.bytes) {
			t.bytes[a.ID] = nil
		}
	}
	for b := 0; b < 256; b++ {
		id, ok := t.vocab[string(toRune[b])]
		if !ok {
			return nil, errors.New("v0text: the vocabulary lacks a byte")
		}
		t.byteID[b] = id
	}
	var pairs [][2]string
	var asPairs [][]string
	if err := json.Unmarshal(f.Model.Merges, &asPairs); err == nil {
		for _, p := range asPairs {
			if len(p) == 2 {
				pairs = append(pairs, [2]string{p[0], p[1]})
			}
		}
	} else {
		var asStrings []string
		if err := json.Unmarshal(f.Model.Merges, &asStrings); err != nil {
			return nil, errors.New("v0text: unreadable merges")
		}
		for _, s := range asStrings {
			for i := 0; i < len(s); i++ {
				if s[i] == ' ' {
					pairs = append(pairs, [2]string{s[:i], s[i+1:]})
					break
				}
			}
		}
	}
	for _, p := range pairs {
		a, okA := t.vocab[p[0]]
		b, okB := t.vocab[p[1]]
		m, okM := t.vocab[p[0]+p[1]]
		if !okA || !okB || !okM {
			continue
		}
		key := uint64(uint32(a))<<32 | uint64(uint32(b))
		if _, dup := t.ranks[key]; dup {
			continue
		}
		t.ranks[key] = int32(len(t.merged))
		t.merged = append(t.merged, m)
	}
	return t, nil
}

// VocabSize is the number of ids.
func (t *Tokenizer) VocabSize() int { return len(t.bytes) }

// MaxTokenBytes is the longest token in bytes.
func (t *Tokenizer) MaxTokenBytes() int { return t.maxTokenByte }

func isSpace(r rune) bool { return unicode.Is(unicode.White_Space, r) }

// pretokenize splits like the GPT-2 pattern  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// and returns the end offset (in runes) of the piece starting at i.
func pieceEnd(cp []rune, i int) int {
	n := len(cp)
	if cp[i] == '\'' && i+1 < n {
		c1 := cp[i+1]
		var c2 rune
		if i+2 < n {
			c2 = cp[i+2]
		}
		switch {
		case c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd':
			return i + 2
		case (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'):
			return i + 3
		}
	}
	j := i
	if cp[i] == ' ' {
		j = i + 1
	}
	e := j
	switch {
	case j < n && unicode.IsLetter(cp[j]):
		for e < n && unicode.IsLetter(cp[e]) {
			e++
		}
		return e
	case j < n && unicode.IsNumber(cp[j]):
		for e < n && unicode.IsNumber(cp[e]) {
			e++
		}
		return e
	case j < n && !isSpace(cp[j]):
		for e < n && !isSpace(cp[e]) && !unicode.IsLetter(cp[e]) && !unicode.IsNumber(cp[e]) {
			e++
		}
		return e
	}
	e = i
	for e < n && isSpace(cp[e]) {
		e++
	}
	if e < n && e-i > 1 {
		e--
	}
	return e
}

type item struct {
	rank, pos, a, b int32
}

type pq []item

func (h pq) Len() int { return len(h) }
func (h pq) Less(i, j int) bool {
	return h[i].rank < h[j].rank || (h[i].rank == h[j].rank && h[i].pos < h[j].pos)
}
func (h pq) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pq) Push(x any)   { *h = append(*h, x.(item)) }
func (h *pq) Pop() any {
	old := *h
	v := old[len(old)-1]
	*h = old[:len(old)-1]
	return v
}

func (t *Tokenizer) rank(a, b int32) int32 {
	if r, ok := t.ranks[uint64(uint32(a))<<32|uint64(uint32(b))]; ok {
		return r
	}
	return -1
}

func (t *Tokenizer) word(w []byte, out []int32) []int32 {
	m := len(w)
	id := make([]int32, m)
	next := make([]int32, m)
	prev := make([]int32, m)
	for i, b := range w {
		id[i] = t.byteID[b]
		prev[i] = int32(i - 1)
		next[i] = int32(i + 1)
	}
	next[m-1] = -1
	h := &pq{}
	for i := 0; i+1 < m; i++ {
		if r := t.rank(id[i], id[i+1]); r >= 0 {
			*h = append(*h, item{r, int32(i), id[i], id[i+1]})
		}
	}
	heap.Init(h)
	for h.Len() > 0 {
		top := heap.Pop(h).(item)
		l := top.pos
		r := next[l]
		if id[l] != top.a || r < 0 || id[r] != top.b {
			continue
		}
		id[l] = t.merged[top.rank]
		next[l] = next[r]
		if next[r] >= 0 {
			prev[next[r]] = l
		}
		id[r] = -1
		if p := prev[l]; p >= 0 {
			if pr := t.rank(id[p], id[l]); pr >= 0 {
				heap.Push(h, item{pr, p, id[p], id[l]})
			}
		}
		if n := next[l]; n >= 0 {
			if nr := t.rank(id[l], id[n]); nr >= 0 {
				heap.Push(h, item{nr, l, id[l], id[n]})
			}
		}
	}
	for i := int32(0); i >= 0; i = next[i] {
		out = append(out, id[i])
	}
	return out
}

// ErrUTF8 is returned for text that is not valid UTF-8.
var ErrUTF8 = errors.New("v0text: invalid UTF-8")

// Encode turns UTF-8 text into ids. The spellings of special tokens in the text are ordinary text.
func (t *Tokenizer) Encode(text string) ([]int32, error) {
	data := []byte(text)
	cp := make([]rune, 0, len(data))
	at := make([]int, 0, len(data)+1)
	for i := 0; i < len(data); {
		step := utf8Step(data[i:])
		if step.n <= 0 {
			return nil, ErrUTF8
		}
		cp = append(cp, decodeRune(data[i:i+step.n]))
		at = append(at, i)
		i += step.n
	}
	at = append(at, len(data))
	var out []int32
	for i := 0; i < len(cp); {
		e := pieceEnd(cp, i)
		out = t.word(data[at[i]:at[e]], out)
		i = e
	}
	return out, nil
}

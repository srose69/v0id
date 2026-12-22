package v0text

import (
	"encoding/base64"
	"encoding/json"
	"os"
	"strconv"
	"testing"
)

type fixtures struct {
	Tokenizer string
	Encode    [][2]json.RawMessage
	Decode    [][2]json.RawMessage
	Chat      []struct {
		Messages []struct {
			Role      string
			Text      string
			Reasoning *string
			Calls     []string
		}
		Tools  *string
		Effort string
		Cap    int
		Ids    []int32
	}
	Banned []int32
	Rng    []struct {
		Seed string
		Next []string
	}
	Sample []struct {
		Logits      []float32
		Banned      []int32
		Temperature float32
		TopP        float32 `json:"top_p"`
		TopK        int     `json:"top_k"`
		Seed        string
		Draws       []int
	}
}

func load(t *testing.T) (*fixtures, *Tokenizer) {
	path := os.Getenv("V0T_FIXTURES")
	if path == "" {
		t.Skip("V0T_FIXTURES is not set (tests/test_text_ports.py generates the file and runs this test)")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var f fixtures
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	tok, err := Load([]byte(f.Tokenizer))
	if err != nil {
		t.Fatal(err)
	}
	return &f, tok
}

func equal(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestEncode(t *testing.T) {
	f, tok := load(t)
	for _, c := range f.Encode {
		var text string
		var want []int32
		json.Unmarshal(c[0], &text)
		json.Unmarshal(c[1], &want)
		got, err := tok.Encode(text)
		if err != nil || !equal(got, want) {
			t.Fatalf("encode(%q) = %v, want %v (%v)", text, got, want, err)
		}
	}
}

func TestDecodeAndStream(t *testing.T) {
	f, tok := load(t)
	for _, c := range f.Decode {
		var ids []int32
		var b64 string
		json.Unmarshal(c[0], &ids)
		json.Unmarshal(c[1], &b64)
		want, _ := base64.StdEncoding.DecodeString(b64)
		if got := tok.Decode(ids); got != string(want) {
			t.Fatalf("decode(%v) = %q, want %q", ids, got, want)
		}
		var st Stream
		var out []byte
		for _, id := range ids {
			before := len(out)
			out = st.Push(tok, id, out)
			if !validUTF8(out[before:]) {
				t.Fatalf("the stream emitted half a character for %v", ids)
			}
		}
		if string(st.Flush(out)) != string(want) {
			t.Fatalf("stream(%v) differs from decode", ids)
		}
	}
}

func validUTF8(b []byte) bool {
	for i := 0; i < len(b); {
		r := utf8Step(b[i:])
		if r.n <= 0 {
			return false
		}
		i += r.n
	}
	return true
}

func TestChatPrompt(t *testing.T) {
	f, tok := load(t)
	prompts, refusals := 0, 0
	for _, c := range f.Chat {
		var msgs []Message
		for _, m := range c.Messages {
			msg := Message{Role: indexOf(roleNames, m.Role), Text: m.Text, Calls: m.Calls}
			if m.Reasoning != nil {
				msg.Reasoning = *m.Reasoning
			}
			msgs = append(msgs, msg)
		}
		opt := ChatOptions{Effort: indexOf(efforts, c.Effort)}
		if c.Tools != nil {
			opt.Tools = *c.Tools
		}
		got, err := tok.ChatPrompt(msgs, c.Cap, opt)
		if c.Ids == nil {
			refusals++
			if err == nil {
				t.Fatalf("expected an error for %v cap %d, got %v", msgs, c.Cap, got)
			}
			continue
		}
		prompts++
		if err != nil || !equal(got, c.Ids) {
			t.Fatalf("chat %v cap %d effort %s = %v (%v), want %v", msgs, c.Cap, c.Effort, got, err, c.Ids)
		}
	}
	if prompts < 150 || refusals < 10 {
		t.Fatalf("the fixtures hold %d prompts and %d refusals", prompts, refusals)
	}
}

func TestDefaultBanned(t *testing.T) {
	f, _ := load(t)
	if !equal(DefaultBanned, f.Banned) {
		t.Fatalf("DefaultBanned = %v, want %v", DefaultBanned, f.Banned)
	}
}

func indexOf(list []string, s string) int {
	for i, x := range list {
		if x == s {
			return i
		}
	}
	panic("unknown " + s)
}

func TestRng(t *testing.T) {
	f, _ := load(t)
	for _, c := range f.Rng {
		seed, _ := strconv.ParseUint(c.Seed, 10, 64)
		r := NewRng(seed)
		for i, w := range c.Next {
			want, _ := strconv.ParseUint(w, 10, 64)
			if got := r.Next(); got != want {
				t.Fatalf("seed %s output %d = %d, want %d", c.Seed, i, got, want)
			}
		}
	}
}

func TestSampler(t *testing.T) {
	f, _ := load(t)
	for _, c := range f.Sample {
		seed, _ := strconv.ParseUint(c.Seed, 10, 64)
		r := NewRng(seed)
		cfg := Sampling{Temperature: c.Temperature, TopP: c.TopP, TopK: c.TopK}
		for i, want := range c.Draws {
			if got := Sample(c.Logits, c.Banned, cfg, r); got != want {
				t.Fatalf("config %+v draw %d = %d, want %d", cfg, i, got, want)
			}
		}
	}
	if Sample([]float32{1, 2}, []int32{0, 1}, Sampling{Temperature: .8, TopP: .9, TopK: 40}, NewRng(1)) != -1 {
		t.Fatal("everything banned must give -1")
	}
}

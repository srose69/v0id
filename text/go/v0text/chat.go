package v0text

import (
	"bytes"
	"errors"
	"strings"
	"unicode"
)

// Message is one turn of a conversation.
type Message struct {
	Assistant bool   // false: the user
	Text      string // UTF-8, not blank
}

var (
	ErrRole  = errors.New("v0text: the conversation must end with a user message and use two roles")
	ErrEmpty = errors.New("v0text: empty message")
	ErrCap   = errors.New("v0text: the context cap is too small")
)

func blank(s string) bool {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1C && r <= 0x1F) }) == ""
}

// ChatPrompt builds BOS (ROLE text SEP)* ASSISTANT for a conversation that ends with a user message, keeping the
// newest messages when maxContext tokens are not enough.
func (t *Tokenizer) ChatPrompt(messages []Message, maxContext int) ([]int32, error) {
	if len(messages) == 0 || maxContext < 5 {
		return nil, ErrCap
	}
	if messages[len(messages)-1].Assistant {
		return nil, ErrRole
	}
	for _, m := range messages {
		if blank(m.Text) {
			return nil, ErrEmpty
		}
	}
	var segments [][]int32 // newest first
	remaining := maxContext - 2
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		content, err := t.Encode(m.Text)
		if err != nil {
			return nil, err
		}
		if len(content)+2 > remaining {
			if len(segments) > 0 {
				break
			}
			content = content[len(content)-(remaining-2):] // the end of a long immediate parent...
			original := strings.Contains(m.Text, "�")
			for len(content) > 0 { // ...starting at a UTF-8 boundary
				if original || !bytes.Contains([]byte(t.Decode(content)), replacement) {
					break
				}
				content = content[1:]
			}
			if len(content) == 0 {
				return nil, ErrCap
			}
		}
		role := int32(USER)
		if m.Assistant {
			role = ASSISTANT
		}
		seg := append([]int32{role}, content...)
		segments = append(segments, append(seg, SEP))
		remaining -= len(segments[len(segments)-1])
	}
	prompt := []int32{BOS}
	for i := len(segments) - 1; i >= 0; i-- {
		prompt = append(prompt, segments[i]...)
	}
	return append(prompt, ASSISTANT), nil
}

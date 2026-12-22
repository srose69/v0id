package v0text

import (
	"bytes"
	"errors"
	"strings"
)

// Message is one turn of a conversation.
type Message struct {
	Role      int      // RoleSystem, RoleUser, RoleAssistant or RoleTool
	Text      string   // UTF-8
	Reasoning string   // assistant: the thinking
	Calls     []string // assistant: the tool calls as finished text bodies (training/chatml.py format_tool_call)
}

// ChatOptions say what the system turn says.
type ChatOptions struct {
	Effort int    // EffortXhigh, EffortHigh, EffortLow or EffortOff
	Tools  string // the tool schemas, one JSON object and a newline each; "" for none
}

var (
	ErrRole  = errors.New("v0text: the conversation must end with a user or tool message, with known roles and effort")
	ErrEmpty = errors.New("v0text: empty last message")
	ErrCap   = errors.New("v0text: the context cap is too small")
)

var roleNames = []string{"system", "user", "assistant", "tool"}

// ParseEffort turns "xhigh", "high", "low" or "off" into an Effort constant.
func ParseEffort(name string) (int, error) {
	for i, e := range efforts {
		if e == name {
			return i, nil
		}
	}
	return 0, errors.New("v0text: the effort must be xhigh, high, low or off")
}

// strip is str.strip(" \t\r\n\f\v"): ASCII whitespace only, the same in every language port.
func strip(s string) string { return strings.Trim(s, " \t\r\n\f\v") }

func (t *Tokenizer) enc(out []int32, text string) ([]int32, error) {
	if text == "" {
		return out, nil
	}
	ids, err := t.Encode(text)
	if err != nil {
		return nil, err
	}
	return append(out, ids...), nil
}

// turn renders one message as ids.
func (t *Tokenizer) turn(m Message) ([]int32, error) {
	out := []int32{ImStart}
	var err error
	switch m.Role {
	case RoleSystem, RoleUser:
		out, err = t.enc(out, roleNames[m.Role]+"\n"+m.Text)
	case RoleTool:
		out, err = t.enc(out, fmtTool+m.Text+"\n")
	default:
		if out, err = t.enc(out, fmtAssistant); err != nil {
			return nil, err
		}
		out = append(out, Think)
		if out, err = t.enc(out, strip(m.Reasoning)); err != nil {
			return nil, err
		}
		out = append(out, EndThink)
		if out, err = t.enc(out, strip(m.Text)); err != nil {
			return nil, err
		}
		for _, call := range m.Calls {
			out = append(out, ToolCall)
			if out, err = t.enc(out, call); err != nil {
				return nil, err
			}
			out = append(out, EndToolCall)
		}
	}
	if err != nil {
		return nil, err
	}
	return t.enc(append(out, ImEnd), fmtNewline)
}

// ChatPrompt builds the ids that make the model answer a conversation that ends with a user or tool message (training/chatml.py is the
// reference): the system turn (the effort, the tools), the newest messages that fit maxContext tokens, the generation prompt. The
// newest message is cut from the left when it alone is too long. Text is plain: it never becomes a control token.
func (t *Tokenizer) ChatPrompt(messages []Message, maxContext int, opt ChatOptions) ([]int32, error) {
	if len(messages) == 0 || opt.Effort < 0 || opt.Effort >= len(efforts) {
		return nil, ErrRole
	}
	for _, m := range messages {
		if m.Role < RoleSystem || m.Role > RoleTool {
			return nil, ErrRole
		}
	}
	last := messages[len(messages)-1]
	if last.Role != RoleUser && last.Role != RoleTool {
		return nil, ErrRole
	}
	if strip(last.Text) == "" {
		return nil, ErrEmpty
	}
	var err error
	head := []int32{ImStart}
	if head, err = t.enc(head, fmtSystem+efforts[opt.Effort]+"."); err != nil {
		return nil, err
	}
	if opt.Tools != "" {
		if head, err = t.enc(head, fmtToolsHead+opt.Tools+fmtToolsMid); err != nil {
			return nil, err
		}
		head = append(head, ToolCall)
		if head, err = t.enc(head, fmtToolsExample); err != nil {
			return nil, err
		}
		head = append(head, EndToolCall)
	}
	if head, err = t.enc(append(head, ImEnd), fmtNewline); err != nil {
		return nil, err
	}
	tail := []int32{ImStart}
	if tail, err = t.enc(tail, fmtAssistant); err != nil {
		return nil, err
	}
	tail = append(tail, Think)
	if opt.Effort == EffortOff {
		tail = append(tail, EndThink)
	}
	budget := maxContext - len(head) - len(tail)
	if budget < 1 {
		return nil, ErrCap
	}
	var turns [][]int32 // newest first
	for i := len(messages) - 1; i >= 0; i-- {
		ids, err := t.turn(messages[i])
		if err != nil {
			return nil, err
		}
		if len(ids) <= budget {
			turns = append(turns, ids)
			budget -= len(ids)
			continue
		}
		if len(turns) == 0 { // the newest turn alone is too long: keep the end of its text
			m := messages[i]
			before, err := t.enc([]int32{ImStart}, roleNames[m.Role]+"\n")
			if err != nil {
				return nil, err
			}
			var after []int32
			if m.Role == RoleTool {
				if after, err = t.enc(after, "\n"); err != nil {
					return nil, err
				}
			}
			if after, err = t.enc(append(after, ImEnd), fmtNewline); err != nil {
				return nil, err
			}
			content, err := t.Encode(m.Text)
			if err != nil {
				return nil, err
			}
			room := budget - len(before) - len(after)
			if room <= 0 {
				content = nil
			} else if len(content) > room {
				content = content[len(content)-room:]
			}
			original := strings.Contains(m.Text, "�")
			for len(content) > 0 && !original && bytes.Contains([]byte(t.Decode(content)), replacement) { // ...starting at a UTF-8 boundary
				content = content[1:]
			}
			if len(content) == 0 {
				return nil, ErrCap
			}
			turns = append(turns, append(append(before, content...), after...))
		}
		break
	}
	out := head
	for k := len(turns) - 1; k >= 0; k-- {
		out = append(out, turns[k]...)
	}
	return append(out, tail...), nil
}

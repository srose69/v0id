package v0text

import "errors"

// Forward is one call of a model's forward pass: ids at positions pos0.., optionally the next-token logits. It is
// the signature of (*v0id.Model).Forward, so any generated model plugs in.
type Forward func(ids []int32, pos0 int, wantLogits bool, logits []float32) error

// Generate continues the prompt with the model until <eos>, maxNew tokens or the end of the context, calling onText
// with every piece of text that became complete. The KV cache of the model must be empty (or hold exactly the
// prompt's prefix; positions start at 0). It returns the generated ids and why it stopped: "eos", "max_new_tokens"
// or "context".
func Generate(tok *Tokenizer, forward Forward, vocab, contextLen, chunk int, prompt []int32, maxNew int, cfg Sampling, rng *Rng, onText func(string)) ([]int32, string, error) {
	if len(prompt) == 0 || len(prompt) >= contextLen {
		return nil, "", errors.New("v0text: the prompt does not fit the context")
	}
	logits := make([]float32, vocab)
	for i := 0; i < len(prompt); i += chunk {
		end := i + chunk
		if end > len(prompt) {
			end = len(prompt)
		}
		if err := forward(prompt[i:end], i, end == len(prompt), logits); err != nil {
			return nil, "", err
		}
	}
	var st Stream
	var text []byte
	var generated []int32
	pos := len(prompt)
	reason := "max_new_tokens"
	for step := 0; step < maxNew; step++ {
		id := Sample(logits, DefaultBanned, cfg, rng)
		if id < 0 {
			return generated, "", errors.New("v0text: no token can be sampled (non-finite logits)")
		}
		if id == ImEnd || id == Endoftext {
			reason = "eos"
			break
		}
		generated = append(generated, int32(id))
		text = st.Push(tok, int32(id), text[:0])
		if len(text) > 0 && onText != nil {
			onText(string(text))
		}
		if step+1 == maxNew {
			break
		}
		if pos >= contextLen {
			reason = "context"
			break
		}
		if err := forward([]int32{int32(id)}, pos, true, logits); err != nil {
			return generated, "", err
		}
		pos++
	}
	if tail := st.Flush(nil); len(tail) > 0 && onText != nil {
		onText(string(tail))
	}
	return generated, reason, nil
}

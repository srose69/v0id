package v0text

import (
	"math"
	"sort"
)

// Rng is xoshiro256** seeded through splitmix64: the same stream in every language port of the text layer.
type Rng struct{ s [4]uint64 }

// NewRng seeds a generator.
func NewRng(seed uint64) *Rng {
	r := &Rng{}
	for i := range r.s {
		seed += 0x9E3779B97F4A7C15
		z := seed
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		r.s[i] = z ^ (z >> 31)
	}
	return r
}

func rotl(x uint64, k uint) uint64 { return x<<k | x>>(64-k) }

// Next is the next 64 random bits.
func (r *Rng) Next() uint64 {
	result := rotl(r.s[1]*5, 7) * 9
	t := r.s[1] << 17
	r.s[2] ^= r.s[0]
	r.s[3] ^= r.s[1]
	r.s[1] ^= r.s[2]
	r.s[0] ^= r.s[3]
	r.s[2] ^= t
	r.s[3] = rotl(r.s[3], 45)
	return result
}

// Uniform is a number in [0, 1) with 53 random bits.
func (r *Rng) Uniform() float64 { return float64(r.Next()>>11) * (1.0 / 9007199254740992.0) }

// Sampling are the parameters of Sample.
type Sampling struct {
	Temperature float32 // 0 = greedy
	TopP        float32 // keep the smallest head of the distribution whose mass reaches TopP
	TopK        int     // 0 = no limit
}

// DefaultBanned is every special token but <eos>: ids a chat model must never emit.
var DefaultBanned = []int32{PAD, UNK, BOS, SEP, USER, ASSISTANT}

type cand struct {
	v float32
	i int32
}

// Sample picks the next token from the logits: banned ids are excluded, then temperature, top-k, top-p and a draw.
// Ties are ordered by id. It returns -1 if nothing can be chosen (everything banned, or a non-finite logit).
func Sample(logits []float32, banned []int32, cfg Sampling, rng *Rng) int {
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return -1
		}
	}
	skip := make([]bool, len(logits))
	for _, b := range banned {
		if b >= 0 && int(b) < len(skip) {
			skip[b] = true
		}
	}
	inv := float32(1)
	if cfg.Temperature > 0 {
		inv = 1 / cfg.Temperature
	}
	limit := len(logits)
	if cfg.TopK > 0 {
		limit = cfg.TopK
	}
	if cfg.Temperature <= 0 {
		limit = 1
	}
	// the best `limit` candidates, highest first, the lower id first among equals
	var c []cand
	small := limit <= 128
	for i, v := range logits {
		if skip[i] {
			continue
		}
		if cfg.Temperature > 0 {
			v *= inv
		}
		if !small {
			c = append(c, cand{v, int32(i)})
			continue
		}
		if len(c) == limit && !(v > c[len(c)-1].v) {
			continue
		}
		if len(c) < limit {
			c = append(c, cand{})
		}
		j := len(c) - 1
		for j > 0 && v > c[j-1].v {
			c[j] = c[j-1]
			j--
		}
		c[j] = cand{v, int32(i)}
	}
	if len(c) == 0 {
		return -1
	}
	if !small {
		sort.SliceStable(c, func(a, b int) bool { return c[a].v > c[b].v })
		if len(c) > limit {
			c = c[:limit]
		}
	}
	if cfg.Temperature <= 0 || len(c) == 1 {
		return int(c[0].i)
	}
	top := float64(c[0].v)
	prob := make([]float64, len(c))
	var sum float64
	for j := range c {
		prob[j] = math.Exp(float64(c[j].v) - top)
		sum += prob[j]
	}
	var cum, kept float64
	keep := 0
	for j := range c {
		prob[j] /= sum
		if j > 0 && !(cum < float64(cfg.TopP)) {
			break
		}
		cum += prob[j]
		kept = cum
		keep = j + 1
	}
	u := rng.Uniform() * kept
	var acc float64
	pick := int(c[keep-1].i)
	for j := 0; j < keep; j++ {
		acc += prob[j]
		if acc > u {
			pick = int(c[j].i)
			break
		}
	}
	return pick
}

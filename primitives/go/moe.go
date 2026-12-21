package v0id

// SwiMGLU (1-bit masks) and the routed / dense FFN stages.

// laneMask[b][i] is 1 when bit i of b is set.
var laneMask = func() (t [256][8]float32) {
	for b := 0; b < 256; b++ {
		for i := 0; i < 8; i++ {
			if b>>uint(i)&1 == 1 {
				t[b][i] = 1
			}
		}
	}
	return
}()

// swimgluRow is the hidden value of one row j of one SwiMGLU for one token:
// sum_m silu(g_m) (full - g_m), full = W[j].x, g_m = (W[j] * M_m).x; w is the decoded row, mb its four masks
// ([mask][K/8] bytes, 8 weights per byte).
func swimgluRow(w, x []float32, mb []byte) float32 {
	K := len(w)
	kb := K / 8
	x = x[:K]
	m0, m1, m2, m3 := mb[:kb], mb[kb:2*kb], mb[2*kb:3*kb], mb[3*kb:4*kb]
	var full, g0, g1, g2, g3 float32
	for c := 0; c < kb; c++ {
		ww := w[c*8 : c*8+8 : c*8+8]
		xx := x[c*8 : c*8+8 : c*8+8]
		var p [8]float32
		for i := 0; i < 8; i++ {
			p[i] = ww[i] * xx[i]
			full += p[i]
		}
		l0, l1, l2, l3 := &laneMask[m0[c]], &laneMask[m1[c]], &laneMask[m2[c]], &laneMask[m3[c]]
		for i := 0; i < 8; i++ {
			g0 += p[i] * l0[i]
			g1 += p[i] * l1[i]
			g2 += p[i] * l2[i]
			g3 += p[i] * l3[i]
		}
	}
	return silu(g0)*(full-g0) + silu(g1)*(full-g1) + silu(g2)*(full-g2) + silu(g3)*(full-g3)
}

// Experts are the routed experts of a layer followed by the shared one: gate-up matrix, down matrix, mask bits.
type Experts struct {
	W    []Mat
	Down []Mat
	Bits [][]byte
}

// FfnLists holds, per expert, the token rows it handles and their weights.
type FfnLists struct {
	Cnt   []int
	Rows  [][]uint16
	Wts   [][]float32
	Pick  [][]uint8
	s     []float32
	sel   []float32
	taken []bool
}

// NewFfnLists allocates the routing state of a layer with ne experts (routed + shared) and top-k routing.
func NewFfnLists(ne, topk int) *FfnLists {
	l := &FfnLists{Cnt: make([]int, ne), Rows: make([][]uint16, ne), Wts: make([][]float32, ne), Pick: make([][]uint8, KMaxT),
		s: make([]float32, ne), sel: make([]float32, ne), taken: make([]bool, ne)}
	for e := range l.Rows {
		l.Rows[e] = make([]uint16, KMaxT)
		l.Wts[e] = make([]float32, KMaxT)
	}
	k := topk
	if k < 1 {
		k = 1
	}
	for t := range l.Pick {
		l.Pick[t] = make([]uint8, k)
	}
	return l
}

// ffnRoute routes the tokens (E routed experts, topk each) and appends the shared expert (index E) if shared.
// E == 0 is a dense FFN: one expert, all tokens, weight 1.
func ffnRoute(D, E, topk int, shared bool, ne int, router *Mat, bias, h []float32, T int, scratch []float32, L *FfnLists, par *Par) {
	for e := 0; e < ne; e++ {
		L.Cnt[e] = 0
	}
	if E > 0 {
		gemmRows(router, D, 0, E, h, D, T, scratch, E, nil, 0, par.buf)
		s, sel, taken := L.s[:E], L.sel[:E], L.taken[:E]
		for t := 0; t < T; t++ {
			var total float32
			for e := 0; e < E; e++ {
				s[e] = sigmoid(scratch[t*E+e])
				sel[e] = s[e] + bias[e]
				taken[e] = false
			}
			for k := 0; k < topk; k++ {
				best := E
				for e := 0; e < E; e++ {
					if !taken[e] && (best == E || sel[e] > sel[best]) {
						best = e
					}
				}
				taken[best] = true
				L.Pick[t][k] = uint8(best)
				total += s[best]
			}
			if total < 1e-9 {
				total = 1e-9
			}
			for k := 0; k < topk; k++ {
				e := int(L.Pick[t][k])
				L.Rows[e][L.Cnt[e]] = uint16(t)
				L.Wts[e][L.Cnt[e]] = s[e] / total
				L.Cnt[e]++
			}
		}
	}
	if E == 0 || shared {
		for t := 0; t < T; t++ {
			L.Rows[ne-1][t] = uint16(t)
			L.Wts[ne-1][t] = 1
		}
		L.Cnt[ne-1] = T
	}
}

// ffnExperts: stage 1 computes the hidden rows of every used expert, stage 2 the down projections and the weighted
// sum into out[T][D]. hidden is shared scratch [ne][KMaxT][H].
func ffnExperts(par *Par, D, H, ne int, X *Experts, L *FfnLists, h []float32, T int, hidden, out []float32) {
	JB := H / 8
	first := make([]int, ne)
	items := 0
	for e := 0; e < ne; e++ {
		first[e] = items
		if L.Cnt[e] > 0 {
			items += JB
		}
	}
	par.pfor(items, 1, func(it int) {
		e := 0
		for e+1 < ne && !(L.Cnt[e] > 0 && it >= first[e] && it < first[e]+JB) {
			e++
		}
		jb := it - first[e]
		cnt := L.Cnt[e]
		for r := 0; r < 8; r++ {
			j := jb*8 + r
			w := X.W[e].row(j, D, par.buf)
			mb := X.Bits[e][j*4*(D/8) : (j+1)*4*(D/8)]
			for i := 0; i < cnt; i++ {
				row := int(L.Rows[e][i])
				hidden[(e*KMaxT+i)*H+j] = swimgluRow(w, h[row*D:row*D+D], mb)
			}
		}
	})
	par.pfor(D/8, 1, func(db int) {
		var acc [KMaxT][8]float32
		var yb [KMaxT * 8]float32
		for e := 0; e < ne; e++ {
			cnt := L.Cnt[e]
			if cnt == 0 {
				continue
			}
			gemmRows(&X.Down[e], H, db*8, db*8+8, hidden[e*KMaxT*H:], H, cnt, yb[:], 8, nil, db*8, par.buf)
			for i := 0; i < cnt; i++ {
				row := int(L.Rows[e][i])
				wt := L.Wts[e][i]
				for r := 0; r < 8; r++ {
					acc[row][r] += wt * yb[i*8+r]
				}
			}
		}
		for t := 0; t < T; t++ {
			copy(out[t*D+db*8:t*D+db*8+8], acc[t][:])
		}
	})
}

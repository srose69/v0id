package v0id

// RoPE, softmax attention of one head, and the three parallel stages of an attention layer (projections,
// K/V cache write, attention over every window with the timescale gate).

func ropePairs(HD int, v, cs, sn []float32) {
	for i := 0; i < HD/2; i++ {
		a, b := v[2*i], v[2*i+1]
		v[2*i] = a*cs[i] - b*sn[i]
		v[2*i+1] = a*sn[i] + b*cs[i]
	}
}

// attend is the softmax attention of one query head over keys [start, end) of one kv head; out[HD] is overwritten.
func attend(HD int, q, kc, vc []float32, start, end int, scores, out []float32) {
	n := end - start
	out = out[:HD]
	if n <= 0 { // no visible key: the attention contributes zero
		for i := range out {
			out[i] = 0
		}
		return
	}
	q = q[:HD]
	top := float32(-1e30)
	for p := 0; p < n; p++ {
		s := dot(kc[(start+p)*HD:(start+p+1)*HD], q)
		scores[p] = s
		if s > top {
			top = s
		}
	}
	var sum float32
	for p := 0; p < n; p++ {
		e := expf(scores[p] - top)
		scores[p] = e
		sum += e
	}
	inv := 1 / sum
	for i := range out {
		out[i] = 0
	}
	for p := 0; p < n; p++ {
		w := scores[p] * inv
		vp := vc[(start+p)*HD : (start+p+1)*HD]
		for i, v := range vp {
			out[i] += w * v
		}
	}
}

// attnProject is stage 1: q (rows r0.. of h), and k, v for all rows when this layer owns K/V.
func attnProject(par *Par, D, H, KVH, HD int, owns bool, wq, wk, wv *Mat, h []float32, r0, Tc int, q, k, v []float32) {
	QB := H * HD / 8
	KB := KVH * HD / 8
	items := QB
	if owns {
		items += 2 * KB
	}
	par.pfor(items, 1, func(it int) {
		switch {
		case it < QB:
			gemmRows(wq, D, it*8, it*8+8, h[r0*D:], D, Tc-r0, q, H*HD, nil, 0, par.buf)
		case it < QB+KB:
			gemmRows(wk, D, (it-QB)*8, (it-QB)*8+8, h, D, Tc, k, KVH*HD, nil, 0, par.buf)
		default:
			gemmRows(wv, D, (it-QB-KB)*8, (it-QB-KB)*8+8, h, D, Tc, v, KVH*HD, nil, 0, par.buf)
		}
	})
}

// attnCache is stage 2: rotate k and store k, v into the cache slots of positions p0 + t*pstep.
func attnCache(par *Par, KVH, HD, KEV, KOFF int, k, v, kc, vc, cs, sn []float32, p0, pstep, capSlots, Tc int) {
	par.pfor(Tc*KVH, 1, func(it int) {
		t, g := it/KVH, it%KVH
		pos := p0 + t*pstep
		at := (g*capSlots + (pos-KOFF)/KEV) * HD
		dst := kc[at : at+HD]
		copy(dst, k[t*KVH*HD+g*HD:t*KVH*HD+g*HD+HD])
		ropePairs(HD, dst, cs[pos*(HD/2):], sn[pos*(HD/2):])
		copy(vc[at:at+HD], v[t*KVH*HD+g*HD:t*KVH*HD+g*HD+HD])
	})
}

// attnCore is stage 3: attention per (query row, head) over every window, mixed by the gate when there are several.
func attnCore(par *Par, D, H, KVH, HD, KEV, KOFF int, windows []int, scores, q, kc, vc, cs, sn []float32, gw *Mat, gb, h []float32,
	r0, p0, pstep, capSlots, Tq int, att []float32) {
	NW := len(windows)
	scale := 1 / sqrtf(float32(HD))
	par.pfor(Tq*H, 1, func(it int) {
		tq, hh := it/H, it%H
		t := r0 + tq
		qpos := p0 + t*pstep
		g := hh / (H / KVH)
		qv := par.qv[:HD]
		copy(qv, q[(tq*H+hh)*HD:(tq*H+hh)*HD+HD])
		ropePairs(HD, qv, cs[qpos*(HD/2):], sn[qpos*(HD/2):])
		for d := range qv {
			qv[d] *= scale
		}
		kbase := kc[g*capSlots*HD:]
		vbase := vc[g*capSlots*HD:]
		ow := par.ow[:NW*HD]
		ke := 0 // cached slots at or before qpos
		if qpos >= KOFF {
			ke = (qpos-KOFF)/KEV + 1
		}
		for wi, win := range windows {
			low := 0
			if qpos+1 > win {
				low = qpos + 1 - win
			}
			ks := 0
			if low > KOFF {
				ks = (low - KOFF + KEV - 1) / KEV
			}
			attend(HD, qv, kbase, vbase, ks, maxInt(ks, ke), scores, ow[wi*HD:(wi+1)*HD])
		}
		dst := att[(tq*H+hh)*HD : (tq*H+hh)*HD+HD]
		if NW == 1 {
			copy(dst, ow[:HD])
			return
		}
		var gl [16]float32
		top := float32(-1e30)
		ht := h[t*D : (t+1)*D]
		for wi := 0; wi < NW; wi++ {
			acc := gb[hh*NW+wi] + dot(gw.W[(hh*NW+wi)*D:(hh*NW+wi+1)*D], ht)
			gl[wi] = acc
			if acc > top {
				top = acc
			}
		}
		var sum float32
		for wi := 0; wi < NW; wi++ {
			gl[wi] = expf(gl[wi] - top)
			sum += gl[wi]
		}
		for d := range dst {
			var acc float32
			for wi := 0; wi < NW; wi++ {
				acc += gl[wi] / sum * ow[wi*HD+d]
			}
			dst[d] = acc
		}
	})
}

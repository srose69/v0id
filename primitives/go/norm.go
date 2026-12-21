package v0id

// RMSNorm, manifold hyper-connections (mHC) and the plain / gated residual updates.

func rmsnormRows(D int, x, w []float32, T int, eps float32, out []float32) {
	for t := 0; t < T; t++ {
		xp := x[t*D : (t+1)*D]
		var s float32
		for _, v := range xp {
			s += v * v
		}
		r := 1 / sqrtf(s/float32(D)+eps)
		o := out[t*D : (t+1)*D]
		w := w[:D]
		for j, v := range xp {
			o[j] = v * r * w[j]
		}
	}
}

// MhcW are the weights that produce the stream maps of one sublayer.
type MhcW struct {
	W     Mat
	Alpha []float32
	Bias  []float32
}

const maxStreams = 16

// mhcMaps writes pre/post [T][S] and res [T][S][S] from the RMS-normalized flattened state.
func mhcMaps(S, D, iters int, m *MhcW, x []float32, T int, eps float32, scratch, pre, post, res []float32, par *Par) {
	if S > maxStreams {
		panic("too many mHC streams")
	}
	N := S * (S + 2)
	SD := S * D
	normed := scratch[:T*SD]
	dyn := scratch[T*SD : T*SD+T*N]
	for t := 0; t < T; t++ {
		xp := x[t*SD : (t+1)*SD]
		var s float32
		for _, v := range xp {
			s += v * v
		}
		r := 1 / sqrtf(s/float32(SD)+eps)
		o := normed[t*SD : (t+1)*SD]
		for j, v := range xp {
			o[j] = v * r
		}
	}
	gemmRows(&m.W, SD, 0, N, normed, SD, T, dyn, N, nil, 0, par.buf)
	const seps = float32(1e-6)
	var a [maxStreams][maxStreams]float32
	for t := 0; t < T; t++ {
		d := dyn[t*N : (t+1)*N]
		for s := 0; s < S; s++ {
			pre[t*S+s] = sigmoid(m.Alpha[0]*d[s] + m.Bias[s])
			post[t*S+s] = 2 * sigmoid(m.Alpha[1]*d[S+s]+m.Bias[S+s])
		}
		for i := 0; i < S; i++ {
			top := float32(-1e30)
			for j := 0; j < S; j++ {
				a[i][j] = m.Alpha[2]*d[2*S+i*S+j] + m.Bias[2*S+i*S+j]
				if a[i][j] > top {
					top = a[i][j]
				}
			}
			var tot float32
			for j := 0; j < S; j++ {
				a[i][j] = expf(a[i][j] - top)
				tot += a[i][j]
			}
			for j := 0; j < S; j++ {
				a[i][j] = a[i][j]/tot + seps
			}
		}
		for it := 0; it < iters; it++ {
			if it > 0 {
				for i := 0; i < S; i++ {
					var tot float32
					for j := 0; j < S; j++ {
						tot += a[i][j]
					}
					for j := 0; j < S; j++ {
						a[i][j] /= tot + seps
					}
				}
			}
			for j := 0; j < S; j++ {
				var tot float32
				for i := 0; i < S; i++ {
					tot += a[i][j]
				}
				for i := 0; i < S; i++ {
					a[i][j] /= tot + seps
				}
			}
		}
		for i := 0; i < S; i++ {
			for j := 0; j < S; j++ {
				res[(t*S+i)*S+j] = a[i][j]
			}
		}
	}
}

func mhcMix(S, D int, pre, x []float32, T int, out []float32) {
	for t := 0; t < T; t++ {
		o := out[t*D : (t+1)*D]
		for j := range o {
			o[j] = 0
		}
		for s := 0; s < S; s++ {
			p := pre[t*S+s]
			xs := x[(t*S+s)*D : (t*S+s+1)*D]
			for j, v := range xs {
				o[j] += p * v
			}
		}
	}
}

// mhcMerge: out[t][o] = sum_i res[t][i][o] x[t][i] + post[t][o] branch[t]; out must not alias x.
func mhcMerge(S, D int, x, res, post, branch []float32, T int, out []float32) {
	for t := 0; t < T; t++ {
		br := branch[t*D : (t+1)*D]
		for o := 0; o < S; o++ {
			dst := out[(t*S+o)*D : (t*S+o+1)*D]
			po := post[t*S+o]
			for j, v := range br {
				dst[j] = po * v
			}
			for i := 0; i < S; i++ {
				r := res[(t*S+i)*S+o]
				xs := x[(t*S+i)*D : (t*S+i+1)*D]
				for j, v := range xs {
					dst[j] += r * v
				}
			}
		}
	}
}

func plainMerge(D int, x, branch []float32, T int, out []float32) {
	n := T * D
	x, branch, out = x[:n], branch[:n], out[:n]
	for i := range out {
		out[i] = x[i] + branch[i]
	}
}

// gateMerge is the GTrXL output gate: x + sigmoid(W x + b) * branch.
func gateMerge(D int, gate *Mat, bias, x, branch []float32, T int, scratch, out []float32, par *Par) {
	gemmRows(gate, D, 0, D, x, D, T, scratch, D, bias, 0, par.buf)
	n := T * D
	for i := 0; i < n; i++ {
		out[i] = x[i] + sigmoid(scratch[i])*branch[i]
	}
}

func addInto(x, y []float32, n int) {
	x, y = x[:n], y[:n]
	for i := range x {
		x[i] += y[i]
	}
}

package v0id

// Read-out, final norm and the ALBERT head vector.

// headVector: last row: mHC read-out (or the single stream), final RMSNorm, dense, GELU, LayerNorm -> y[E].
func headVector(S, D, E int, mhc bool, hcW *Mat, hcA, hcB, finalNorm []float32, dense *Mat, denseB, lnW, lnB []float32, eps float32,
	x, tmpNx, tmpH, tmpHn, y []float32, par *Par) {
	if mhc {
		var ss float32
		for _, v := range x[:S*D] {
			ss += v * v
		}
		r := 1 / sqrtf(ss/float32(S*D)+eps)
		for j := 0; j < S*D; j++ {
			tmpNx[j] = x[j] * r
		}
		var lg [maxStreams]float32
		gemmRows(hcW, S*D, 0, S, tmpNx, S*D, 1, lg[:], S, nil, 0, par.buf)
		for j := 0; j < D; j++ {
			tmpH[j] = 0
		}
		for s := 0; s < S; s++ {
			g := sigmoid(hcA[0]*lg[s] + hcB[s])
			for j := 0; j < D; j++ {
				tmpH[j] += g * x[s*D+j]
			}
		}
	} else {
		copy(tmpH[:D], x[:D])
	}
	rmsnormRows(D, tmpH, finalNorm, 1, eps, tmpHn)
	gemmRows(dense, D, 0, E, tmpHn, D, 1, y, E, denseB, 0, par.buf)
	var mean float32
	for j := 0; j < E; j++ {
		y[j] = gelu(y[j])
		mean += y[j]
	}
	mean /= float32(E)
	var variance float32
	for j := 0; j < E; j++ {
		variance += (y[j] - mean) * (y[j] - mean)
	}
	inv := 1 / sqrtf(variance/float32(E)+eps)
	for j := 0; j < E; j++ {
		y[j] = (y[j]-mean)*inv*lnW[j] + lnB[j]
	}
}

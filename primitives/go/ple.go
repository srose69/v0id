package v0id

// Per-layer embeddings: inputs and the gated read after a layer.

// pleInputs: ple_in[t][l] = (rmsnorm(proj * dim^-1/2) * w + lookup * sqrt(PD)) / sqrt(2).
func pleInputs(NPL, PD, D, T int, proj, lookup, w []float32, eps float32, out []float32) {
	dimScale := 1 / sqrtf(float32(D))
	lookScale := sqrtf(float32(PD))
	const invSqrt2 = 0.70710678118654752
	for t := 0; t < T; t++ {
		for l := 0; l < NPL; l++ {
			base := (t*NPL + l) * PD
			pr := proj[base : base+PD]
			var ss float32
			for _, p := range pr {
				v := p * dimScale
				ss += v * v
			}
			r := 1 / sqrtf(ss/float32(PD)+eps)
			for j := 0; j < PD; j++ {
				out[base+j] = (pr[j]*dimScale*r*w[j] + lookup[base+j]*lookScale) * invSqrt2
			}
		}
	}
}

// pleRead: x += RMSNorm(out_proj(gelu(gate(x)) * ple_in)) on every stream row.
func pleRead(par *Par, D, PD, S, NPL int, pg, po *Mat, pn, x []float32, Tc int, pleIn []float32, slot, prow0, pstep int,
	eps float32, shPg, g2, shPo, tmp []float32) {
	pgemm(par, pg, D, PD, x, D, Tc*S, shPg, PD, nil, 8)
	for r := 0; r < Tc*S; r++ {
		pl := pleIn[((prow0+(r/S)*pstep)*NPL+slot)*PD:]
		for j := 0; j < PD; j++ {
			g2[r*PD+j] = gelu(shPg[r*PD+j]) * pl[j]
		}
	}
	pgemm(par, po, PD, D, g2, PD, Tc*S, shPo, D, nil, 8)
	rmsnormRows(D, shPo, pn, Tc*S, eps, tmp)
	addInto(x, tmp, Tc*S*D)
}

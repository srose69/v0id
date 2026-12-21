package v0id

import "math"

// Fmt is the stored format of a weight matrix.
type Fmt uint8

const (
	F32 Fmt = iota
	F16
	Q4
)

// Mat is a [rows][K] row-major matrix in its stored format. Q4 (NVFP4): per row K/2 code bytes (byte b of a
// 16-block holds element b in the low nibble and b+8 in the high one), one scale byte per 16 and a 256-entry
// table Lut[scale byte] = (block scale * amax) / (6 * scale_max).
type Mat struct {
	Fmt    Fmt
	W      []float32
	H      []uint16
	Codes  []byte
	Scales []byte
	Lut    []float32
}

// MatF32, MatF16 and MatQ4 view a matrix of the blob.
func MatF32(b []byte, off, rows, cols int) Mat { return Mat{Fmt: F32, W: f32s(b, off, rows*cols)} }
func MatF16(b []byte, off, rows, cols int) Mat { return Mat{Fmt: F16, H: u16s(b, off, rows*cols)} }
func MatQ4(b []byte, off, soff, loff, rows, cols int) Mat {
	return Mat{Fmt: Q4, Codes: b[off : off+rows*cols/2], Scales: b[soff : soff+rows*cols/16], Lut: f32s(b, loff, 256)}
}

var e2m1 = [16]float32{0, .5, 1, 1.5, 2, 3, 4, 6, float32(math.Copysign(0, -1)), -.5, -1, -1.5, -2, -3, -4, -6}

func f16f32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 31
	man := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if man == 0 {
			return math.Float32frombits(sign)
		}
		e := uint32(113)
		for man&0x400 == 0 {
			man <<= 1
			e--
		}
		return math.Float32frombits(sign | e<<23 | (man&0x3ff)<<13)
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | man<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | man<<13)
}

// row is row j (K values) in float32: a view for F32, decoded into buf otherwise. Rows are decoded in L1-sized
// pieces right before they are used, never expanded in memory.
func (m *Mat) row(j, K int, buf []float32) []float32 {
	switch m.Fmt {
	case F32:
		return m.W[j*K : (j+1)*K]
	case F16:
		src := m.H[j*K : (j+1)*K]
		out := buf[:K]
		for i, h := range src {
			out[i] = f16f32(h)
		}
		return out
	}
	codes := m.Codes[j*(K/2) : (j+1)*(K/2)]
	sc := m.Scales[j*(K/16) : (j+1)*(K/16)]
	out := buf[:K]
	for b, sb := range sc {
		s := m.Lut[sb]
		c := codes[b*8 : b*8+8]
		o := out[b*16 : b*16+16]
		for i, v := range c {
			o[i] = e2m1[v&15] * s
			o[i+8] = e2m1[v>>4] * s
		}
	}
	return out
}

// gemmRows computes rows [j0, j1) of W for T token rows: y[t*ldy + j - yoff] = W[j].x[t] (+ bias[j]).
func gemmRows(m *Mat, K, j0, j1 int, x []float32, ldx, T int, y []float32, ldy int, bias []float32, yoff int, buf []float32) {
	for j := j0; j < j1; j++ {
		w := m.row(j, K, buf)
		var bj float32
		if bias != nil {
			bj = bias[j]
		}
		for t := 0; t < T; t++ {
			y[t*ldy+j-yoff] = dot(w, x[t*ldx:t*ldx+K]) + bj
		}
	}
}

// pgemm is y = x W^T over all rows in blocks of `grain` rows, split over the threads.
func pgemm(par *Par, m *Mat, K, rows int, x []float32, ldx, T int, y []float32, ldy int, bias []float32, grain int) {
	par.pfor((rows+grain-1)/grain, 1, func(b int) {
		gemmRows(m, K, b*grain, minInt(rows, (b+1)*grain), x, ldx, T, y, ldy, bias, 0, par.buf)
	})
}

func gatherRow(m *Mat, id int, out []float32, n int) {
	switch m.Fmt {
	case F32:
		copy(out[:n], m.W[id*n:(id+1)*n])
	case F16:
		src := m.H[id*n : (id+1)*n]
		for i, h := range src {
			out[i] = f16f32(h)
		}
	default:
		panic("embedding tables cannot be NVFP4")
	}
}

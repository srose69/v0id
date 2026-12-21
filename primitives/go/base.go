// Package v0id: the v0id forward pass in plain Go (no cgo, no assembly). This file holds the scalar math and
// the views of the weight blob that every kernel shares.
package v0id

import (
	"math"
	"unsafe"
)

// KMaxT is the number of token rows one Forward call may carry.
const KMaxT = 128

// expf is exp(x) with ~1e-7 relative error (Cephes polynomial, the one the C++ and Zig kernels use).
func expf(x float32) float32 {
	if x > 88.3762626647949 {
		x = 88.3762626647949
	} else if x < -88.3762626647949 {
		x = -88.3762626647949
	}
	t := x*1.44269504088896341 + 0.5
	fi := int32(t)
	if float32(fi) > t {
		fi--
	}
	fx := float32(fi)
	x -= fx * 0.693359375
	x -= fx * -2.12194440e-4
	z := x * x
	y := float32(1.9875691500e-4)
	y = y*x + 1.3981999507e-3
	y = y*x + 8.3334519073e-3
	y = y*x + 4.1665795894e-2
	y = y*x + 1.6666665459e-1
	y = y*x + 5.0000001201e-1
	y = y*z + x + 1.0
	return y * math.Float32frombits(uint32(fi+127)<<23)
}

func sigmoid(x float32) float32 { return 1 / (1 + expf(-x)) }

func silu(x float32) float32 { return x * sigmoid(x) }

// gelu is the tanh approximation, computed through exp the way the vector kernels do.
func gelu(x float32) float32 {
	u := 0.7978845608028654 * (x + 0.044715*x*x*x)
	if u > 10 {
		u = 10
	} else if u < -10 {
		u = -10
	}
	e := expf(u + u)
	return 0.5 * x * (1 + (e-1)/(e+1))
}

func sqrtf(x float32) float32 { return float32(math.Sqrt(float64(x))) }

func dot(w, x []float32) float32 {
	n := len(w)
	x = x[:n]
	var a0, a1, a2, a3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		a0 += w[i] * x[i]
		a1 += w[i+1] * x[i+1]
		a2 += w[i+2] * x[i+2]
		a3 += w[i+3] * x[i+3]
	}
	for ; i < n; i++ {
		a0 += w[i] * x[i]
	}
	return (a0 + a1) + (a2 + a3)
}

// Views of the weight blob. The blob must be 4-byte aligned (NewBlob guarantees it).
func f32s(b []byte, off, n int) []float32 {
	if n == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[off])), n)
}

func u16s(b []byte, off, n int) []uint16 {
	if n == 0 {
		return nil
	}
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b[off])), n)
}

// NewBlob returns the bytes of a weights.bin in memory that is aligned for float32 access.
func NewBlob(data []byte) []byte {
	words := make([]float32, (len(data)+3)/4+16)
	blob := unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(words)*4)
	copy(blob, data)
	return blob
}

// Vec is a float32 vector of the blob.
func Vec(b []byte, off, n int) []float32 { return f32s(b, off, n) }

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

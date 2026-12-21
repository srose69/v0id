// Weight-row dot product and the generic row-per-warp GEMM (f32 / f16 / NVFP4 read directly).
#pragma once
#include "base.cuh"

namespace v0 {

// Dot of weight row j with x[K] (global or shared), reduced over the warp (all lanes get the sum).
template <class F, int K> __device__ __forceinline__ float warp_dot(const Mat<F>& W, int j, const float* x) {
  static_assert(K % 16 == 0, "row length must be a multiple of 16");
  float acc = 0.f;
  for (int h = threadIdx.x & 31; h < K / 8; h += 32) {
    float w[8];
    float s = load8<K>(W, j, h, w);
    const float4* xp = reinterpret_cast<const float4*>(x + h * 8);
    float4 a = xp[0], b = xp[1];
    acc += s * (w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w);
  }
  return warp_sum(acc);
}

// y[t*ldy + j] = W[j] . x[t*ldx] (+ bias[j]) for rows [0, rows); one warp per row, the row is
// decoded once and reused for all T tokens.
template <class F, int K>
__global__ void gemm_k(Mat<F> W, int rows, const float* x, int ldx, int T, float* y, int ldy, const float* bias) {
  int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (j >= rows) return;
  int lane = threadIdx.x & 31;
  constexpr int NH = (K / 8 + 31) / 32;
  float w[NH][8], s[NH];
  for (int q = 0; q < NH; ++q) {
    int h = lane + 32 * q;
    if (h < K / 8) s[q] = load8<K>(W, j, h, w[q]);
    else { s[q] = 0.f; for (int i = 0; i < 8; ++i) w[q][i] = 0.f; }
  }
  for (int t = 0; t < T; ++t) {
    float acc = 0.f;
    for (int q = 0; q < NH; ++q) {
      int h = lane + 32 * q;
      if (h >= K / 8) break;
      const float4* xp = reinterpret_cast<const float4*>(x + size_t(t) * ldx + h * 8);
      float4 a = xp[0], b = xp[1];
      acc += s[q] * (w[q][0] * a.x + w[q][1] * a.y + w[q][2] * a.z + w[q][3] * a.w +
                     w[q][4] * b.x + w[q][5] * b.y + w[q][6] * b.z + w[q][7] * b.w);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[size_t(t) * ldy + j] = acc + (bias ? bias[j] : 0.f);
  }
}

template <class F, int K>
void gemm(cudaStream_t st, const Mat<F>& W, int rows, const float* x, int ldx, int T, float* y, int ldy,
          const float* bias = nullptr) {
  if (T <= 0) return;
  gemm_k<F, K><<<(rows + 3) / 4, 128, 0, st>>>(W, rows, x, ldx, T, y, ldy, bias);
}

}  // namespace v0

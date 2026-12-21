// Read-out, final norm and the ALBERT head vector.
#pragma once
#include "base.cuh"
#include "gemm.cuh"

namespace v0 {

// ------------------------------------------------------------------ head
// Last row: mHC read-out (or the single stream), final RMSNorm, dense, GELU, LayerNorm -> y[E].
template <int S, int D, int E, int MHC>
__global__ void head_k(const float* x, Mat<F32> hc_w, const float* hc_a, const float* hc_b, const float* final_norm,
                       Mat<F32> dense, const float* dense_b, const float* ln_w, const float* ln_b, float eps, float* y) {
  __shared__ float xs[S * D], hv[D], red[32], lg[S], z[E];
  for (int i = threadIdx.x; i < S * D; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  if (MHC) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < S * D; i += blockDim.x) ss += xs[i] * xs[i];
    float r = 1.f / sqrtf(block_sum(ss, red) / (S * D) + eps);
    __shared__ __align__(16) float nx[S * D];
    for (int i = threadIdx.x; i < S * D; i += blockDim.x) nx[i] = xs[i] * r;
    __syncthreads();
    for (int s = threadIdx.x >> 5; s < S; s += blockDim.x >> 5) {
      float d = warp_dot<F32, S * D>(hc_w, s, nx);
      if ((threadIdx.x & 31) == 0) lg[s] = d;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
      float acc = 0.f;
      for (int s = 0; s < S; ++s) acc += sigmoidf_(hc_a[0] * lg[s] + hc_b[s]) * xs[s * D + j];
      hv[j] = acc;
    }
  } else {
    for (int j = threadIdx.x; j < D; j += blockDim.x) hv[j] = xs[j];
  }
  __syncthreads();
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += hv[i] * hv[i];
  float r = 1.f / sqrtf(block_sum(ss, red) / D + eps);
  __shared__ __align__(16) float hn[D];
  for (int i = threadIdx.x; i < D; i += blockDim.x) hn[i] = hv[i] * r * final_norm[i];
  __syncthreads();
  for (int j = threadIdx.x >> 5; j < E; j += blockDim.x >> 5) {
    float d = warp_dot<F32, D>(dense, j, hn);
    if ((threadIdx.x & 31) == 0) z[j] = geluf_(d + dense_b[j]);
  }
  __syncthreads();
  float mean = 0.f;
  for (int i = 0; i < E; ++i) mean += z[i];
  mean /= E;
  float var = 0.f;
  for (int i = 0; i < E; ++i) var += (z[i] - mean) * (z[i] - mean);
  float inv = 1.f / sqrtf(var / E + eps);
  for (int i = threadIdx.x; i < E; i += blockDim.x) y[i] = (z[i] - mean) * inv * ln_w[i] + ln_b[i];
}

}  // namespace v0

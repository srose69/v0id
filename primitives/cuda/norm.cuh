// RMSNorm, manifold hyper-connections, residual updates and small elementwise kernels.
#pragma once
#include "base.cuh"
#include "gemm.cuh"

namespace v0 {

// ------------------------------------------------------------------ norms and residuals
template <int D>
__global__ void rmsnorm_k(const float* x, const float* w, float eps, float* out) {
  __shared__ float red[32];
  const float* xp = x + size_t(blockIdx.x) * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xp[i] * xp[i];
  float r = 1.f / sqrtf(block_sum(ss, red) / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) out[size_t(blockIdx.x) * D + i] = xp[i] * r * w[i];
}
template <int D>
void rmsnorm(cudaStream_t st, const float* x, const float* w, int rows, float eps, float* out) {
  if (rows > 0) rmsnorm_k<D><<<rows, 128, 0, st>>>(x, w, eps, out);
}

__global__ void add_k(float* x, const float* y, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}
inline void add(cudaStream_t st, float* x, const float* y, size_t n) { add_k<<<(n + 255) / 256, 256, 0, st>>>(x, y, n); }

// Token schedules: dst row j <- src row first + j * stride (gather) and the reverse (scatter).
__global__ void gather_rows_k(float* dst, const float* src, int first, int stride, size_t row) {
  size_t j = blockIdx.x;
  for (size_t i = threadIdx.x; i < row; i += blockDim.x) dst[j * row + i] = src[(first + j * stride) * row + i];
}
__global__ void scatter_rows_k(float* dst, const float* src, int first, int stride, size_t row) {
  size_t j = blockIdx.x;
  for (size_t i = threadIdx.x; i < row; i += blockDim.x) dst[(first + j * stride) * row + i] = src[j * row + i];
}

__global__ void copy_k(float* dst, const float* src, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}
inline void copy(cudaStream_t st, float* dst, const float* src, size_t n) { copy_k<<<(n + 255) / 256, 256, 0, st>>>(dst, src, n); }

template <int S, int D, int ITERS>
__global__ void mhc_maps_k(Mat<F32> W, const float* alpha, const float* bias, const float* x, float eps,
                           float* pre, float* post, float* res) {
  constexpr int N = S * (S + 2), SD = S * D;
  __shared__ __align__(16) float nx[SD];
  __shared__ float dyn[N], red[32];
  int t = blockIdx.x;
  const float* xp = x + size_t(t) * SD;
  float ss = 0.f;
  for (int i = threadIdx.x; i < SD; i += blockDim.x) ss += xp[i] * xp[i];
  float r = 1.f / sqrtf(block_sum(ss, red) / SD + eps);
  for (int i = threadIdx.x; i < SD; i += blockDim.x) nx[i] = xp[i] * r;
  __syncthreads();
  for (int j = threadIdx.x >> 5; j < N; j += blockDim.x >> 5) {
    float d = warp_dot<F32, SD>(W, j, nx);
    if ((threadIdx.x & 31) == 0) dyn[j] = d;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  const float seps = 1e-6f;
  for (int s = 0; s < S; ++s) {
    pre[t * S + s] = sigmoidf_(alpha[0] * dyn[s] + bias[s]);
    post[t * S + s] = 2.f * sigmoidf_(alpha[1] * dyn[S + s] + bias[S + s]);
  }
  float a[S][S];
  for (int i = 0; i < S; ++i) {
    float top = -1e30f;
    for (int j = 0; j < S; ++j) { a[i][j] = alpha[2] * dyn[2 * S + i * S + j] + bias[2 * S + i * S + j]; top = fmaxf(top, a[i][j]); }
    float tot = 0.f;
    for (int j = 0; j < S; ++j) { a[i][j] = expf(a[i][j] - top); tot += a[i][j]; }
    for (int j = 0; j < S; ++j) a[i][j] = a[i][j] / tot + seps;
  }
  for (int it = 0; it < ITERS; ++it) {
    if (it > 0)
      for (int i = 0; i < S; ++i) {
        float tot = 0.f;
        for (int j = 0; j < S; ++j) tot += a[i][j];
        for (int j = 0; j < S; ++j) a[i][j] /= tot + seps;
      }
    for (int j = 0; j < S; ++j) {
      float tot = 0.f;
      for (int i = 0; i < S; ++i) tot += a[i][j];
      for (int i = 0; i < S; ++i) a[i][j] /= tot + seps;
    }
  }
  for (int i = 0; i < S; ++i)
    for (int j = 0; j < S; ++j) res[(size_t(t) * S + i) * S + j] = a[i][j];
}

template <int S, int D>
__global__ void mhc_mix_k(const float* pre, const float* x, float* out) {
  int t = blockIdx.x;
  for (int j = threadIdx.x; j < D; j += blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < S; ++s) acc += pre[t * S + s] * x[(size_t(t) * S + s) * D + j];
    out[size_t(t) * D + j] = acc;
  }
}
template <int S, int D>
__global__ void mhc_merge_k(const float* x, const float* res, const float* post, const float* branch, float* out) {
  int t = blockIdx.x;
  for (int j = threadIdx.x; j < D; j += blockDim.x)
    for (int o = 0; o < S; ++o) {
      float acc = post[t * S + o] * branch[size_t(t) * D + j];
      for (int i = 0; i < S; ++i) acc += res[(size_t(t) * S + i) * S + o] * x[(size_t(t) * S + i) * D + j];
      out[(size_t(t) * S + o) * D + j] = acc;
    }
}
__global__ void gate_apply_k(const float* x, const float* gate, const float* branch, float* out, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = x[i] + sigmoidf_(gate[i]) * branch[i];
}

}  // namespace v0

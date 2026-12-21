// Embedding gathers, per-layer embedding inputs and the PLE gelu-product.
#pragma once
#include "base.cuh"

namespace v0 {

// ------------------------------------------------------------------ embeddings
template <class F>
__global__ void gather_k(Mat<F> table, const int32_t* ids, int n, float* out) {
  const int32_t id = ids[blockIdx.x];
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    if constexpr (std::is_same_v<F, F32>) out[size_t(blockIdx.x) * n + i] = table.w[size_t(id) * n + i];
    else out[size_t(blockIdx.x) * n + i] = __half2float(table.w[size_t(id) * n + i]);
  }
}
__global__ void init_state_k(const float* orig, int S, int D, float* x) {
  int t = blockIdx.x;
  for (int s = 0; s < S; ++s)
    for (int j = threadIdx.x; j < D; j += blockDim.x) x[(size_t(t) * S + s) * D + j] = orig[size_t(t) * D + j];
}
// ple_in[t][l][:] = (rmsnorm(proj * dim^-1/2) * w + lookup * sqrt(PD)) / sqrt(2)
template <int NPL, int PD>
__global__ void ple_in_k(const float* proj, const float* lookup, const float* w, float eps, float dim_scale, float* out) {
  __shared__ float red[32];
  int t = blockIdx.x, l = blockIdx.y;
  const float* pr = proj + (size_t(t) * NPL + l) * PD;
  float ss = 0.f;
  for (int j = threadIdx.x; j < PD; j += blockDim.x) { float v = pr[j] * dim_scale; ss += v * v; }
  float r = 1.f / sqrtf(block_sum(ss, red) / PD + eps);
  for (int j = threadIdx.x; j < PD; j += blockDim.x)
    out[(size_t(t) * NPL + l) * PD + j] =
        (pr[j] * dim_scale * r * w[j] + lookup[(size_t(t) * NPL + l) * PD + j] * sqrtf(float(PD))) * 0.70710678118654752f;
}
template <int PD>
__global__ void gelu_mul_k(const float* g, const float* ple, int S, int NPL, int slot, int prow0, int pstep, float* out) {
  int r = blockIdx.x;                       // row of [Tc * S]
  const float* pl = ple + (size_t(prow0 + (r / S) * pstep) * NPL + slot) * PD;
  for (int j = threadIdx.x; j < PD; j += blockDim.x) out[size_t(r) * PD + j] = geluf_(g[size_t(r) * PD + j]) * pl[j];
}

}  // namespace v0

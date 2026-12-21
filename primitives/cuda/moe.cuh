// Routing, SwiMGLU hidden rows (1-bit masks) and the down projection with expert weights.
#pragma once
#include "base.cuh"
#include "gemm.cuh"

namespace v0 {

// ------------------------------------------------------------------ SwiMGLU / MoE
// Routing: sigmoid affinities, top-k of affinity + bias, weights = original affinities renormalized.
// Slot k of token t gets expert sel[t*NS+k] and weight wgt[t*NS+k]; the shared expert is slot TOPK.
template <int D, int E, int TOPK, int SHARED, int NS>
__global__ void route_k(Mat<F32> router, const float* bias, const float* h, int* sel, float* wgt) {
  __shared__ float lg[32];
  int t = blockIdx.x;
  int warp = threadIdx.x >> 5;
  if (warp < E) {
    float d = warp_dot<F32, D>(router, warp, h + size_t(t) * D);
    if ((threadIdx.x & 31) == 0) lg[warp] = d;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  float s[E], pick[E];
  bool taken[E];
  for (int e = 0; e < E; ++e) { s[e] = sigmoidf_(lg[e]); pick[e] = s[e] + bias[e]; taken[e] = false; }
  float total = 0.f;
  int chosen[TOPK];
  for (int k = 0; k < TOPK; ++k) {
    int best = -1;
    for (int e = 0; e < E; ++e)
      if (!taken[e] && (best < 0 || pick[e] > pick[best])) best = e;
    taken[best] = true;
    chosen[k] = best;
    total += s[best];
  }
  total = fmaxf(total, 1e-9f);
  for (int k = 0; k < TOPK; ++k) { sel[t * NS + k] = chosen[k]; wgt[t * NS + k] = s[chosen[k]] / total; }
  if (SHARED) { sel[t * NS + TOPK] = E; wgt[t * NS + TOPK] = 1.f; }
}
__global__ void fill_dense_k(int* sel, float* wgt, int T) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < T) { sel[t] = 0; wgt[t] = 1.f; }
}

// hidden[(t*NS+k)*H + j] = sum_m silu(g_m) (full - g_m), g_m = (W * M_m) x. A lane owns 8 weights = 1 mask byte.
template <class F, int D, int H, int NS>
__global__ void swimglu_k(const Mat<F>* ws, const uint8_t* const* bits, const int* sel, const float* h, float* hidden) {
  int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (j >= H) return;
  int slot = blockIdx.y, t = slot / NS, e = sel[slot];
  const Mat<F>& W = ws[e];
  const uint8_t* mb = bits[e] + size_t(j) * 4 * (D / 8);
  const float* x = h + size_t(t) * D;
  float full = 0.f, g[4] = {0.f, 0.f, 0.f, 0.f};
  for (int hb = threadIdx.x & 31; hb < D / 8; hb += 32) {
    float w[8];
    float s = load8<D>(W, j, hb, w);
    const float4* xp = reinterpret_cast<const float4*>(x + hb * 8);
    float4 a = xp[0], b = xp[1];
    float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    unsigned m[4];
    for (int q = 0; q < 4; ++q) m[q] = mb[q * (D / 8) + hb];
    for (int i = 0; i < 8; ++i) {
      float p = s * w[i] * xv[i];
      full += p;
      for (int q = 0; q < 4; ++q) if ((m[q] >> i) & 1u) g[q] += p;
    }
  }
  full = warp_sum(full);
  float out = 0.f;
  for (int q = 0; q < 4; ++q) { float gq = warp_sum(g[q]); out += siluf_(gq) * (full - gq); }
  if ((threadIdx.x & 31) == 0) hidden[size_t(slot) * H + j] = out;
}

template <class F, int H, int D, int NS>
__global__ void down_k(const Mat<F>* downs, const int* sel, const float* wgt, const float* hidden, float* out) {
  int d = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (d >= D) return;
  int t = blockIdx.y;
  float acc = 0.f;
  for (int k = 0; k < NS; ++k) {
    int slot = t * NS + k;
    acc += wgt[slot] * warp_dot<F, H>(downs[sel[slot]], d, hidden + size_t(slot) * H);
  }
  if ((threadIdx.x & 31) == 0) out[size_t(t) * D + d] = acc;
}

}  // namespace v0

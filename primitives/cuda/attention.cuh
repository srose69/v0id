// RoPE + K/V cache write, and attention over every window with the timescale gate.
#pragma once
#include "base.cuh"
#include "gemm.cuh"

namespace v0 {

// ------------------------------------------------------------------ attention
template <int HD>
__global__ void rope_kv_k(const float* k, const float* v, int kvh, float* kc, float* vc, const float* cs, const float* sn,
                          int p0, int pstep, int kev, int koff, int cap) {
  int t = blockIdx.x / kvh, g = blockIdx.x % kvh;
  const float* kp = k + (size_t(t) * kvh + g) * HD;
  const float* vp = v + (size_t(t) * kvh + g) * HD;
  int pos = p0 + t * pstep, slot = (pos - koff) / kev;
  float* kd = kc + (size_t(g) * cap + slot) * HD;
  float* vd = vc + (size_t(g) * cap + slot) * HD;
  for (int i = threadIdx.x; i < HD / 2; i += blockDim.x) {
    float c = cs[size_t(pos) * (HD / 2) + i], s = sn[size_t(pos) * (HD / 2) + i];
    float a = kp[2 * i], b = kp[2 * i + 1];
    kd[2 * i] = a * c - b * s;
    kd[2 * i + 1] = a * s + b * c;
  }
  for (int i = threadIdx.x; i < HD; i += blockDim.x) vd[i] = vp[i];
}

// One block per (query row, head). Scores of every window live in dynamic shared memory.
template <int HD, int H, int KVH, int D, int NW>
__global__ void attn_k(const float* q, const float* kc, const float* vc, const float* cs, const float* sn,
                       const int* windows, Mat<F32> gate_w, const float* gate_b, const float* hrows,
                       int r0, int p0, int pstep, int kev, int koff, int cap, float* att) {
  extern __shared__ float sc[];             // [max window]
  __shared__ float qv[HD], ow[NW][HD], red[32], gl[NW];
  int tq = blockIdx.x / H, hh = blockIdx.x % H, t = r0 + tq, qpos = p0 + t * pstep, g = hh / (H / KVH);
  const float* qp = q + (size_t(tq) * H + hh) * HD;
  for (int i = threadIdx.x; i < HD / 2; i += blockDim.x) {
    float c = cs[size_t(qpos) * (HD / 2) + i], s = sn[size_t(qpos) * (HD / 2) + i];
    float a = qp[2 * i], b = qp[2 * i + 1];
    qv[2 * i] = (a * c - b * s) * rsqrtf(float(HD));
    qv[2 * i + 1] = (a * s + b * c) * rsqrtf(float(HD));
  }
  __syncthreads();
  const float* kb = kc + size_t(g) * cap * HD;
  const float* vb = vc + size_t(g) * cap * HD;
  for (int wi = 0; wi < NW; ++wi) {
    int ke = qpos >= koff ? (qpos - koff) / kev + 1 : 0;                     // cached slots at or before qpos
    int low = qpos + 1 > windows[wi] ? qpos + 1 - windows[wi] : 0;
    int start = low <= koff ? 0 : (low - koff + kev - 1) / kev;
    int n = max(ke - start, 0);
    float top = -1e30f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) {
      const float* kp = kb + size_t(start + p) * HD;
      float s = 0.f;
      for (int i = 0; i < HD; ++i) s += qv[i] * kp[i];
      sc[p] = s;
      top = fmaxf(top, s);
    }
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = top;
    __syncthreads();
    top = red[0];
    for (int i = 1; i < (blockDim.x + 31) / 32; ++i) top = fmaxf(top, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) { sc[p] = __expf(sc[p] - top); sum += sc[p]; }
    sum = block_sum(sum, red);
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
      float acc = 0.f;
      for (int p = 0; p < n; ++p) acc += sc[p] * vb[size_t(start + p) * HD + d];
      ow[wi][d] = n > 0 ? acc / sum : 0.f;      // no visible key: the attention contributes zero
    }
    __syncthreads();
  }
  if (NW > 1) {
    int warp = threadIdx.x >> 5;
    if (warp < NW) {
      float d = warp_dot<F32, D>(gate_w, hh * NW + warp, hrows + size_t(t) * D);
      if ((threadIdx.x & 31) == 0) gl[warp] = d + gate_b[hh * NW + warp];
    }
    __syncthreads();
    float top = gl[0], sum = 0.f;
    for (int wi = 1; wi < NW; ++wi) top = fmaxf(top, gl[wi]);
    for (int wi = 0; wi < NW; ++wi) sum += expf(gl[wi] - top);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
      float acc = 0.f;
      for (int wi = 0; wi < NW; ++wi) acc += expf(gl[wi] - top) / sum * ow[wi][d];
      att[(size_t(tq) * H + hh) * HD + d] = acc;
    }
  } else {
    for (int d = threadIdx.x; d < HD; d += blockDim.x) att[(size_t(tq) * H + hh) * HD + d] = ow[0][d];
  }
}

}  // namespace v0

// CUDA kernels for v0id inference. Sizes are template parameters; a generated .cu composes the
// launches for one config. Weights stay in their stored format (f32 / f16 / NVFP4): a warp owns
// one weight row, each lane reads 8 consecutive weights (one byte of SwiMGLU mask bits) and the
// row is reduced with warp shuffles.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace v0 {

constexpr int kMaxT = 128;

struct F32 {};
struct F16 {};
struct Q4 {};
template <class F> struct Mat;
template <> struct Mat<F32> { const float* w; };
template <> struct Mat<F16> { const __half* w; };
template <> struct Mat<Q4> { const uint8_t* codes; const uint8_t* scales; const float* lut; };

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {   // red: >= 32 floats
  v = warp_sum(v);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float total = 0.f;
  for (int i = 0; i < (blockDim.x + 31) / 32; ++i) total += red[i];
  return total;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x * sigmoidf_(x); }
__device__ __forceinline__ float geluf_(float x) {
  float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.f + tanhf(u));
}

__device__ __constant__ float kE2M1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// 8 consecutive weights (half-block h of row j) into w[8]; returns the block factor (1 unless NVFP4).
template <int K> __device__ __forceinline__ float load8(const Mat<F32>& m, int j, int h, float* w) {
  const float4* p = reinterpret_cast<const float4*>(m.w + size_t(j) * K + h * 8);
  float4 a = p[0], b = p[1];
  w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  return 1.f;
}
template <int K> __device__ __forceinline__ float load8(const Mat<F16>& m, int j, int h, float* w) {
  uint4 u = *reinterpret_cast<const uint4*>(m.w + size_t(j) * K + h * 8);
  const __half2* p = reinterpret_cast<const __half2*>(&u);
  for (int i = 0; i < 4; ++i) { float2 f = __half22float2(p[i]); w[2 * i] = f.x; w[2 * i + 1] = f.y; }
  return 1.f;
}
template <int K> __device__ __forceinline__ float load8(const Mat<Q4>& m, int j, int h, float* w) {
  int blk = h >> 1, half = h & 1;
  uint2 u = *reinterpret_cast<const uint2*>(m.codes + size_t(j) * (K / 2) + blk * 8);
  for (int i = 0; i < 8; ++i) {
    unsigned byte = ((i < 4 ? u.x : u.y) >> ((i & 3) * 8)) & 0xFFu;
    unsigned nib = half ? byte >> 4 : byte & 15u;
    float v = kE2M1[nib & 7u];
    w[i] = (nib & 8u) ? -v : v;
  }
  return m.lut[m.scales[size_t(j) * (K / 16) + blk]];
}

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
__global__ void gelu_mul_k(const float* g, const float* ple, int S, int NPL, int slot, int prow0, float* out) {
  int r = blockIdx.x;                       // row of [Tc * S]
  const float* pl = ple + (size_t(prow0 + r / S) * NPL + slot) * PD;
  for (int j = threadIdx.x; j < PD; j += blockDim.x) out[size_t(r) * PD + j] = geluf_(g[size_t(r) * PD + j]) * pl[j];
}

// ------------------------------------------------------------------ attention
template <int HD>
__global__ void rope_kv_k(const float* k, const float* v, int kvh, float* kc, float* vc, const float* cs, const float* sn,
                          int p0, int cap) {
  int t = blockIdx.x / kvh, g = blockIdx.x % kvh;
  const float* kp = k + (size_t(t) * kvh + g) * HD;
  const float* vp = v + (size_t(t) * kvh + g) * HD;
  float* kd = kc + (size_t(g) * cap + p0 + t) * HD;
  float* vd = vc + (size_t(g) * cap + p0 + t) * HD;
  for (int i = threadIdx.x; i < HD / 2; i += blockDim.x) {
    float c = cs[size_t(p0 + t) * (HD / 2) + i], s = sn[size_t(p0 + t) * (HD / 2) + i];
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
                       int r0, int p0, int cap, float* att) {
  extern __shared__ float sc[];             // [max window]
  __shared__ float qv[HD], ow[NW][HD], red[32], gl[NW];
  int tq = blockIdx.x / H, hh = blockIdx.x % H, t = r0 + tq, qpos = p0 + t, g = hh / (H / KVH);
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
    int n = min(windows[wi], qpos + 1), start = qpos + 1 - n;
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
      ow[wi][d] = acc / sum;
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

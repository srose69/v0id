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

}  // namespace v0

// Matrix formats and row-dot kernels. A matrix is [rows][K] row-major (the nn.Linear layout);
// y[t][j] = sum_k W[j][k] * x[t][k]. Weights are read in their stored format, never expanded:
//   F32  float
//   F16  IEEE half, converted in registers (F16C)
//   Q4   NVFP4: per row K/2 code bytes (byte b of a 16-block: element b in the low nibble, b+8 in
//        the high nibble), one scale byte per 16, and a 256-entry table lut[scale byte] =
//        (block scale * amax) / (6 * scale_max). The 3 magnitude bits go through vpermps.
#pragma once
#include <algorithm>
#include <type_traits>

#include "base.hpp"

namespace v0 {

struct F32 {};
struct F16 {};
struct Q4 {};

template <class F> struct Mat;
template <> struct Mat<F32> { const float* w; };
template <> struct Mat<F16> { const uint16_t* w; };
template <> struct Mat<Q4> { const uint8_t* codes; const uint8_t* scales; const float* lut; };

template <class F> constexpr bool kScaled = std::is_same_v<F, Q4>;

V0_INLINE __m256 e2m1(__m256i idx, __m256 lut) {   // idx: sign in bit 3, magnitude code in bits 0-2
  __m256 mag = _mm256_permutevar8x32_ps(lut, _mm256_and_si256(idx, _mm256_set1_epi32(7)));
  __m256i sign = _mm256_slli_epi32(_mm256_and_si256(idx, _mm256_set1_epi32(8)), 28);
  return _mm256_xor_ps(mag, _mm256_castsi256_ps(sign));
}

// 16 weights of block b in row j as two vectors; `scale` is the block factor for Q4, else 1.
template <int K>
V0_INLINE void load_block(const Mat<F32>& m, int j, int b, __m256& w0, __m256& w1, float& scale) {
  const float* p = m.w + size_t(j) * K + b * 16;
  w0 = _mm256_loadu_ps(p);
  w1 = _mm256_loadu_ps(p + 8);
  scale = 1.f;
}
template <int K>
V0_INLINE void load_block(const Mat<F16>& m, int j, int b, __m256& w0, __m256& w1, float& scale) {
  const uint16_t* p = m.w + size_t(j) * K + b * 16;
  w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)));
  scale = 1.f;
}
template <int K>
V0_INLINE void load_block(const Mat<Q4>& m, int j, int b, __m256& w0, __m256& w1, float& scale) {
  const __m256 lut = _mm256_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f);
  __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m.codes + size_t(j) * (K / 2) + b * 8));
  const __m128i low = _mm_set1_epi8(0x0F);
  w0 = e2m1(_mm256_cvtepu8_epi32(_mm_and_si128(bytes, low)), lut);
  w1 = e2m1(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), low)), lut);
  scale = m.lut[m.scales[size_t(j) * (K / 16) + b]];
}

template <class F, int K> V0_INLINE void prefetch_row(const Mat<F>& m, int j) {
  const char* p;
  size_t bytes;
  if constexpr (std::is_same_v<F, F32>) { p = reinterpret_cast<const char*>(m.w + size_t(j) * K); bytes = K * 4; }
  else if constexpr (std::is_same_v<F, F16>) { p = reinterpret_cast<const char*>(m.w + size_t(j) * K); bytes = K * 2; }
  else {
    p = reinterpret_cast<const char*>(m.codes + size_t(j) * (K / 2)); bytes = K / 2;
    _mm_prefetch(reinterpret_cast<const char*>(m.scales + size_t(j) * (K / 16)), _MM_HINT_T0);
  }
  for (size_t o = 0; o < bytes; o += 64) _mm_prefetch(p + o, _MM_HINT_T0);
}

// TB tokens at once so the weight block is decoded once for all of them.
template <class F, int K, int TB>
V0_INLINE void dot_tile(const Mat<F>& W, int j, const float* x, int ldx, float* out) {
  static_assert(K % 16 == 0, "row length must be a multiple of 16");
  __m256 acc0[TB], acc1[TB];
  for (int t = 0; t < TB; ++t) acc0[t] = acc1[t] = _mm256_setzero_ps();
  for (int b = 0; b < K / 16; ++b) {
    __m256 w0, w1;
    float s;
    load_block<K>(W, j, b, w0, w1, s);
    for (int t = 0; t < TB; ++t) {
      const float* xp = x + size_t(t) * ldx + b * 16;
      if constexpr (kScaled<F>) {
        __m256 p = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), _mm256_mul_ps(w1, _mm256_loadu_ps(xp + 8)));
        acc0[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(s), acc0[t]);
      } else {
        acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc0[t]);
        acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[t]);
      }
    }
  }
  for (int t = 0; t < TB; ++t) out[t] = hsum(_mm256_add_ps(acc0[t], acc1[t]));
}

// Row `id` of an [rows][n] table (embedding lookup) as float32.
inline void gather_row(const Mat<F32>& m, int id, float* out, int n) { std::memcpy(out, m.w + size_t(id) * n, size_t(n) * 4); }
inline void gather_row(const Mat<F16>& m, int id, float* out, int n) {
  const uint16_t* p = m.w + size_t(id) * n;
  for (int i = 0; i < n; i += 8)
    _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i))));
}

constexpr int kPrefetchRows = 2;

// Rows [j0, j1) of W for T token rows x[t*ldx ..]; writes y[t*ldy + j - yoff] (+ bias[j]).
template <class F, int K>
inline void gemm_rows(const Mat<F>& W, int j0, int j1, const float* x, int ldx, int T, float* y, int ldy,
                      const float* bias = nullptr, int yoff = 0) {
  for (int j = j0; j < j1; ++j) {
    prefetch_row<F, K>(W, j + kPrefetchRows);
    float o[8];
    int t = 0;
    auto put = [&](int n) {
      for (int i = 0; i < n; ++i) y[size_t(t + i) * ldy + j - yoff] = o[i] + (bias ? bias[j] : 0.f);
    };
    for (; t + 8 <= T; t += 8) { dot_tile<F, K, 8>(W, j, x + size_t(t) * ldx, ldx, o); put(8); }
    if (t + 4 <= T) { dot_tile<F, K, 4>(W, j, x + size_t(t) * ldx, ldx, o); put(4); t += 4; }
    if (t + 2 <= T) { dot_tile<F, K, 2>(W, j, x + size_t(t) * ldx, ldx, o); put(2); t += 2; }
    if (t < T) { dot_tile<F, K, 1>(W, j, x + size_t(t) * ldx, ldx, o); put(1); }
  }
}

// Parallel y = x W^T over all rows, split into blocks of `grain` rows.
template <class F, int K, class P>
inline void pgemm(P& par, const Mat<F>& W, int rows, const float* x, int ldx, int T, float* y, int ldy,
                  const float* bias = nullptr, int grain = 8) {
  int blocks = (rows + grain - 1) / grain;
  par.pfor(blocks, 1, [&](int b) {
    gemm_rows<F, K>(W, b * grain, std::min(rows, (b + 1) * grain), x, ldx, T, y, ldy, bias);
  });
}

}  // namespace v0

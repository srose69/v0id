// Scalar helpers and AVX2 math shared by every kernel. Requires AVX2 + FMA + F16C.
#pragma once
#include <immintrin.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define V0_INLINE inline __attribute__((always_inline))

namespace v0 {

constexpr int kMaxT = 128;   // token rows per forward call; the runtime chunks longer prompts

template <class T>
T* alloc_array(size_t n) {   // zeroed, cache-line aligned
  size_t bytes = (n * sizeof(T) + 63) & ~size_t(63);
  T* p = static_cast<T*>(std::aligned_alloc(64, bytes ? bytes : 64));
  std::memset(p, 0, bytes);
  return p;
}

V0_INLINE float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// exp(x) with ~1e-7 relative error (Cephes polynomial), valid for |x| < 88.
V0_INLINE __m256 exp256(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f), lo = _mm256_set1_ps(-88.3762626647949f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

V0_INLINE __m256 sigmoid256(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.f);
  return _mm256_div_ps(one, _mm256_add_ps(one, exp256(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
V0_INLINE __m256 silu256(__m256 x) { return _mm256_mul_ps(x, sigmoid256(x)); }

V0_INLINE __m256 gelu256(__m256 x) {   // tanh approximation, as torch's gelu(approximate='tanh')
  __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
  __m256 u = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f),
                           _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), x3, x));
  u = _mm256_min_ps(_mm256_max_ps(u, _mm256_set1_ps(-10.f)), _mm256_set1_ps(10.f));
  __m256 e = exp256(_mm256_add_ps(u, u));
  __m256 t = _mm256_div_ps(_mm256_sub_ps(e, _mm256_set1_ps(1.f)), _mm256_add_ps(e, _mm256_set1_ps(1.f)));
  return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(.5f), x), _mm256_add_ps(_mm256_set1_ps(1.f), t));
}

inline float sigmoid1(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float gelu1(float x) {
  return .5f * x * (1.f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

V0_INLINE void relax() { _mm_pause(); }

}  // namespace v0

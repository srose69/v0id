// Model building blocks. Everything is templated on the sizes of one config, so loops unroll and
// buffers live in fixed arrays. "private" buffers belong to one thread (every thread repeats the
// cheap computation), "shared" buffers are written by pfor() stages and read after its barrier.
#pragma once
#include "gemm.hpp"
#include "par.hpp"

namespace v0 {

// ------------------------------------------------------------------ norms
template <int D>
inline void rmsnorm_rows(const float* x, const float* w, int T, float eps, float* out) {
  for (int t = 0; t < T; ++t) {
    const float* xp = x + size_t(t) * D;
    __m256 s = _mm256_setzero_ps();
    for (int j = 0; j < D; j += 8) { __m256 v = _mm256_loadu_ps(xp + j); s = _mm256_fmadd_ps(v, v, s); }
    float r = 1.f / std::sqrt(hsum(s) / D + eps);
    for (int j = 0; j < D; j += 8)
      _mm256_storeu_ps(out + size_t(t) * D + j,
                       _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + j), _mm256_set1_ps(r)), _mm256_loadu_ps(w + j)));
  }
}

// ------------------------------------------------------------------ manifold hyper-connections
struct MhcW { Mat<F32> w; const float* alpha; const float* bias; };

// pre/post [T][S], res [T][S][S] (res[i][o]: stream i -> o) from the RMS-normalized flattened state.
template <int S, int D, int ITERS>
inline void mhc_maps(const MhcW& m, const float* x, int T, float eps, float* scratch,
                     float* pre, float* post, float* res) {
  constexpr int N = S * (S + 2), SD = S * D;
  float* normed = scratch;
  float* dyn = scratch + size_t(T) * SD;
  for (int t = 0; t < T; ++t) {
    const float* xp = x + size_t(t) * SD;
    __m256 s = _mm256_setzero_ps();
    for (int j = 0; j < SD; j += 8) { __m256 v = _mm256_loadu_ps(xp + j); s = _mm256_fmadd_ps(v, v, s); }
    __m256 r = _mm256_set1_ps(1.f / std::sqrt(hsum(s) / SD + eps));
    for (int j = 0; j < SD; j += 8)
      _mm256_storeu_ps(normed + size_t(t) * SD + j, _mm256_mul_ps(_mm256_loadu_ps(xp + j), r));
  }
  gemm_rows<F32, SD>(m.w, 0, N, normed, SD, T, dyn, N);
  const float seps = 1e-6f;
  for (int t = 0; t < T; ++t) {
    const float* d = dyn + size_t(t) * N;
    for (int s = 0; s < S; ++s) {
      pre[t * S + s] = sigmoid1(m.alpha[0] * d[s] + m.bias[s]);
      post[t * S + s] = 2.f * sigmoid1(m.alpha[1] * d[S + s] + m.bias[S + s]);
    }
    float a[S][S];
    for (int i = 0; i < S; ++i) {
      float top = -1e30f;
      for (int j = 0; j < S; ++j) {
        a[i][j] = m.alpha[2] * d[2 * S + i * S + j] + m.bias[2 * S + i * S + j];
        top = std::max(top, a[i][j]);
      }
      float tot = 0.f;
      for (int j = 0; j < S; ++j) { a[i][j] = std::exp(a[i][j] - top); tot += a[i][j]; }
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
}

template <int S, int D>
inline void mhc_mix(const float* pre, const float* x, int T, float* out) {
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < D; j += 8) {
      __m256 acc = _mm256_setzero_ps();
      for (int s = 0; s < S; ++s)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(pre[t * S + s]), _mm256_loadu_ps(x + (size_t(t) * S + s) * D + j), acc);
      _mm256_storeu_ps(out + size_t(t) * D + j, acc);
    }
}

// out[t][o] = sum_i res[t][i][o] * x[t][i] + post[t][o] * branch[t]; out may not alias x.
template <int S, int D>
inline void mhc_merge(const float* x, const float* res, const float* post, const float* branch, int T, float* out) {
  for (int t = 0; t < T; ++t)
    for (int o = 0; o < S; ++o)
      for (int j = 0; j < D; j += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_set1_ps(post[t * S + o]), _mm256_loadu_ps(branch + size_t(t) * D + j));
        for (int i = 0; i < S; ++i)
          acc = _mm256_fmadd_ps(_mm256_set1_ps(res[(size_t(t) * S + i) * S + o]),
                                _mm256_loadu_ps(x + (size_t(t) * S + i) * D + j), acc);
        _mm256_storeu_ps(out + (size_t(t) * S + o) * D + j, acc);
      }
}

// Single-stream residuals: state [T][D].
template <int D>
inline void plain_merge(const float* x, const float* branch, int T, float* out) {
  for (size_t i = 0; i < size_t(T) * D; i += 8)
    _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(branch + i)));
}
// GTrXL output gate: x + sigmoid(W x + b) * branch. gate is [D][D] (nn.Linear layout).
template <int D>
inline void gate_merge(const Mat<F32>& gate, const float* bias, const float* x, const float* branch, int T,
                       float* scratch, float* out) {
  gemm_rows<F32, D>(gate, 0, D, x, D, T, scratch, D, bias);
  for (size_t i = 0; i < size_t(T) * D; i += 8)
    _mm256_storeu_ps(out + i, _mm256_fmadd_ps(sigmoid256(_mm256_loadu_ps(scratch + i)),
                                              _mm256_loadu_ps(branch + i), _mm256_loadu_ps(x + i)));
}

// ------------------------------------------------------------------ attention
template <int HD>
inline void rope_pairs(float* v, const float* cos, const float* sin) {
  for (int i = 0; i < HD / 2; ++i) {
    float a = v[2 * i], b = v[2 * i + 1];
    v[2 * i] = a * cos[i] - b * sin[i];
    v[2 * i + 1] = a * sin[i] + b * cos[i];
  }
}

// Softmax attention of one query head over keys [start, end) of one kv head; out[HD] is overwritten.
template <int HD>
inline void attend(const float* q, const float* kc, const float* vc, int start, int end, float* scores, float* out) {
  static_assert(HD % 8 == 0 && HD <= 128, "head_dim must be a multiple of 8 and at most 128");
  constexpr int NV = HD / 8;
  __m256 qv[NV];
  for (int i = 0; i < NV; ++i) qv[i] = _mm256_loadu_ps(q + i * 8);
  int n = end - start;
  if (n <= 0) {   // no visible key: the attention contributes zero
    for (int i = 0; i < NV; ++i) _mm256_storeu_ps(out + i * 8, _mm256_setzero_ps());
    return;
  }
  float top = -1e30f;
  for (int p = 0; p < n; ++p) {
    const float* kp = kc + size_t(start + p) * HD;
    if (p + 4 < n) _mm_prefetch(reinterpret_cast<const char*>(kc + size_t(start + p + 4) * HD), _MM_HINT_T0);
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < NV; ++i) s = _mm256_fmadd_ps(qv[i], _mm256_loadu_ps(kp + i * 8), s);
    scores[p] = hsum(s);
    top = std::max(top, scores[p]);
  }
  int padded = (n + 7) & ~7;
  for (int p = n; p < padded; ++p) scores[p] = -1e30f;
  __m256 tv = _mm256_set1_ps(top), sum = _mm256_setzero_ps();
  for (int p = 0; p < padded; p += 8) {
    __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(scores + p), tv));
    _mm256_storeu_ps(scores + p, e);
    sum = _mm256_add_ps(sum, e);
  }
  float inv = 1.f / hsum(sum);   // padding lanes underflow to ~0
  __m256 acc[NV];
  for (int i = 0; i < NV; ++i) acc[i] = _mm256_setzero_ps();
  for (int p = 0; p < n; ++p) {
    const float* vp = vc + size_t(start + p) * HD;
    if (p + 4 < n) _mm_prefetch(reinterpret_cast<const char*>(vc + size_t(start + p + 4) * HD), _MM_HINT_T0);
    __m256 w = _mm256_set1_ps(scores[p] * inv);
    for (int i = 0; i < NV; ++i) acc[i] = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp + i * 8), acc[i]);
  }
  for (int i = 0; i < NV; ++i) _mm256_storeu_ps(out + i * 8, acc[i]);
}

// ------------------------------------------------------------------ SwiMGLU and MoE
struct LaneMasks {   // byte -> eight all-ones / all-zeros lanes, for 1-bit masks
  alignas(32) uint32_t m[256][8];
  LaneMasks() {
    for (int b = 0; b < 256; ++b)
      for (int i = 0; i < 8; ++i) m[b][i] = (b >> i & 1) ? 0xFFFFFFFFu : 0u;
  }
};
inline const LaneMasks& lane_masks() { static const LaneMasks table; return table; }

// Eight hidden rows [j0, j0+8) of one SwiMGLU for TB tokens:
//   t = sum_m silu(g_m) * (full - g_m),  full = W x,  g_m = (W * M_m) x   (M_m: bit k of row j, mask m)
// `bits` holds, per row, 4 masks of K/8 bytes. out[t][8].
template <class F, int K, int TB>
V0_INLINE void swimglu_rows8(const Mat<F>& W, const uint8_t* bits, int j0, const float* const* xs, float (*out)[8]) {
  const LaneMasks& lm = lane_masks();
  float fullv[TB][8], gv[4][TB][8];
  for (int r = 0; r < 8; ++r) {
    int j = j0 + r;
    prefetch_row<F, K>(W, j + kPrefetchRows);
    const uint8_t* mb = bits + size_t(j) * 4 * (K / 8);
    __m256 full[TB], g[4][TB];
    for (int t = 0; t < TB; ++t) { full[t] = _mm256_setzero_ps(); for (int m = 0; m < 4; ++m) g[m][t] = _mm256_setzero_ps(); }
    for (int b = 0; b < K / 16; ++b) {
      __m256 w[2];
      float s;
      load_block<K>(W, j, b, w[0], w[1], s);
      if constexpr (kScaled<F>) { w[0] = _mm256_mul_ps(w[0], _mm256_set1_ps(s)); w[1] = _mm256_mul_ps(w[1], _mm256_set1_ps(s)); }
      for (int half = 0; half < 2; ++half) {
        int c = b * 2 + half;
        __m256 mk[4];
        for (int m = 0; m < 4; ++m) mk[m] = _mm256_load_ps(reinterpret_cast<const float*>(lm.m[mb[m * (K / 8) + c]]));
        for (int t = 0; t < TB; ++t) {
          __m256 p = _mm256_mul_ps(w[half], _mm256_loadu_ps(xs[t] + c * 8));
          full[t] = _mm256_add_ps(full[t], p);
          for (int m = 0; m < 4; ++m) g[m][t] = _mm256_add_ps(g[m][t], _mm256_and_ps(p, mk[m]));
        }
      }
    }
    for (int t = 0; t < TB; ++t) { fullv[t][r] = hsum(full[t]); for (int m = 0; m < 4; ++m) gv[m][t][r] = hsum(g[m][t]); }
  }
  for (int t = 0; t < TB; ++t) {
    __m256 f = _mm256_loadu_ps(fullv[t]), acc = _mm256_setzero_ps();
    for (int m = 0; m < 4; ++m) {
      __m256 gm = _mm256_loadu_ps(gv[m][t]);
      acc = _mm256_fmadd_ps(silu256(gm), _mm256_sub_ps(f, gm), acc);
    }
    _mm256_storeu_ps(out[t], acc);
  }
}

template <class FW, class FD, int NE>
struct Experts {
  Mat<FW> w[NE];
  Mat<FD> down[NE];
  const uint8_t* bits[NE];
};

// Scratch of one MoE/dense FFN call. Per-thread: lists. Shared: `hidden` [NE][kMaxT][H].
template <int NE, int TOPK>
struct FfnLists {
  int cnt[NE];
  int rows[NE][kMaxT];
  float wts[NE][kMaxT];
  int pick[kMaxT][TOPK > 0 ? TOPK : 1];
};

// Routes tokens (E routed experts, TOPK each) and appends the shared expert (index E) if SHARED.
// E == 0 means a dense FFN: one expert, all tokens, weight 1.
template <int D, int E, int TOPK, int SHARED, int NE>
inline void ffn_route(const Mat<F32>* router, const float* bias, const float* h, int T, float* scratch,
                      FfnLists<NE, TOPK>& L) {
  for (int e = 0; e < NE; ++e) L.cnt[e] = 0;
  if constexpr (E > 0) {
    gemm_rows<F32, D>(*router, 0, E, h, D, T, scratch, E);
    for (int t = 0; t < T; ++t) {
      float s[E], sel[E], total = 0.f;
      bool taken[E] = {};
      for (int e = 0; e < E; ++e) { s[e] = sigmoid1(scratch[t * E + e]); sel[e] = s[e] + bias[e]; }
      for (int k = 0; k < TOPK; ++k) {
        int best = -1;
        for (int e = 0; e < E; ++e)
          if (!taken[e] && (best < 0 || sel[e] > sel[best])) best = e;
        taken[best] = true;
        L.pick[t][k] = best;
        total += s[best];
      }
      total = std::max(total, 1e-9f);
      for (int k = 0; k < TOPK; ++k) {
        int e = L.pick[t][k];
        L.rows[e][L.cnt[e]] = t;
        L.wts[e][L.cnt[e]++] = s[e] / total;
      }
    }
  }
  if constexpr (E == 0 || SHARED) {
    constexpr int last = NE - 1;
    for (int t = 0; t < T; ++t) { L.rows[last][t] = t; L.wts[last][t] = 1.f; }
    L.cnt[last] = T;
  }
}

// Experts for the routed tokens: stage 1 (hidden rows) and stage 2 (down projection, weighted sum
// into out[T][D]). `hidden` is shared scratch [NE][kMaxT][H].
template <class FW, class FD, int D, int H, int NE, int TOPK, class P>
inline void ffn_experts(P& par, const Experts<FW, FD, NE>& X, const FfnLists<NE, TOPK>& L, const float* h, int T,
                        float* hidden, float* out) {
  static_assert(H % 8 == 0 && D % 16 == 0 && H % 16 == 0, "hidden and dim must be multiples of 16");
  constexpr int JB = H / 8;
  int items = 0;
  int first[NE];
  for (int e = 0; e < NE; ++e) { first[e] = items; if (L.cnt[e]) items += JB; }
  par.pfor(items, 1, [&](int it) {
    int e = 0;
    while (e + 1 < NE && !(L.cnt[e] && it >= first[e] && it < first[e] + JB)) ++e;
    int jb = it - first[e];
    for (int i = 0; i < L.cnt[e];) {
      float o[2][8];
      const float* xs[2];
      if (i + 2 <= L.cnt[e]) {
        xs[0] = h + size_t(L.rows[e][i]) * D; xs[1] = h + size_t(L.rows[e][i + 1]) * D;
        swimglu_rows8<FW, D, 2>(X.w[e], X.bits[e], jb * 8, xs, o);
        for (int t = 0; t < 2; ++t) std::memcpy(hidden + (size_t(e) * kMaxT + i + t) * H + jb * 8, o[t], 32);
        i += 2;
      } else {
        xs[0] = h + size_t(L.rows[e][i]) * D;
        swimglu_rows8<FW, D, 1>(X.w[e], X.bits[e], jb * 8, xs, o);
        std::memcpy(hidden + (size_t(e) * kMaxT + i) * H + jb * 8, o[0], 32);
        i += 1;
      }
    }
  });
  par.pfor(D / 8, 1, [&](int db) {
    float acc[kMaxT][8];
    for (int t = 0; t < T; ++t) for (int r = 0; r < 8; ++r) acc[t][r] = 0.f;
    float yb[kMaxT * 8];
    for (int e = 0; e < NE; ++e) {
      if (!L.cnt[e]) continue;
      gemm_rows<FD, H>(X.down[e], db * 8, db * 8 + 8, hidden + size_t(e) * kMaxT * H, H, L.cnt[e], yb, 8, nullptr, db * 8);
      for (int i = 0; i < L.cnt[e]; ++i)
        for (int r = 0; r < 8; ++r) acc[L.rows[e][i]][r] += L.wts[e][i] * yb[i * 8 + r];
    }
    for (int t = 0; t < T; ++t) std::memcpy(out + size_t(t) * D + db * 8, acc[t], 32);
  });
}

}  // namespace v0

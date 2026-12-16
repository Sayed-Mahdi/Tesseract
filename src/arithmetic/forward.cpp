// Sequential FP32 arithmetic hypothesis, independent lanes across observations.
#include <cassert>
#include <cstdint>
#include <immintrin.h>
using U = std::uint16_t;
extern "C" void forward(int m, int d, int t, const float *w, const float *x, U *y) {
    assert((_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST);
    assert(t % 64 == 0 && d <= 1024 && t <= 8192 && m <= 8192);
    const auto one = _mm256_set1_epi32(1);
    const auto mid = _mm256_set1_epi32(0x7fff);
    for (int col = 0; col < t; col += 64) {
        const float *v = x + col * d;
        for (int i = 0; i < m; i++) {
            __m256 a[8];
            for (auto &r : a)
                r = _mm256_setzero_ps();
            for (int j = 0; j < d; j++) {
                const auto h = _mm256_broadcast_ss(w + i * d + j);
                for (int k = 0; k < 8; k++)
                    a[k] = _mm256_fmadd_ps(h, _mm256_loadu_ps(v + 64 * j + 8 * k), a[k]);
            }
            for (int j = 0; j < 8; j++) {
                auto s = _mm256_castps_si256(a[j]);
                auto bits = _mm256_and_si256(_mm256_srli_epi32(s, 16), one);
                auto r =
                    _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(s, mid), bits), 16);
                auto h =
                    _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(y + i * t + col + 8 * j), h);
            }
        }
    }
}

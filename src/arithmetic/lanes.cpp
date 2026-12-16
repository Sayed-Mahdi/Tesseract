// CPU reproduction of one specified scalar tree. All products are exact binary32.
#include <cassert>
#include <immintrin.h>
inline float reduce8(__m256 a) {
    auto x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    auto y = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(y, _mm_shuffle_ps(y, y, 0x55)));
}
extern "C" void stripe8(int v, int d, int t, const float *W, const float *X, float *z) {
    assert(v > 0 && v <= 8192 && d > 0 && d <= 1024 && d % 8 == 0 && t > 0 && t % 8 == 0 &&
           t <= 2048);
    for (int chunk = 0; chunk < v; chunk += 4) {
        for (int j = 0; j < t; j += 8) {
            for (int i = chunk; i < v && i < chunk + 4; i++) {
                __m256 a[8] = {};
                for (int h = 0; h < d; h += 8) {
                    auto w = _mm256_loadu_ps(W + i * d + h);
                    for (int l = 0; l < 8; l++)
                        a[l] = _mm256_fmadd_ps(w, _mm256_loadu_ps(X + (j + l) * d + h), a[l]);
                }
                for (int l = 0; l < 8; l++)
                    z[(j + l) * v + i] = reduce8(a[l]);
            }
        }
    }
}

/**
 * @file ops.cpp
 * @brief Row-wise and elementwise operations.
 */

#include "pissm/ops/ops.hpp"

#include <cmath>

#include "pissm/core/simd.hpp"
#include "pissm/core/threadpool.hpp"

namespace pissm {

    namespace {

        /**
         * @brief RMS-normalizes one row.
         *
         * @param x Input row.
         * @param w Scale weights.
         * @param eps Epsilon.
         * @param d Row length.
         * @param out Output row.
         */
        void rmsnormRow(const float *x, const float *w, float eps, int d, float *out) {
            v8f acc = v8_zero();
            int i = 0;

            for (; i + 8 <= d; i += 8) {
                v8f v = v8_load(x + i);
                acc += v * v;
            }

            float ss = v8_sum(acc);

            for (; i < d; i++) {
                ss += x[i] * x[i];
            }

            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
            const v8f vinv = v8_set1(inv);
            i = 0;

            for (; i + 8 <= d; i += 8) {
                v8_store(out + i, v8_load(x + i) * vinv * v8_load(w + i));
            }

            for (; i < d; i++) {
                out[i] = x[i] * inv * w[i];
            }
        }

    }  // namespace

    void rmsnormRows(const float *x, const float *w, float eps, int T, int d, float *out) {
        auto work = [&](int tid, int nt) {
            int64_t lo, hi;
            splitRange(T, tid, nt, lo, hi);

            for (int64_t t = lo; t < hi; t++) {
                rmsnormRow(x + t * d, w, eps, d, out + t * d);
            }
        };

        if (T < 4) {
            work(0, 1);
            return;
        }

        ThreadPool::instance().run(work);
    }

    void rmsnormSlice(float *x, int T, int64_t ld, int64_t off, int n, float eps) {
        for (int t = 0; t < T; t++) {
            float *p = x + static_cast<int64_t>(t) * ld + off;
            float ss = 0.0f;

            for (int i = 0; i < n; i++) {
                ss += p[i] * p[i];
            }

            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);

            for (int i = 0; i < n; i++) {
                p[i] *= inv;
            }
        }
    }

    void addInPlace(float *dst, const float *src, int64_t n) {
        int64_t i = 0;

        for (; i + 8 <= n; i += 8) {
            v8_store(dst + i, v8_load(dst + i) + v8_load(src + i));
        }

        for (; i < n; i++) {
            dst[i] += src[i];
        }
    }

    void siluMul(const float *gate, const float *up, float *out, int64_t n) {
        int64_t i = 0;

        for (; i + 8 <= n; i += 8) {
            v8_store(out + i, v8_silu(v8_load(gate + i)) * v8_load(up + i));
        }

        for (; i < n; i++) {
            const float g = gate[i];
            out[i] = g / (1.0f + std::exp(-g)) * up[i];
        }
    }

    bool allFinite(const float *x, int64_t n) {
        for (int64_t i = 0; i < n; i++) {
            if (!f32_is_finite_bits(x[i])) {
                return false;
            }
        }

        return true;
    }

}  // namespace pissm

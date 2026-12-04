/**
 * @file selftest.cpp
 * @brief Start-up checks of the compiled kernels against plain references.
 *
 * Covers the dot products, quantization, half-precision conversion, vector math and the thread
 * pool. A mismatch means the library was miscompiled for this CPU or built with unsupported
 * instructions, and the caller should refuse to serve instead of producing wrong output.
 */

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "pissm/core/threadpool.hpp"
#include "pissm/pissm.h"
#include "pissm/quant/dot.hpp"
#include "pissm/quant/quantize.hpp"

namespace pissm {

    namespace {

        uint32_t rng_state = 2463534242u;

        uint32_t rnd(void) {
            rng_state = rng_state * 1664525u + 1013904223u;
            return rng_state >> 8;
        }

        /**
         * @brief Compares floats with a relative and an absolute tolerance.
         *
         * @param a First value.
         * @param b Second value.
         * @param rel Relative tolerance.
         * @param abs_tol Absolute tolerance.
         * @return Non-zero if the values agree.
         */
        int close_enough(float a, float b, float rel, float abs_tol) {
            return fabsf(a - b) <= rel * (fabsf(a) + fabsf(b)) + abs_tol;
        }

        /**
         * @brief Checks every dot-product kernel form against the reference and against each other.
         *
         * @param msg Receives a description of the first failure.
         * @param len Size of msg.
         * @return Zero on success, one on failure.
         */
        int checkDots(char *msg, size_t len) {
            static const int sizes[] = {1, 2, 3, 5, 8, 17};

            for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
                int nb = sizes[s];
                BlockQ8 w8[17];
                BlockQ4 w4[17];
                ActBlock a[4 * 17];

                for (int b = 0; b < nb; b++) {
                    w8[b].d = f32_to_f16(0.02f + (float)(rnd() % 100) / 1000.0f);
                    w4[b].d = f32_to_f16(0.02f + (float)(rnd() % 100) / 1000.0f);

                    for (int i = 0; i < QK; i++) {
                        w8[b].qs[i] = (int8_t)((int)(rnd() % 255) - 127);
                    }

                    for (int j = 0; j < QK / 2; j++) {
                        w4[b].qs[j] = (uint8_t)(rnd() % 256);
                    }
                }

                for (int b = 0; b < 4 * nb; b++) {
                    a[b].d = 0.01f + (float)(rnd() % 100) / 2000.0f;

                    for (int i = 0; i < QK; i++) {
                        a[b].qs[i] = (int8_t)((int)(rnd() % 255) - 127);
                    }
                }

                float o8[4];
                float o4[4];
                float pair0[4];
                float pair1[4];
                dot_q8_r2_4(w8, w8, a, nb, pair0, pair1);

                for (int j = 0; j < 4; j++) {
                    if (pair0[j] != dot_q8_1(w8, a + j * nb, nb) || pair0[j] != pair1[j]) {
                        snprintf(msg, len, "two-row dot product differs from the single-row form");
                        return 1;
                    }
                }

                dot_q8_4(w8, a, nb, o8);
                dot_q4_4(w4, a, nb, o4);

                for (int j = 0; j < 4; j++) {
                    float r8 = dot_q8_ref(w8, a + j * nb, nb);
                    float r4 = dot_q4_ref(w4, a + j * nb, nb);
                    float s8 = dot_q8_1(w8, a + j * nb, nb);
                    float s4 = dot_q4_1(w4, a + j * nb, nb);

                    if (!close_enough(o8[j], r8, 1e-4f, 1e-3f) ||
                        !close_enough(s8, r8, 1e-4f, 1e-3f)) {
                        snprintf(msg, len, "q8 dot product differs from the reference (nb=%d)", nb);
                        return 1;
                    }

                    if (!close_enough(o4[j], r4, 1e-4f, 1e-3f) ||
                        !close_enough(s4, r4, 1e-4f, 1e-3f)) {
                        snprintf(msg, len, "q4 dot product differs from the reference (nb=%d)", nb);
                        return 1;
                    }

                    if (o8[j] != s8 || o4[j] != s4) {
                        snprintf(msg, len, "tiled and single dot products differ (nb=%d)", nb);
                        return 1;
                    }
                }
            }

            return 0;
        }

        /**
         * @brief Checks the quantize and dequantize round trips stay within half a step.
         *
         * @param msg Receives a description of the first failure.
         * @param len Size of msg.
         * @return Zero on success, one on failure.
         */
        int checkQuantization(char *msg, size_t len) {
            float x[QK * 4];
            float y[QK * 4];
            BlockQ8 q8[4];
            BlockQ4 q4[4];

            for (int i = 0; i < QK * 4; i++) {
                x[i] = ((float)(rnd() % 20001) - 10000.0f) / 5000.0f;
            }

            quantizeQ8(x, QK * 4, q8);
            dequantizeQ8(q8, QK * 4, y);

            for (int b = 0; b < 4; b++) {
                float amax = 0.0f;

                for (int i = 0; i < QK; i++) {
                    amax = fmaxf(amax, fabsf(x[b * QK + i]));
                }

                for (int i = 0; i < QK; i++) {
                    if (fabsf(x[b * QK + i] - y[b * QK + i]) > amax / 127.0f * 0.51f + 1e-6f) {
                        snprintf(msg, len, "q8 quantization error out of bounds");
                        return 1;
                    }
                }
            }

            quantizeQ4(x, QK * 4, q4);
            dequantizeQ4(q4, QK * 4, y);

            for (int b = 0; b < 4; b++) {
                float amax = 0.0f;

                for (int i = 0; i < QK; i++) {
                    amax = fmaxf(amax, fabsf(x[b * QK + i]));
                }

                for (int i = 0; i < QK; i++) {
                    if (fabsf(x[b * QK + i] - y[b * QK + i]) > amax / 8.0f * 1.01f + 1e-6f) {
                        snprintf(msg, len, "q4 quantization error out of bounds");
                        return 1;
                    }
                }
            }

            return 0;
        }

        /**
         * @brief Checks hardware half-precision conversion against the software reference.
         *
         * @param msg Receives a description of the first failure.
         * @param len Size of msg.
         * @return Zero on success, one on failure.
         */
        int checkHalf(char *msg, size_t len) {
            static const float values[] = {0.0f,    1.0f,    -2.5f,    0.1f,      65504.0f,
                                           6.1e-5f, 1.0e-7f, -3.0e-6f, 1234.567f, 0.333333f};
            for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
                uint16_t soft = f32_to_f16_soft(values[i]);
                uint16_t fast = f32_to_f16(values[i]);

                if (soft != fast || f16_to_f32(fast) != f16_to_f32_soft(soft)) {
                    snprintf(msg, len, "half-precision conversion differs from the reference (%g)",
                             (double)values[i]);
                    return 1;
                }
            }

            return 0;
        }

        /**
         * @brief Checks the vector exp, softplus and SiLU against the standard library.
         *
         * @param msg Receives a description of the first failure.
         * @param len Size of msg.
         * @return Zero on success, one on failure.
         */
        int checkVectorMath(char *msg, size_t len) {
            for (float x = -20.0f; x <= 20.0f; x += 0.37f) {
                v8f in = v8_set1(x);
                float e = v8_exp(in)[3];
                float sp = v8_softplus(in)[5];
                float si = v8_silu(in)[7];

                if (!close_enough(e, expf(x), 2e-6f, 1e-30f)) {
                    snprintf(msg, len, "vector exp differs from expf at %g", (double)x);
                    return 1;
                }

                if (!close_enough(sp, log1pf(expf(x)), 2e-5f, 1e-7f)) {
                    snprintf(msg, len, "vector softplus differs from the reference at %g",
                             (double)x);
                    return 1;
                }

                if (!close_enough(si, x / (1.0f + expf(-x)), 2e-5f, 1e-7f)) {
                    snprintf(msg, len, "vector silu differs from the reference at %g", (double)x);
                    return 1;
                }
            }

            return 0;
        }

        std::atomic<int> poolHits[kMaxThreads];

        /**
         * @brief Checks that every pool thread runs in every parallel region.
         *
         * @param msg Receives a description of the first failure.
         * @param len Size of msg.
         * @return Zero on success, one on failure.
         */
        int checkPool(char *msg, size_t len) {
            ThreadPool &pool = ThreadPool::instance();
            const int nt = pool.size();

            for (auto &h : poolHits) {
                h.store(0);
            }

            for (int round = 0; round < 50; round++) {
                pool.run([](int tid, int) { poolHits[tid].fetch_add(1); });
            }

            for (int i = 0; i < nt; i++) {
                if (poolHits[i].load() != 50) {
                    std::snprintf(msg, len, "thread pool did not run every thread on every region");
                    return 1;
                }
            }

            return 0;
        }

    }  // namespace

}  // namespace pissm

/** @brief Implements pissm_selftest(): runs every check and reports the first failure. */
extern "C" PISSM_API int pissm_selftest(char *msg, size_t msg_len) {
    using namespace pissm;
    char local[160] = "";
    char *out = (msg != NULL && msg_len > 0) ? msg : local;
    size_t len = (msg != NULL && msg_len > 0) ? msg_len : sizeof(local);
    out[0] = '\0';
    int failures = 0;
    failures += checkDots(out, len);

    if (!failures) {
        failures += checkQuantization(out, len);
    }

    if (!failures) {
        failures += checkHalf(out, len);
    }

    if (!failures) {
        failures += checkVectorMath(out, len);
    }

    if (!failures) {
        failures += checkPool(out, len);
    }

    return failures;
}

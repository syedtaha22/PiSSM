/**
 * @file dot_kernels_test.cpp
 *
 * Checks the selected dot-product kernel set against the portable reference
 * on random blocks: both activation forms, both weight formats, odd and
 * even block counts, extreme values, and agreement between the one- and
 * four-activation forms. Built three ways by the test suite: native
 * (AVX2 on x86), generic, and NEON through the intrinsics emulation.
 *
 * Exit status is zero when every check passes.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>

#ifdef PISSM_DOT_FORCE_NEON
#include "neon_shim.hpp"
#endif

#include "pissm/quant/dot.hpp"

using namespace pissm;

static uint32_t rng_state = 12345u;

static uint32_t rnd(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}

static void fill_weights_q8(BlockQ8 *w, int nb, int extreme) {
    for (int b = 0; b < nb; b++) {
        w[b].d = f32_to_f16(0.01f + (float)(rnd() % 1000) / 1.0e4f);

        for (int i = 0; i < QK; i++) {
            int q = extreme ? (rnd() & 1 ? 127 : -127) : (int)(rnd() % 255) - 127;
            w[b].qs[i] = (int8_t)q;
        }
    }
}

static void fill_weights_q4(BlockQ4 *w, int nb, int extreme) {
    for (int b = 0; b < nb; b++) {
        w[b].d = f32_to_f16(0.01f + (float)(rnd() % 1000) / 1.0e4f);

        for (int j = 0; j < QK / 2; j++) {
            unsigned lo = extreme ? (rnd() & 1 ? 0u : 15u) : rnd() % 16;
            unsigned hi = extreme ? (rnd() & 1 ? 0u : 15u) : rnd() % 16;
            w[b].qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void fill_acts(ActBlock *a, int n, int extreme) {
    for (int b = 0; b < n; b++) {
        a[b].d = 0.005f + (float)(rnd() % 1000) / 2.0e4f;

        for (int i = 0; i < QK; i++) {
            int q = extreme ? (rnd() & 1 ? 127 : -127) : (int)(rnd() % 255) - 127;
            a[b].qs[i] = (int8_t)q;
        }
    }
}

static int close_enough(float a, float b) {
    float tol = 1e-4f * (std::fabs(a) + std::fabs(b)) + 1e-3f;
    return std::fabs(a - b) <= tol;
}

int main(void) {
    int failures = 0;

    for (int nb = 1; nb <= 9; nb++) {
        for (int extreme = 0; extreme < 2; extreme++) {
            BlockQ8 *w8 = static_cast<BlockQ8 *>(malloc(sizeof(BlockQ8) * nb));
            BlockQ4 *w4 = static_cast<BlockQ4 *>(malloc(sizeof(BlockQ4) * nb));
            ActBlock *a = static_cast<ActBlock *>(malloc(sizeof(ActBlock) * nb * 4));
            fill_weights_q8(w8, nb, extreme);
            fill_weights_q4(w4, nb, extreme);
            fill_acts(a, nb * 4, extreme);

            float out8[4];
            float out4[4];
            float pair0[4];
            float pair1[4];
            dot_q8_r2_4(w8, w8, a, nb, pair0, pair1);

            for (int j = 0; j < 4; j++) {
                if (pair0[j] != dot_q8_1(w8, a + j * nb, nb) || pair1[j] != pair0[j]) {
                    printf("two-row form differs nb=%d j=%d\n", nb, j);
                    failures++;
                }
            }

            dot_q8_4(w8, a, nb, out8);
            dot_q4_4(w4, a, nb, out4);

            for (int j = 0; j < 4; j++) {
                float ref8 = dot_q8_ref(w8, a + j * nb, nb);
                float ref4 = dot_q4_ref(w4, a + j * nb, nb);
                float one8 = dot_q8_1(w8, a + j * nb, nb);
                float one4 = dot_q4_1(w4, a + j * nb, nb);

                if (!close_enough(out8[j], ref8) || !close_enough(one8, ref8)) {
                    printf("q8 mismatch nb=%d j=%d tiled=%g single=%g ref=%g\n", nb, j, out8[j],
                           one8, ref8);
                    failures++;
                }

                if (!close_enough(out4[j], ref4) || !close_enough(one4, ref4)) {
                    printf("q4 mismatch nb=%d j=%d tiled=%g single=%g ref=%g\n", nb, j, out4[j],
                           one4, ref4);
                    failures++;
                }

                if (out8[j] != one8 || out4[j] != one4) {
                    printf("tiled and single forms differ nb=%d j=%d (q8 %g %g, q4 %g %g)\n", nb, j,
                           out8[j], one8, out4[j], one4);
                    failures++;
                }
            }

            free(w8);
            free(w4);
            free(a);
        }
    }

    printf(failures ? "FAILED: %d\n" : "all checks passed\n", failures);
    return failures != 0;
}

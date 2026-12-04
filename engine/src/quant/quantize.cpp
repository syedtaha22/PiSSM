/**
 * @file quantize.cpp
 * @brief Block quantization of weights and activations.
 */

#include "pissm/quant/quantize.hpp"

#include <cmath>
#include <cstring>

#include "pissm/core/simd.hpp"

namespace pissm {

    /** @brief Quantizes one block of 32 floats to Q8. */
    static void quantizeBlockQ8(const float *x, BlockQ8 *out) {
        float amax = 0.0f;

        for (int i = 0; i < QK; i++) {
            float a = std::fabs(x[i]);
            amax = a > amax ? a : amax;
        }

        uint16_t dh = f32_to_f16(amax / 127.0f);
        float d = f16_to_f32(dh);
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        out->d = dh;

        for (int i = 0; i < QK; i++) {
            int q = (int)std::lrint(x[i] * id);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            out->qs[i] = (int8_t)q;
        }
    }

    /** @brief Quantizes one block of 32 floats to Q4. */
    static void quantizeBlockQ4(const float *x, BlockQ4 *out) {
        float amax = 0.0f;
        float mx = 0.0f;

        for (int i = 0; i < QK; i++) {
            float a = std::fabs(x[i]);

            if (a > amax) {
                amax = a;
                mx = x[i];
            }
        }

        uint16_t dh = f32_to_f16(mx / -8.0f);
        float d = f16_to_f32(dh);
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        out->d = dh;

        for (int j = 0; j < QK / 2; j++) {
            int a = (int)(x[j] * id + 8.5f);
            int b = (int)(x[j + QK / 2] * id + 8.5f);
            a = a < 0 ? 0 : (a > 15 ? 15 : a);
            b = b < 0 ? 0 : (b > 15 ? 15 : b);
            out->qs[j] = (uint8_t)(a | (b << 4));
        }
    }

    void quantizeQ8(const float *x, int64_t n, BlockQ8 *out) {
        BlockQ8 *o = out;

        for (int64_t b = 0; b < n / QK; b++) {
            quantizeBlockQ8(x + b * QK, o + b);
        }
    }

    void dequantizeQ8(const BlockQ8 *in, int64_t n, float *out) {
        const BlockQ8 *b = in;

        for (int64_t i = 0; i < n / QK; i++) {
            float d = f16_to_f32(b[i].d);

            for (int j = 0; j < QK; j++) {
                out[i * QK + j] = d * (float)b[i].qs[j];
            }
        }
    }

    void quantizeQ4(const float *x, int64_t n, BlockQ4 *out) {
        BlockQ4 *o = out;

        for (int64_t b = 0; b < n / QK; b++) {
            quantizeBlockQ4(x + b * QK, o + b);
        }
    }

    void dequantizeQ4(const BlockQ4 *in, int64_t n, float *out) {
        const BlockQ4 *b = in;

        for (int64_t i = 0; i < n / QK; i++) {
            float d = f16_to_f32(b[i].d);

            for (int j = 0; j < QK / 2; j++) {
                out[i * QK + j] = d * (float)((int)(b[i].qs[j] & 0x0F) - 8);
                out[i * QK + j + QK / 2] = d * (float)((int)(b[i].qs[j] >> 4) - 8);
            }
        }
    }

    /* --- activation quantization ------------------------------------------- */

    /** @brief Eight signed bytes, the unit of the vectorized activation quantizer. */
    using v8c = int8_t __attribute__((vector_size(8)));

    /** @brief Quantizes one block of 32 activations to int8 with a per-block scale. */
    static inline void quantizeActBlock(const float *x, ActBlock *out) {
        v8f a0 = v8_load(x);
        v8f a1 = v8_load(x + 8);
        v8f a2 = v8_load(x + 16);
        v8f a3 = v8_load(x + 24);
        v8f m = v8_max(v8_max(v8_abs(a0), v8_abs(a1)), v8_max(v8_abs(a2), v8_abs(a3)));
        float amax = 0.0f;

        for (int i = 0; i < 8; i++) {
            amax = m[i] > amax ? m[i] : amax;
        }

        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        out->d = d;
        const v8f vid = v8_set1(id);
        const v8f magic = v8_set1(12582912.0f);
        v8f src[4] = {a0, a1, a2, a3};

        for (int k = 0; k < 4; k++) {
            v8f r = (src[k] * vid + magic) - magic;
            v8i qi = __builtin_convertvector(r, v8i);
            v8c c = __builtin_convertvector(qi, v8c);
            memcpy(out->qs + k * 8, &c, 8);
        }
    }

    void quantizeActivations(const float *x, int64_t ldx, int T, int64_t cols, ActBlock *out) {
        int64_t nb = cols / QK;

        for (int t = 0; t < T; t++) {
            const float *row = x + (int64_t)t * ldx;
            ActBlock *o = out + (int64_t)t * nb;

            for (int64_t b = 0; b < nb; b++) {
                quantizeActBlock(row + b * QK, o + b);
            }
        }
    }

}  // namespace pissm

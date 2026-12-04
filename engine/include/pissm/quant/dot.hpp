/**
 * @file dot.hpp
 * @brief Integer dot products between quantized weight rows and quantized activation rows.
 *
 * Each kernel exists in a one-activation form (decode), a four-activation form (prefill) that
 * loads and unpacks every weight block once and reuses it for four activation rows, and a
 * two-row form that also shares the activation loads. All forms accumulate in the same order,
 * so a token's result does not depend on how many tokens share its call.
 *
 * Kernel sets: AVX2 (maddubs), NEON (sdot, or widening multiplies without the dot-product
 * extension) and a plain reference that is always compiled. Defining PISSM_DOT_FORCE_NEON
 * selects the NEON set on any host, so the NEON code can be checked against an intrinsics
 * emulation. PISSM_DOT_FORCE_GENERIC selects the reference set.
 */

#ifndef PISSM_QUANT_DOT_HPP
#define PISSM_QUANT_DOT_HPP

#include "pissm/core/simd.hpp"
#include "pissm/quant/formats.hpp"

namespace pissm {

    /**
     * @brief Reference Q8 dot product.
     *
     * @param w Weight blocks of one row.
     * @param a Activation blocks.
     * @param nb Blocks per row.
     * @return The dot product.
     */
    inline float dot_q8_ref(const BlockQ8 *w, const ActBlock *a, int nb) {
        float sum = 0.0f;

        for (int b = 0; b < nb; b++) {
            int s = 0;

            for (int i = 0; i < QK; i++) {
                s += (int)w[b].qs[i] * (int)a[b].qs[i];
            }

            sum += (float)s * f16_to_f32(w[b].d) * a[b].d;
        }

        return sum;
    }

    /**
     * @brief Reference Q4 dot product.
     *
     * @param w Weight blocks of one row.
     * @param a Activation blocks.
     * @param nb Blocks per row.
     * @return The dot product.
     */
    inline float dot_q4_ref(const BlockQ4 *w, const ActBlock *a, int nb) {
        float sum = 0.0f;

        for (int b = 0; b < nb; b++) {
            int s = 0;

            for (int j = 0; j < QK / 2; j++) {
                s += ((int)(w[b].qs[j] & 0x0F) - 8) * (int)a[b].qs[j];
                s += ((int)(w[b].qs[j] >> 4) - 8) * (int)a[b].qs[j + QK / 2];
            }

            sum += (float)s * f16_to_f32(w[b].d) * a[b].d;
        }

        return sum;
    }

#if defined(PISSM_DOT_FORCE_NEON) || (defined(__aarch64__) && !defined(PISSM_DOT_FORCE_GENERIC))
#define PISSM_DOT_NEON 1
#elif defined(__AVX2__) && !defined(PISSM_DOT_FORCE_GENERIC)
#define PISSM_DOT_AVX2 1
#endif

#if defined(PISSM_DOT_AVX2)

    /** @brief int32 partial sums of one 32-value block (AVX2). */
    inline __m256i avx_block_dot(__m256i aw, __m256i qw, const int8_t *a) {
        __m256i qa = _mm256_loadu_si256((const __m256i *)a);
        __m256i sa = _mm256_sign_epi8(qa, qw);
        return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), _mm256_set1_epi16(1));
    }

    /** @brief Expands 16 packed bytes to 32 signed values in [-8, 7] (AVX2). */
    inline __m256i avx_unpack_q4(const uint8_t *qs) {
        __m128i raw = _mm_loadu_si128((const __m128i *)qs);
        __m128i mask = _mm_set1_epi8(0x0F);
        __m128i lo = _mm_and_si128(raw, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
        __m256i both = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        return _mm256_sub_epi8(both, _mm256_set1_epi8(8));
    }

    /**
     * @brief Q8 dot product of one weight row and one activation row.
     *
     * @param w Weight blocks.
     * @param a Activation blocks.
     * @param nb Blocks per row.
     * @return The dot product.
     */
    inline float dot_q8_1(const BlockQ8 *w, const ActBlock *a, int nb) {
        __m256 acc = _mm256_setzero_ps();

        for (int b = 0; b < nb; b++) {
            __m256i qw = _mm256_loadu_si256((const __m256i *)w[b].qs);
            __m256i p = avx_block_dot(_mm256_sign_epi8(qw, qw), qw, a[b].qs);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p),
                                  _mm256_set1_ps(f16_to_f32(w[b].d) * a[b].d), acc);
        }

        return v8_sum((v8f)acc);
    }

    /**
     * @brief Q4 dot product of one weight row and one activation row.
     *
     * @param w Weight blocks.
     * @param a Activation blocks.
     * @param nb Blocks per row.
     * @return The dot product.
     */
    inline float dot_q4_1(const BlockQ4 *w, const ActBlock *a, int nb) {
        __m256 acc = _mm256_setzero_ps();

        for (int b = 0; b < nb; b++) {
            __m256i qw = avx_unpack_q4(w[b].qs);
            __m256i p = avx_block_dot(_mm256_sign_epi8(qw, qw), qw, a[b].qs);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p),
                                  _mm256_set1_ps(f16_to_f32(w[b].d) * a[b].d), acc);
        }

        return v8_sum((v8f)acc);
    }

    /* Four activation rows at once. Row j of the activations starts at a + j * nb. */

    /**
     * @brief Q8 dot products of one weight row against four activation rows.
     *
     * @param w Weight blocks.
     * @param a Activation blocks, row j starting at a + j * nb.
     * @param nb Blocks per row.
     * @param out Receives the four results.
     */
    inline void dot_q8_4(const BlockQ8 *w, const ActBlock *a, int nb, float out[4]) {
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                         _mm256_setzero_ps()};
        for (int b = 0; b < nb; b++) {
            __m256i qw = _mm256_loadu_si256((const __m256i *)w[b].qs);
            __m256i aw = _mm256_sign_epi8(qw, qw);
            float ws = f16_to_f32(w[b].d);

            for (int j = 0; j < 4; j++) {
                const ActBlock *ab = a + (int64_t)j * nb + b;
                __m256i p = avx_block_dot(aw, qw, ab->qs);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ws * ab->d), acc[j]);
            }
        }

        for (int j = 0; j < 4; j++) {
            out[j] = v8_sum((v8f)acc[j]);
        }
    }

    /**
     * @brief Q4 dot products of one weight row against four activation rows.
     *
     * @param w Weight blocks.
     * @param a Activation blocks, row j starting at a + j * nb.
     * @param nb Blocks per row.
     * @param out Receives the four results.
     */
    inline void dot_q4_4(const BlockQ4 *w, const ActBlock *a, int nb, float out[4]) {
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                         _mm256_setzero_ps()};
        for (int b = 0; b < nb; b++) {
            __m256i qw = avx_unpack_q4(w[b].qs);
            __m256i aw = _mm256_sign_epi8(qw, qw);
            float ws = f16_to_f32(w[b].d);

            for (int j = 0; j < 4; j++) {
                const ActBlock *ab = a + (int64_t)j * nb + b;
                __m256i p = avx_block_dot(aw, qw, ab->qs);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ws * ab->d), acc[j]);
            }
        }

        for (int j = 0; j < 4; j++) {
            out[j] = v8_sum((v8f)acc[j]);
        }
    }

    /**
     * @brief Q8 dot products of two weight rows against four activation rows.
     *
     * @param w0 First weight row.
     * @param w1 Second weight row.
     * @param a Activation blocks, row j starting at a + j * nb.
     * @param nb Blocks per row.
     * @param out0 Receives the results for w0.
     * @param out1 Receives the results for w1.
     */
    inline void dot_q8_r2_4(const BlockQ8 *w0, const BlockQ8 *w1, const ActBlock *a, int nb,
                            float out0[4], float out1[4]) {
        __m256 acc0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                          _mm256_setzero_ps()};
        __m256 acc1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                          _mm256_setzero_ps()};
        for (int b = 0; b < nb; b++) {
            __m256i q0 = _mm256_loadu_si256((const __m256i *)w0[b].qs);
            __m256i q1 = _mm256_loadu_si256((const __m256i *)w1[b].qs);
            __m256i a0 = _mm256_sign_epi8(q0, q0);
            __m256i a1 = _mm256_sign_epi8(q1, q1);
            float s0 = f16_to_f32(w0[b].d);
            float s1 = f16_to_f32(w1[b].d);

            for (int j = 0; j < 4; j++) {
                const ActBlock *ab = a + (int64_t)j * nb + b;
                __m256i qa = _mm256_loadu_si256((const __m256i *)ab->qs);
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(qa, q0)),
                                               _mm256_set1_epi16(1));
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(qa, q1)),
                                               _mm256_set1_epi16(1));
                acc0[j] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0 * ab->d), acc0[j]);
                acc1[j] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1 * ab->d), acc1[j]);
            }
        }

        for (int j = 0; j < 4; j++) {
            out0[j] = v8_sum((v8f)acc0[j]);
            out1[j] = v8_sum((v8f)acc1[j]);
        }
    }

#elif defined(PISSM_DOT_NEON)

    /** @brief int32 partial sums of 32 weight values against 32 activations (NEON). */
    inline int32x4_t neon_block_dot(int8x16_t w0, int8x16_t w1, const int8_t *a) {
        int8x16_t a0 = vld1q_s8(a);
        int8x16_t a1 = vld1q_s8(a + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t p = vdupq_n_s32(0);
        p = vdotq_s32(p, w0, a0);
        p = vdotq_s32(p, w1, a1);
        return p;
#else
        int16x8_t m0 = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
        int16x8_t m1 = vmull_s8(vget_high_s8(w0), vget_high_s8(a0));
        int16x8_t m2 = vmull_s8(vget_low_s8(w1), vget_low_s8(a1));
        int16x8_t m3 = vmull_s8(vget_high_s8(w1), vget_high_s8(a1));
        int32x4_t p = vpaddlq_s16(m0);
        p = vpadalq_s16(p, m1);
        p = vpadalq_s16(p, m2);
        p = vpadalq_s16(p, m3);
        return p;
#endif
    }

    /** @brief Expands 16 packed bytes to two vectors of signed values (NEON). */
    inline void neon_unpack_q4(const uint8_t *qs, int8x16_t *lo, int8x16_t *hi) {
        uint8x16_t raw = vld1q_u8(qs);
        *lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
        *hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));
    }

    inline float dot_q8_1(const BlockQ8 *w, const ActBlock *a, int nb) {
        float32x4_t acc = vdupq_n_f32(0.0f);

        for (int b = 0; b < nb; b++) {
            int32x4_t p = neon_block_dot(vld1q_s8(w[b].qs), vld1q_s8(w[b].qs + 16), a[b].qs);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), f16_to_f32(w[b].d) * a[b].d);
        }

        return vaddvq_f32(acc);
    }

    inline float dot_q4_1(const BlockQ4 *w, const ActBlock *a, int nb) {
        float32x4_t acc = vdupq_n_f32(0.0f);

        for (int b = 0; b < nb; b++) {
            int8x16_t lo, hi;
            neon_unpack_q4(w[b].qs, &lo, &hi);
            int32x4_t p = neon_block_dot(lo, hi, a[b].qs);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), f16_to_f32(w[b].d) * a[b].d);
        }

        return vaddvq_f32(acc);
    }

    inline void dot_q8_4(const BlockQ8 *w, const ActBlock *a, int nb, float out[4]) {
        float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f)};
        for (int b = 0; b < nb; b++) {
            int8x16_t w0 = vld1q_s8(w[b].qs);
            int8x16_t w1 = vld1q_s8(w[b].qs + 16);
            float ws = f16_to_f32(w[b].d);

            for (int j = 0; j < 4; j++) {
                const ActBlock *ab = a + (int64_t)j * nb + b;
                acc[j] =
                    vmlaq_n_f32(acc[j], vcvtq_f32_s32(neon_block_dot(w0, w1, ab->qs)), ws * ab->d);
            }
        }

        for (int j = 0; j < 4; j++) {
            out[j] = vaddvq_f32(acc[j]);
        }
    }

    inline void dot_q4_4(const BlockQ4 *w, const ActBlock *a, int nb, float out[4]) {
        float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f)};
        for (int b = 0; b < nb; b++) {
            int8x16_t w0, w1;
            neon_unpack_q4(w[b].qs, &w0, &w1);
            float ws = f16_to_f32(w[b].d);

            for (int j = 0; j < 4; j++) {
                const ActBlock *ab = a + (int64_t)j * nb + b;
                acc[j] =
                    vmlaq_n_f32(acc[j], vcvtq_f32_s32(neon_block_dot(w0, w1, ab->qs)), ws * ab->d);
            }
        }

        for (int j = 0; j < 4; j++) {
            out[j] = vaddvq_f32(acc[j]);
        }
    }

#else

    /**
     * @brief Portable one-row Q8 dot product, see dot_q8_ref().
     *
     * @param w Weight blocks of one row.
     * @param a Quantized activation blocks.
     * @param nb Number of blocks.
     * @return The dot product.
     */
    inline float dot_q8_1(const BlockQ8 *w, const ActBlock *a, int nb) {
        return dot_q8_ref(w, a, nb);
    }

    /**
     * @brief Portable one-row Q4 dot product, see dot_q4_ref().
     *
     * @param w Weight blocks of one row.
     * @param a Quantized activation blocks.
     * @param nb Number of blocks.
     * @return The dot product.
     */
    inline float dot_q4_1(const BlockQ4 *w, const ActBlock *a, int nb) {
        return dot_q4_ref(w, a, nb);
    }

    /**
     * @brief Portable Q8 dot product of one weight row with four activation rows.
     *
     * @param w Weight blocks of one row.
     * @param a Four activation rows of nb blocks each, one after the other.
     * @param nb Number of blocks per row.
     * @param out Receives the four dot products.
     */
    inline void dot_q8_4(const BlockQ8 *w, const ActBlock *a, int nb, float out[4]) {
        for (int j = 0; j < 4; j++) {
            out[j] = dot_q8_ref(w, a + (int64_t)j * nb, nb);
        }
    }

    /**
     * @brief Portable Q4 dot product of one weight row with four activation rows.
     *
     * @param w Weight blocks of one row.
     * @param a Four activation rows of nb blocks each, one after the other.
     * @param nb Number of blocks per row.
     * @param out Receives the four dot products.
     */
    inline void dot_q4_4(const BlockQ4 *w, const ActBlock *a, int nb, float out[4]) {
        for (int j = 0; j < 4; j++) {
            out[j] = dot_q4_ref(w, a + (int64_t)j * nb, nb);
        }
    }

#endif

#if !defined(PISSM_DOT_AVX2)
    /**
     * @brief Portable Q8 dot product of two weight rows with four activation rows.
     *
     * @param w0 First weight row.
     * @param w1 Second weight row.
     * @param a Four activation rows of nb blocks each, one after the other.
     * @param nb Number of blocks per row.
     * @param out0 Receives the four products of the first row.
     * @param out1 Receives the four products of the second row.
     */
    inline void dot_q8_r2_4(const BlockQ8 *w0, const BlockQ8 *w1, const ActBlock *a, int nb,
                            float out0[4], float out1[4]) {
        dot_q8_4(w0, a, nb, out0);
        dot_q8_4(w1, a, nb, out1);
    }
#endif

}  // namespace pissm

#endif  // PISSM_QUANT_DOT_HPP

/**
 * @file simd.hpp
 * @brief Portable vector types and math built on GCC vector extensions.
 *
 * The same source lowers to AVX2 on x86 and to NEON on aarch64. The integer dot products
 * that dominate the run time live in quant/dot.hpp with explicit intrinsics.
 */

#ifndef PISSM_CORE_SIMD_HPP
#define PISSM_CORE_SIMD_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pissm {

    /** @brief Eight packed floats. Lowers to one AVX2 register or two NEON registers. */
    using v8f = float __attribute__((vector_size(32)));
    /** @brief Eight floats with no alignment requirement, used for loads and stores. */
    using v8fu = float __attribute__((vector_size(32), aligned(4)));
    /** @brief Eight 32-bit integers, also the type of vector comparison masks. */
    using v8i = int32_t __attribute__((vector_size(32)));

    /** @brief Lanes in a ::v8f. */
    constexpr int VW = 8;

    /**
     * @brief Broadcasts a scalar to all lanes.
     *
     * @param x The value.
     * @return A vector with every lane equal to x.
     */
    inline v8f v8_set1(float x) {
        return v8f{x, x, x, x, x, x, x, x};
    }

    /** @brief Returns a vector of zeros. */
    inline v8f v8_zero(void) {
        return v8_set1(0.0f);
    }

    /**
     * @brief Loads eight floats from memory with no alignment requirement.
     *
     * @param p Source address.
     * @return The loaded vector.
     */
    inline v8f v8_load(const float *p) {
        return *reinterpret_cast<const v8fu *>(p);
    }

    /**
     * @brief Stores eight floats with no alignment requirement.
     *
     * @param p Destination address.
     * @param v The vector to store.
     */
    inline void v8_store(float *p, v8f v) {
        *reinterpret_cast<v8fu *>(p) = v;
    }

    /**
     * @brief Sums the lanes in a fixed order, so results are reproducible.
     *
     * @param v The vector.
     * @return The horizontal sum.
     */
    inline float v8_sum(v8f v) {
        return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
    }

    /**
     * @brief Selects lanes by mask.
     *
     * @param mask Lanes holding all ones take a, lanes holding zero take b.
     * @param a Value for set lanes.
     * @param b Value for clear lanes.
     * @return The merged vector.
     */
    inline v8f v8_select(v8i mask, v8f a, v8f b) {
        return v8f(((v8i)a & mask) | ((v8i)b & ~mask));
    }

    /** @brief Lane-wise maximum. */
    inline v8f v8_max(v8f a, v8f b) {
        return v8_select(a > b, a, b);
    }

    /** @brief Lane-wise minimum. */
    inline v8f v8_min(v8f a, v8f b) {
        return v8_select(a < b, a, b);
    }

    /** @brief Lane-wise absolute value, by clearing the sign bit. */
    inline v8f v8_abs(v8f a) {
        return v8f((v8i)a & 0x7FFFFFFF);
    }

    /* --- half precision ---------------------------------------------------- */

    /**
     * @brief Converts half to single precision in software, with subnormal support.
     *
     * @param h IEEE half-precision bit pattern.
     * @return The value as a float.
     */
    inline float f16_to_f32_soft(uint16_t h) {
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t man = h & 0x3FFu;
        uint32_t bits;

        if (exp == 0) {
            if (man == 0) {
                bits = sign;
            } else {
                int e = -1;

                do {
                    e++;
                    man <<= 1;
                } while ((man & 0x400u) == 0);
                man &= 0x3FFu;
                bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
            }
        } else if (exp == 0x1F) {
            bits = sign | 0x7F800000u | (man << 13);
        } else {
            bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
        }

        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    /**
     * @brief Converts single to half precision in software, rounding to nearest even.
     *
     * @param f The value.
     * @return IEEE half-precision bit pattern.
     */
    inline uint16_t f32_to_f16_soft(float f) {
        uint32_t x;
        std::memcpy(&x, &f, 4);
        uint32_t sign = (x >> 16) & 0x8000u;
        int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t man = x & 0x7FFFFFu;

        if (((x >> 23) & 0xFFu) == 0xFFu) {
            return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0));
        }

        if (exp >= 0x1F) {
            return (uint16_t)(sign | 0x7C00u);
        }

        if (exp <= 0) {
            if (exp < -10) {
                return (uint16_t)sign;
            }

            man |= 0x800000u;
            uint32_t shift = (uint32_t)(14 - exp);
            uint32_t half = man >> shift;
            uint32_t rem = man & ((1u << shift) - 1u);
            uint32_t mid = 1u << (shift - 1);

            if (rem > mid || (rem == mid && (half & 1u))) {
                half++;
            }

            return (uint16_t)(sign | half);
        }

        uint32_t half = ((uint32_t)exp << 10) | (man >> 13);
        uint32_t rem = man & 0x1FFFu;

        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
            half++;
        }

        return (uint16_t)(sign | half);
    }

    /**
     * @brief Converts half to single precision, using hardware when the target has it.
     *
     * @param h IEEE half-precision bit pattern.
     * @return The value as a float.
     */
    inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
        return _cvtsh_ss(h);
#elif defined(__aarch64__)
        __fp16 v;
        std::memcpy(&v, &h, 2);
        return (float)v;
#else
        return f16_to_f32_soft(h);
#endif
    }

    /**
     * @brief Converts single to half precision, using hardware when the target has it.
     *
     * @param f The value.
     * @return IEEE half-precision bit pattern.
     */
    inline uint16_t f32_to_f16(float f) {
#if defined(__F16C__)
        return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#elif defined(__aarch64__)
        __fp16 v = (__fp16)f;
        uint16_t h;
        std::memcpy(&h, &v, 2);
        return h;
#else
        return f32_to_f16_soft(f);
#endif
    }

    /**
     * @brief Converts a bfloat16 bit pattern to float.
     *
     * @param h The bfloat16 bits.
     * @return The value as a float.
     */
    inline float bf16_to_f32(uint16_t h) {
        uint32_t u = (uint32_t)h << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    /**
     * @brief Loads and converts eight half-precision values.
     *
     * @param p Source address of eight 16-bit patterns.
     * @return The values as floats.
     */
    inline v8f v8_load_f16(const uint16_t *p) {
#if defined(__F16C__)
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        __m256 f = _mm256_cvtph_ps(h);
        return v8f(f);
#elif defined(__aarch64__)
        float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16 *>(p));
        float32x4_t lo = vcvt_f32_f16(vget_low_f16(h));
        float32x4_t hi = vcvt_f32_f16(vget_high_f16(h));
        v8f r;
        std::memcpy(&r, &lo, 16);
        std::memcpy(reinterpret_cast<char *>(&r) + 16, &hi, 16);
        return r;
#else
        v8f r;

        for (int i = 0; i < 8; i++) {
            r[i] = f16_to_f32_soft(p[i]);
        }

        return r;
#endif
    }

    /**
     * @brief Converts and stores eight values as half precision.
     *
     * @param p Destination address.
     * @param v The values.
     */
    inline void v8_store_f16(uint16_t *p, v8f v) {
#if defined(__F16C__)
        __m128i h = _mm256_cvtps_ph((__m256)v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p), h);
#elif defined(__aarch64__)
        float32x4_t lo, hi;
        std::memcpy(&lo, &v, 16);
        std::memcpy(&hi, reinterpret_cast<const char *>(&v) + 16, 16);
        float16x8_t h = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
        vst1q_f16(reinterpret_cast<__fp16 *>(p), h);
#else
        for (int i = 0; i < 8; i++) {
            p[i] = f32_to_f16_soft(v[i]);
        }
#endif
    }

    /* --- transcendental functions ------------------------------------------ */

    /**
     * @brief Vectorized exp with relative error near 1e-7 over a clamped domain.
     *
     * @param x Arguments, clamped to [-87, 88].
     * @return exp of each lane.
     */
    inline v8f v8_exp(v8f x) {
        x = v8_min(x, v8_set1(88.0f));
        x = v8_max(x, v8_set1(-87.0f));
        const v8f magic = v8_set1(12582912.0f);
        v8f r = (x * v8_set1(1.44269504088896341f) + magic) - magic;
        v8f f = x - r * v8_set1(0.693359375f) - r * v8_set1(-2.12194440e-4f);
        v8f p = v8_set1(1.0f / 5040.0f);
        p = p * f + v8_set1(1.0f / 720.0f);
        p = p * f + v8_set1(1.0f / 120.0f);
        p = p * f + v8_set1(1.0f / 24.0f);
        p = p * f + v8_set1(1.0f / 6.0f);
        p = p * f + v8_set1(0.5f);
        p = p * f + v8_set1(1.0f);
        p = p * f + v8_set1(1.0f);
        v8i n = __builtin_convertvector(r, v8i);
        v8i pow2 = (n + 127) << 23;
        return p * (v8f)pow2;
    }

    /**
     * @brief Vectorized log(1 + y) for y in [0, 1].
     *
     * @param y Arguments.
     * @return log(1 + y) of each lane.
     */
    inline v8f v8_log1p_unit(v8f y) {
        v8f t = y + v8_set1(1.0f);
        v8i big = t > v8_set1(1.41421356f);
        v8f m = v8_select(big, t * v8_set1(0.5f), t);
        v8f e = v8_select(big, v8_set1(1.0f), v8_zero());
        v8f f = m - v8_set1(1.0f);
        v8f z = f * f;
        v8f p = v8_set1(7.0376836292e-2f);
        p = p * f + v8_set1(-1.1514610310e-1f);
        p = p * f + v8_set1(1.1676998740e-1f);
        p = p * f + v8_set1(-1.2420140846e-1f);
        p = p * f + v8_set1(1.4249322787e-1f);
        p = p * f + v8_set1(-1.6668057665e-1f);
        p = p * f + v8_set1(2.0000714765e-1f);
        p = p * f + v8_set1(-2.4999993993e-1f);
        p = p * f + v8_set1(3.3333331174e-1f);
        v8f r = f * z * p;
        r = r + e * v8_set1(-2.12194440e-4f);
        r = r - z * v8_set1(0.5f);
        return f + r + e * v8_set1(0.693359375f);
    }

    /**
     * @brief Vectorized softplus, log(1 + exp(x)), stable for large |x|.
     *
     * @param x Arguments.
     * @return softplus of each lane.
     */
    inline v8f v8_softplus(v8f x) {
        v8f ax = v8_select(x < v8_zero(), v8_zero() - x, x);
        v8f pos = v8_max(x, v8_zero());
        return pos + v8_log1p_unit(v8_exp(v8_zero() - ax));
    }

    /**
     * @brief Vectorized SiLU, x / (1 + exp(-x)).
     *
     * @param x Arguments.
     * @return SiLU of each lane.
     */
    inline v8f v8_silu(v8f x) {
        return x / (v8_set1(1.0f) + v8_exp(v8_zero() - x));
    }

    /**
     * @brief Tests finiteness through the exponent bits, which fast-math cannot remove.
     *
     * @param f The value.
     * @return Non-zero if f is neither infinite nor NaN.
     */
    inline int f32_is_finite_bits(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return ((u >> 23) & 0xFFu) != 0xFFu;
    }

}  // namespace pissm

#endif  // PISSM_CORE_SIMD_HPP

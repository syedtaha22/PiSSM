/*
 * neon_shim.hpp
 *
 * Portable emulation of the NEON intrinsics used by pissm/quant/dot.hpp, written
 * from the architecture's definitions, so the NEON kernels can be run and
 * checked on any host. Only the intrinsics the kernels use are provided.
 */

#ifndef PISSM_NEON_SHIM_HPP
#define PISSM_NEON_SHIM_HPP

#include <cstdint>
#include <cstring>

struct int8x16_t {
    int8_t v[16];
};
struct uint8x16_t {
    uint8_t v[16];
};
struct int8x8_t {
    int8_t v[8];
};
struct int16x8_t {
    int16_t v[8];
};
struct int32x4_t {
    int32_t v[4];
};
struct float32x4_t {
    float v[4];
};

inline int8x16_t vld1q_s8(const int8_t *p) {
    int8x16_t r;
    memcpy(r.v, p, 16);
    return r;
}

inline uint8x16_t vld1q_u8(const uint8_t *p) {
    uint8x16_t r;
    memcpy(r.v, p, 16);
    return r;
}

inline int32x4_t vdupq_n_s32(int32_t x) {
    int32x4_t r{{x, x, x, x}};
    return r;
}

inline float32x4_t vdupq_n_f32(float x) {
    float32x4_t r{{x, x, x, x}};
    return r;
}

inline int8x16_t vdupq_n_s8(int8_t x) {
    int8x16_t r;

    for (int i = 0; i < 16; i++) {
        r.v[i] = x;
    }

    return r;
}

inline uint8x16_t vdupq_n_u8(uint8_t x) {
    uint8x16_t r;

    for (int i = 0; i < 16; i++) {
        r.v[i] = x;
    }

    return r;
}

/* acc[i] += sum over k of a[4i+k] * b[4i+k], signed 8-bit products. */
inline int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    for (int i = 0; i < 4; i++) {
        for (int k = 0; k < 4; k++) {
            acc.v[i] += (int32_t)a.v[4 * i + k] * (int32_t)b.v[4 * i + k];
        }
    }

    return acc;
}

inline float32x4_t vcvtq_f32_s32(int32x4_t a) {
    float32x4_t r;

    for (int i = 0; i < 4; i++) {
        r.v[i] = (float)a.v[i];
    }

    return r;
}

/* a + b * n, fused as the hardware multiply-accumulate does. */
inline float32x4_t vmlaq_n_f32(float32x4_t a, float32x4_t b, float n) {
    for (int i = 0; i < 4; i++) {
        a.v[i] = __builtin_fmaf(b.v[i], n, a.v[i]);
    }

    return a;
}

inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) {
    for (int i = 0; i < 4; i++) {
        a.v[i] += b.v[i];
    }

    return a;
}

/* Horizontal sum with the pairwise order of the hardware reduction. */
inline float vaddvq_f32(float32x4_t a) {
    return (a.v[0] + a.v[1]) + (a.v[2] + a.v[3]);
}

inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) {
    for (int i = 0; i < 16; i++) {
        a.v[i] &= b.v[i];
    }

    return a;
}

#define vshrq_n_u8(a, n) pissm_shim_shr_u8((a), (n))
inline uint8x16_t pissm_shim_shr_u8(uint8x16_t a, int n) {
    for (int i = 0; i < 16; i++) {
        a.v[i] = (uint8_t)(a.v[i] >> n);
    }

    return a;
}

inline int8x16_t vreinterpretq_s8_u8(uint8x16_t a) {
    int8x16_t r;
    memcpy(r.v, a.v, 16);
    return r;
}

inline int8x16_t vsubq_s8(int8x16_t a, int8x16_t b) {
    for (int i = 0; i < 16; i++) {
        a.v[i] = (int8_t)(a.v[i] - b.v[i]);
    }

    return a;
}

inline int8x8_t vget_low_s8(int8x16_t a) {
    int8x8_t r;
    memcpy(r.v, a.v, 8);
    return r;
}

inline int8x8_t vget_high_s8(int8x16_t a) {
    int8x8_t r;
    memcpy(r.v, a.v + 8, 8);
    return r;
}

inline int16x8_t vmull_s8(int8x8_t a, int8x8_t b) {
    int16x8_t r;

    for (int i = 0; i < 8; i++) {
        r.v[i] = (int16_t)((int16_t)a.v[i] * (int16_t)b.v[i]);
    }

    return r;
}

/* Pairwise add of adjacent lanes, widening to 32 bits. */
inline int32x4_t vpaddlq_s16(int16x8_t a) {
    int32x4_t r;

    for (int i = 0; i < 4; i++) {
        r.v[i] = (int32_t)a.v[2 * i] + (int32_t)a.v[2 * i + 1];
    }

    return r;
}

inline int32x4_t vpadalq_s16(int32x4_t acc, int16x8_t a) {
    for (int i = 0; i < 4; i++) {
        acc.v[i] += (int32_t)a.v[2 * i] + (int32_t)a.v[2 * i + 1];
    }

    return acc;
}

#endif

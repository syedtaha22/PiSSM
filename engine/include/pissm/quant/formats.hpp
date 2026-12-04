/**
 * @file formats.hpp
 * @brief Block layouts of the quantized formats and format helpers.
 */

#ifndef PISSM_QUANT_FORMATS_HPP
#define PISSM_QUANT_FORMATS_HPP

#include <cstddef>
#include <cstdint>

#include "pissm/pissm.h"

namespace pissm {

    /** @brief Values per quantization block. */
    constexpr int QK = 32;

    /** @brief Q8 weight block: a half-precision scale and 32 signed bytes. */
    struct __attribute__((packed)) BlockQ8 {
        uint16_t d;    /**< Scale as IEEE half precision. */
        int8_t qs[QK]; /**< Quantized values in [-127, 127]. */
    };

    /** @brief Q4 weight block: a half-precision scale and 32 values in 4 bits each. */
    struct __attribute__((packed)) BlockQ4 {
        uint16_t d; /**< Scale as IEEE half precision. */
        /** Low nibbles hold values 0 to 15, high nibbles 16 to 31, offset by 8. */
        uint8_t qs[QK / 2];
    };

    /** @brief Activation block: a single-precision scale and 32 signed bytes. */
    struct ActBlock {
        float d;       /**< Scale. */
        int8_t qs[QK]; /**< Quantized values in [-127, 127]. */
    };

    /**
     * @brief Returns the bytes one matrix row occupies.
     *
     * @param fmt A ::pissm_quant format.
     * @param cols Row length in elements, a multiple of QK for quantized formats.
     * @return Bytes per row, or zero for an unknown format.
     */
    inline std::size_t rowBytes(int fmt, int64_t cols) {
        switch (fmt) {
        case PISSM_Q_F32: return static_cast<std::size_t>(cols) * 4;
        case PISSM_Q_F16: return static_cast<std::size_t>(cols) * 2;
        case PISSM_Q_Q8:  return static_cast<std::size_t>(cols / QK) * sizeof(BlockQ8);
        case PISSM_Q_Q4:  return static_cast<std::size_t>(cols / QK) * sizeof(BlockQ4);
        default:          return 0;
        }
    }

    /**
     * @brief Chooses the format a matrix actually gets.
     *
     * @param requested The format asked for.
     * @param cols Row length. Quantized formats need a multiple of QK.
     * @return The requested format, or single precision if cols does not fit the blocks.
     */
    inline int effectiveFormat(int requested, int64_t cols) {
        if ((requested == PISSM_Q_Q8 || requested == PISSM_Q_Q4) && (cols % QK) != 0) {
            return PISSM_Q_F32;
        }

        return requested;
    }

    /** @brief True for the formats whose dot products need quantized activations. */
    inline bool needsActivations(int fmt) {
        return fmt == PISSM_Q_Q8 || fmt == PISSM_Q_Q4;
    }

}  // namespace pissm

#endif  // PISSM_QUANT_FORMATS_HPP

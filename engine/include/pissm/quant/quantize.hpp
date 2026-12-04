/**
 * @file quantize.hpp
 * @brief Block quantization of weights and activations.
 */

#ifndef PISSM_QUANT_QUANTIZE_HPP
#define PISSM_QUANT_QUANTIZE_HPP

#include <cstdint>

#include "pissm/quant/formats.hpp"

namespace pissm {

    /**
     * @brief Quantizes floats to Q8 blocks.
     *
     * @param x Input values.
     * @param n Number of values, a multiple of QK.
     * @param out Receives n / QK blocks.
     */
    void quantizeQ8(const float *x, int64_t n, BlockQ8 *out);

    /**
     * @brief Expands Q8 blocks to floats.
     *
     * @param in Blocks.
     * @param n Number of values, a multiple of QK.
     * @param out Receives n floats.
     */
    void dequantizeQ8(const BlockQ8 *in, int64_t n, float *out);

    /**
     * @brief Quantizes floats to Q4 blocks, using the full range of 16 levels per block.
     *
     * @param x Input values.
     * @param n Number of values, a multiple of QK.
     * @param out Receives n / QK blocks.
     */
    void quantizeQ4(const float *x, int64_t n, BlockQ4 *out);

    /**
     * @brief Expands Q4 blocks to floats.
     *
     * @param in Blocks.
     * @param n Number of values, a multiple of QK.
     * @param out Receives n floats.
     */
    void dequantizeQ4(const BlockQ4 *in, int64_t n, float *out);

    /**
     * @brief Quantizes activation rows to int8 blocks with single-precision scales.
     *
     * @param x First row.
     * @param ldx Distance between rows in floats.
     * @param rows Number of rows.
     * @param cols Row length, a multiple of QK.
     * @param out Receives rows * cols / QK blocks, row after row.
     */
    void quantizeActivations(const float *x, int64_t ldx, int rows, int64_t cols, ActBlock *out);

}  // namespace pissm

#endif  // PISSM_QUANT_QUANTIZE_HPP

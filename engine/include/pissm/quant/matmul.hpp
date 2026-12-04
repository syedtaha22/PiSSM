/**
 * @file matmul.hpp
 * @brief Matrix products between a weight matrix and a batch of activation rows.
 */

#ifndef PISSM_QUANT_MATMUL_HPP
#define PISSM_QUANT_MATMUL_HPP

#include <cstdint>

#include "pissm/quant/formats.hpp"
#include "pissm/quant/qmatrix.hpp"

namespace pissm {

    /**
     * @brief Computes y[t * ldy + r] = dot(W[r], x[t]) for T activation rows.
     *
     * Quantized weights use the integer kernels on xq, float and half weights use x directly.
     * Rows of W are split across the thread pool.
     *
     * @param W The weight matrix.
     * @param x Activation rows in float, used for float and half weights.
     * @param ldx Distance between activation rows in floats.
     * @param xq The same rows quantized with quantizeActivations(), used for Q8 and Q4 weights.
     * @param T Number of activation rows.
     * @param y Receives T rows of W.rows() values each.
     * @param ldy Distance between output rows in floats.
     */
    void matmul(const QMatrix &W, const float *x, int64_t ldx, const ActBlock *xq, int T, float *y,
                int64_t ldy);

    /**
     * @brief Times repeated matrix-vector products on a random matrix.
     *
     * @param quant A ::pissm_quant format.
     * @param rows Matrix rows.
     * @param cols Matrix columns.
     * @param iters Repetitions.
     * @param seconds Receives the elapsed time.
     * @param bytes Receives the weight bytes streamed.
     */
    void matvecBench(int quant, int64_t rows, int64_t cols, int iters, double &seconds,
                     double &bytes);

}  // namespace pissm

#endif  // PISSM_QUANT_MATMUL_HPP

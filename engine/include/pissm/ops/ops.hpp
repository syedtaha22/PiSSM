/**
 * @file ops.hpp
 * @brief Row-wise and elementwise operations shared by the architectures.
 */

#ifndef PISSM_OPS_OPS_HPP
#define PISSM_OPS_OPS_HPP

#include <cstdint>

namespace pissm {

    /**
     * @brief RMS-normalizes rows and scales them by a weight vector.
     *
     * @param x Input rows.
     * @param w Scale weights of length d.
     * @param eps Epsilon added to the mean square.
     * @param T Number of rows.
     * @param d Row length.
     * @param out Receives T rows. May alias x.
     */
    void rmsnormRows(const float *x, const float *w, float eps, int T, int d, float *out);

    /**
     * @brief RMS-normalizes a slice of every row in place, without a weight vector.
     *
     * @param x Rows.
     * @param T Number of rows.
     * @param ld Distance between rows in floats.
     * @param off Start of the slice within a row.
     * @param n Slice length.
     * @param eps Epsilon added to the mean square.
     */
    void rmsnormSlice(float *x, int T, int64_t ld, int64_t off, int n, float eps);

    /**
     * @brief Adds one vector to another.
     *
     * @param dst Updated in place.
     * @param src Added to dst.
     * @param n Length.
     */
    void addInPlace(float *dst, const float *src, int64_t n);

    /**
     * @brief Computes silu(gate) * up elementwise.
     *
     * @param gate Gate values.
     * @param up Up values.
     * @param out Receives the product. May alias gate.
     * @param n Length.
     */
    void siluMul(const float *gate, const float *up, float *out, int64_t n);

    /**
     * @brief Checks that every value is finite.
     *
     * @param x Values.
     * @param n Length.
     * @return True if no value is infinite or NaN.
     */
    bool allFinite(const float *x, int64_t n);

}  // namespace pissm

#endif  // PISSM_OPS_OPS_HPP

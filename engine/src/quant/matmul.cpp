/**
 * @file matmul.cpp
 * @brief Matrix products between quantized or float weights and activation batches.
 */

#include "pissm/quant/matmul.hpp"

#include <chrono>
#include <cstdlib>
#include <vector>

#include "pissm/core/threadpool.hpp"
#include "pissm/quant/dot.hpp"
#include "pissm/quant/quantize.hpp"

namespace pissm {

    namespace {

        /**
         * @brief Float dot product of a weight row and an activation row.
         *
         * @param w Weight row.
         * @param x Activation row.
         * @param n Length.
         * @return The dot product.
         */
        float dotF32(const float *w, const float *x, int64_t n) {
            v8f a0 = v8_zero();
            v8f a1 = v8_zero();
            int64_t i = 0;

            for (; i + 16 <= n; i += 16) {
                a0 += v8_load(w + i) * v8_load(x + i);
                a1 += v8_load(w + i + 8) * v8_load(x + i + 8);
            }

            for (; i + 8 <= n; i += 8) {
                a0 += v8_load(w + i) * v8_load(x + i);
            }

            float s = v8_sum(a0 + a1);

            for (; i < n; i++) {
                s += w[i] * x[i];
            }

            return s;
        }

        /**
         * @brief Dot product of a half-precision weight row and a float activation row.
         *
         * @param w Weight row.
         * @param x Activation row.
         * @param n Length.
         * @return The dot product.
         */
        float dotF16(const uint16_t *w, const float *x, int64_t n) {
            v8f a0 = v8_zero();
            v8f a1 = v8_zero();
            int64_t i = 0;

            for (; i + 16 <= n; i += 16) {
                a0 += v8_load_f16(w + i) * v8_load(x + i);
                a1 += v8_load_f16(w + i + 8) * v8_load(x + i + 8);
            }

            for (; i + 8 <= n; i += 8) {
                a0 += v8_load_f16(w + i) * v8_load(x + i);
            }

            float s = v8_sum(a0 + a1);

            for (; i < n; i++) {
                s += f16_to_f32(w[i]) * x[i];
            }

            return s;
        }

        /**
         * @brief Dot products of two adjacent Q8 rows against all T tokens, four tokens at a time.
         *
         * @param W The matrix.
         * @param r Index of the first row of the pair.
         * @param xq Quantized activations.
         * @param nb Blocks per row.
         * @param T Token count.
         * @param y Output.
         * @param ldy Output row stride.
         */
        void q8RowPair(const QMatrix &W, int64_t r, const ActBlock *xq, int nb, int T, float *y,
                       int64_t ldy) {
            const unsigned char *base = static_cast<const unsigned char *>(W.data());
            const BlockQ8 *w0 = reinterpret_cast<const BlockQ8 *>(base + r * W.rowSize());
            const BlockQ8 *w1 = reinterpret_cast<const BlockQ8 *>(base + (r + 1) * W.rowSize());
            int t = 0;

            for (; t + 4 <= T; t += 4) {
                float o0[4];
                float o1[4];
                dot_q8_r2_4(w0, w1, xq + static_cast<int64_t>(t) * nb, nb, o0, o1);

                for (int j = 0; j < 4; j++) {
                    y[static_cast<int64_t>(t + j) * ldy + r] = o0[j];
                    y[static_cast<int64_t>(t + j) * ldy + r + 1] = o1[j];
                }
            }

            for (; t < T; t++) {
                const ActBlock *xa = xq + static_cast<int64_t>(t) * nb;
                y[static_cast<int64_t>(t) * ldy + r] = dot_q8_1(w0, xa, nb);
                y[static_cast<int64_t>(t) * ldy + r + 1] = dot_q8_1(w1, xa, nb);
            }
        }

    }  // namespace

    void matmul(const QMatrix &W, const float *x, int64_t ldx, const ActBlock *xq, int T, float *y,
                int64_t ldy) {
        auto work = [&](int tid, int nt) {
            int64_t lo, hi;
            splitRange(W.rows(), tid, nt, lo, hi);
            const int nb = static_cast<int>(W.cols() / QK);
            const unsigned char *base = static_cast<const unsigned char *>(W.data());
            const int fmt = W.format();

            for (int64_t r = lo; r < hi; r++) {
                const unsigned char *row = base + static_cast<std::size_t>(r) * W.rowSize();

                if (fmt == PISSM_Q_Q8 && T >= 4 && r + 1 < hi) {
                    q8RowPair(W, r, xq, nb, T, y, ldy);
                    r++;
                    continue;
                }

                int t = 0;

                if (fmt == PISSM_Q_Q8 || fmt == PISSM_Q_Q4) {
                    for (; t + 4 <= T; t += 4) {
                        float out[4];
                        const ActBlock *xa = xq + static_cast<int64_t>(t) * nb;

                        if (fmt == PISSM_Q_Q8) {
                            dot_q8_4(reinterpret_cast<const BlockQ8 *>(row), xa, nb, out);
                        } else {
                            dot_q4_4(reinterpret_cast<const BlockQ4 *>(row), xa, nb, out);
                        }

                        for (int j = 0; j < 4; j++) {
                            y[static_cast<int64_t>(t + j) * ldy + r] = out[j];
                        }
                    }
                }

                for (; t < T; t++) {
                    float v;
                    const int64_t xo = static_cast<int64_t>(t);

                    switch (fmt) {
                    case PISSM_Q_Q8:
                        v = dot_q8_1(reinterpret_cast<const BlockQ8 *>(row), xq + xo * nb, nb);
                        break;

                    case PISSM_Q_Q4:
                        v = dot_q4_1(reinterpret_cast<const BlockQ4 *>(row), xq + xo * nb, nb);
                        break;

                    case PISSM_Q_F16:
                        v = dotF16(reinterpret_cast<const uint16_t *>(row), x + xo * ldx, W.cols());
                        break;

                    default:
                        v = dotF32(reinterpret_cast<const float *>(row), x + xo * ldx, W.cols());
                        break;
                    }

                    y[xo * ldy + r] = v;
                }
            }
        };

        // Small products do not repay the fork-join cost.
        if (W.rows() * W.cols() * T < 32768) {
            work(0, 1);
            return;
        }

        ThreadPool::instance().run(work);
    }

    void matvecBench(int quant, int64_t rows, int64_t cols, int iters, double &seconds,
                     double &bytes) {
        std::vector<float> src(static_cast<std::size_t>(rows * cols));
        std::vector<float> x(static_cast<std::size_t>(cols));
        AlignedBuffer<float> y(static_cast<std::size_t>(rows));
        AlignedBuffer<ActBlock> xq(static_cast<std::size_t>(cols / QK));
        uint32_t s = 12345u;
        auto next = [&s]() {
            s = s * 1664525u + 1013904223u;
            return (static_cast<float>(s >> 8) / 8388608.0f) - 1.0f;
        };

        for (auto &v : src) {
            v = next();
        }

        for (auto &v : x) {
            v = next();
        }

        QMatrix W;
        W.load(quant, src.data(), PISSM_SRC_F32, rows, cols);
        src.clear();
        src.shrink_to_fit();
        quantizeActivations(x.data(), cols, 1, cols, xq.data());
        const auto t0 = std::chrono::steady_clock::now();

        for (int i = 0; i < iters; i++) {
            matmul(W, x.data(), cols, xq.data(), 1, y.data(), rows);
        }

        const auto t1 = std::chrono::steady_clock::now();
        seconds = std::chrono::duration<double>(t1 - t0).count();
        bytes = static_cast<double>(W.bytes()) * iters;
    }

}  // namespace pissm

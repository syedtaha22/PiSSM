/**
 * @file qmatrix.cpp
 * @brief Loading and expanding weight matrices.
 */

#include "pissm/quant/qmatrix.hpp"

#include <cstring>
#include <vector>

#include "pissm/core/simd.hpp"
#include "pissm/core/threadpool.hpp"
#include "pissm/quant/quantize.hpp"

namespace pissm {

    namespace {

        /**
         * @brief Converts one source row to floats.
         *
         * @param src Source matrix.
         * @param dtype A ::pissm_src_dtype.
         * @param row Row index.
         * @param cols Row length.
         * @param out Receives cols floats.
         */
        void sourceRowToF32(const void *src, int dtype, int64_t row, int64_t cols, float *out) {
            if (dtype == PISSM_SRC_F32) {
                std::memcpy(out, static_cast<const float *>(src) + row * cols,
                            static_cast<std::size_t>(cols) * 4);
                return;
            }

            const uint16_t *p = static_cast<const uint16_t *>(src) + row * cols;

            if (dtype == PISSM_SRC_F16) {
                for (int64_t i = 0; i < cols; i++) {
                    out[i] = f16_to_f32(p[i]);
                }
            } else {
                for (int64_t i = 0; i < cols; i++) {
                    out[i] = bf16_to_f32(p[i]);
                }
            }
        }

    }  // namespace

    void QMatrix::load(int fmt, const void *src, int srcDtype, int64_t rows, int64_t cols) {
        fmt_ = effectiveFormat(fmt, cols);
        rows_ = rows;
        cols_ = cols;
        rowBytes_ = pissm::rowBytes(fmt_, cols);
        owned_.allocate(rowBytes_ * static_cast<std::size_t>(rows));
        data_ = owned_.data();
        unsigned char *base = owned_.data();

        ThreadPool::instance().run([&](int tid, int nt) {
            int64_t lo, hi;
            splitRange(rows_, tid, nt, lo, hi);
            std::vector<float> tmp(static_cast<std::size_t>(cols_));

            for (int64_t r = lo; r < hi; r++) {
                unsigned char *dst = base + static_cast<std::size_t>(r) * rowBytes_;
                sourceRowToF32(src, srcDtype, r, cols_, tmp.data());

                switch (fmt_) {
                case PISSM_Q_Q8:
                    quantizeQ8(tmp.data(), cols_, reinterpret_cast<BlockQ8 *>(dst));
                    break;

                case PISSM_Q_Q4:
                    quantizeQ4(tmp.data(), cols_, reinterpret_cast<BlockQ4 *>(dst));
                    break;
                case PISSM_Q_F16: {
                    uint16_t *d16 = reinterpret_cast<uint16_t *>(dst);

                    for (int64_t i = 0; i < cols_; i++) {
                        d16[i] = f32_to_f16(tmp[i]);
                    }

                    break;
                }
                default: std::memcpy(dst, tmp.data(), static_cast<std::size_t>(cols_) * 4); break;
                }
            }
        });
    }

    void QMatrix::attach(int fmt, const void *data, int64_t rows, int64_t cols) {
        owned_.release();
        fmt_ = fmt;
        rows_ = rows;
        cols_ = cols;
        rowBytes_ = pissm::rowBytes(fmt, cols);
        data_ = data;
    }

    void QMatrix::rowToF32(int64_t row, float *out) const {
        const unsigned char *src = static_cast<const unsigned char *>(data_) + row * rowBytes_;

        switch (fmt_) {
        case PISSM_Q_Q8:  dequantizeQ8(reinterpret_cast<const BlockQ8 *>(src), cols_, out); break;
        case PISSM_Q_Q4:  dequantizeQ4(reinterpret_cast<const BlockQ4 *>(src), cols_, out); break;
        case PISSM_Q_F16: {
            const uint16_t *p = reinterpret_cast<const uint16_t *>(src);

            for (int64_t i = 0; i < cols_; i++) {
                out[i] = f16_to_f32(p[i]);
            }

            break;
        }
        default: std::memcpy(out, src, static_cast<std::size_t>(cols_) * 4); break;
        }
    }

}  // namespace pissm

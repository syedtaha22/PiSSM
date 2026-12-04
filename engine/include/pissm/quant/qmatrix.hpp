/**
 * @file qmatrix.hpp
 * @brief A weight matrix in one of the engine's storage formats.
 */

#ifndef PISSM_QUANT_QMATRIX_HPP
#define PISSM_QUANT_QMATRIX_HPP

#include <cstddef>
#include <cstdint>

#include "pissm/core/memory.hpp"
#include "pissm/quant/formats.hpp"

namespace pissm {

    /**
     * @brief A row-major weight matrix stored as float, half, Q8 or Q4.
     *
     * The data either belongs to the matrix or points into memory owned elsewhere, such as a
     * read-only file mapping, in which case it is never written or freed.
     */
    class QMatrix {
    public:
        /** @brief Creates an empty matrix. */
        QMatrix() = default;

        /**
         * @brief Converts and stores a matrix, quantizing in parallel over rows.
         *
         * @param fmt Requested ::pissm_quant format. Quantized formats fall back to float when
         * cols is not a multiple of QK.
         *
         * @param src Source values in row-major order.
         * @param srcDtype A ::pissm_src_dtype.
         * @param rows Row count.
         * @param cols Column count.
         * @throws std::bad_alloc If memory cannot be allocated.
         */
        void load(int fmt, const void *src, int srcDtype, int64_t rows, int64_t cols);

        /**
         * @brief Refers to a matrix that is already stored in this format and lives elsewhere.
         *
         * @param fmt The ::pissm_quant format of the data.
         * @param data The matrix bytes. Must outlive this object.
         * @param rows Row count.
         * @param cols Column count.
         */
        void attach(int fmt, const void *data, int64_t rows, int64_t cols);

        /**
         * @brief Expands one row to floats, used for embedding lookup.
         *
         * @param row Row index.
         * @param out Receives cols floats.
         */
        void rowToF32(int64_t row, float *out) const;

        /** @brief Returns the storage format. */
        int format() const {
            return fmt_;
        }
        /** @brief Returns the row count. */
        int64_t rows() const {
            return rows_;
        }
        /** @brief Returns the column count. */
        int64_t cols() const {
            return cols_;
        }
        /** @brief Returns the bytes one row occupies. */
        std::size_t rowSize() const {
            return rowBytes_;
        }
        /** @brief Returns the bytes of the whole matrix. */
        int64_t bytes() const {
            return static_cast<int64_t>(rowBytes_) * rows_;
        }
        /** @brief Returns the data, or null if the matrix is empty. */
        const void *data() const {
            return data_;
        }
        /** @brief Returns true if the matrix holds data. */
        bool valid() const {
            return data_ != nullptr;
        }
        /** @brief Returns true if the data lives in memory this object does not own. */
        bool external() const {
            return data_ != nullptr && owned_.empty();
        }

    private:
        int fmt_ = PISSM_Q_F32;
        int64_t rows_ = 0;
        int64_t cols_ = 0;
        std::size_t rowBytes_ = 0;
        const void *data_ = nullptr;
        AlignedBuffer<unsigned char> owned_;
    };

}  // namespace pissm

#endif  // PISSM_QUANT_QMATRIX_HPP

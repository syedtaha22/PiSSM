/**
 * @file memory.hpp
 * @brief Aligned, owning buffers.
 */

#ifndef PISSM_CORE_MEMORY_HPP
#define PISSM_CORE_MEMORY_HPP

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

namespace pissm {

    /** @brief Alignment of every engine allocation, one cache line. */
    constexpr std::size_t kAlign = 64;

    /**
     * @brief Owns a block of zero-initialized, cache-line aligned memory.
     *
     * @tparam T Element type, which must be trivially constructible.
     */
    template <typename T> class AlignedBuffer {
    public:
        /** @brief Creates an empty buffer. */
        AlignedBuffer() = default;

        /**
         * @brief Allocates a buffer.
         *
         * @param count Number of elements.
         * @throws std::bad_alloc If the allocation fails.
         */
        explicit AlignedBuffer(std::size_t count) {
            allocate(count);
        }

        AlignedBuffer(const AlignedBuffer &) = delete;
        AlignedBuffer &operator=(const AlignedBuffer &) = delete;

        /** @brief Takes ownership from another buffer. */
        AlignedBuffer(AlignedBuffer &&other) noexcept
            : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {
        }

        /** @brief Takes ownership from another buffer, releasing the current one. */
        AlignedBuffer &operator=(AlignedBuffer &&other) noexcept {
            if (this != &other) {
                release();
                data_ = std::exchange(other.data_, nullptr);
                size_ = std::exchange(other.size_, 0);
            }

            return *this;
        }

        ~AlignedBuffer() {
            release();
        }

        /**
         * @brief Replaces the contents with a new allocation.
         *
         * @param count Number of elements.
         * @param zero Zero the memory. Skipping it lets the operating system commit pages
         * lazily, which matters for large caches that are written before they are read.
         *
         * @throws std::bad_alloc If the allocation fails.
         */
        void allocate(std::size_t count, bool zero = true) {
            release();
            std::size_t bytes = (count * sizeof(T) + kAlign - 1) / kAlign * kAlign;

            if (bytes == 0) {
                bytes = kAlign;
            }

            void *p = nullptr;

            if (posix_memalign(&p, kAlign, bytes) != 0) {
                throw std::bad_alloc();
            }

            if (zero) {
                std::memset(p, 0, bytes);
            }

            data_ = static_cast<T *>(p);
            size_ = count;
        }

        /** @brief Frees the memory and leaves the buffer empty. */
        void release() {
            std::free(data_);
            data_ = nullptr;
            size_ = 0;
        }

        /** @brief Returns the first element, or null when empty. */
        T *data() {
            return data_;
        }
        /** @copydoc data() */
        const T *data() const {
            return data_;
        }
        /** @brief Returns the number of elements. */
        std::size_t size() const {
            return size_;
        }
        /** @brief Returns true if nothing is allocated. */
        bool empty() const {
            return data_ == nullptr;
        }
        /** @brief Element access without bounds checks. */
        T &operator[](std::size_t i) {
            return data_[i];
        }
        /** @copydoc operator[](std::size_t) */
        const T &operator[](std::size_t i) const {
            return data_[i];
        }

    private:
        T *data_ = nullptr;
        std::size_t size_ = 0;
    };

}  // namespace pissm

#endif  // PISSM_CORE_MEMORY_HPP

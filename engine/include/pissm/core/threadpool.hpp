/**
 * @file threadpool.hpp
 * @brief Persistent fork-join thread pool.
 *
 * Workers spin briefly for new work and then sleep on a condition variable, so back-to-back
 * parallel regions inside a token step avoid wake-up latency while an idle process uses no
 * CPU. One parallel region runs at a time: regions must not be started concurrently from
 * several threads or nested.
 */

#ifndef PISSM_CORE_THREADPOOL_HPP
#define PISSM_CORE_THREADPOOL_HPP

#include <cstdint>
#include <type_traits>

namespace pissm {

    /** @brief Maximum threads the pool will start, counting the caller. */
    constexpr int kMaxThreads = 64;

    /**
     * @brief Splits n items into near-equal contiguous ranges, one per thread.
     *
     * @param n Number of items.
     * @param tid Index of the calling thread.
     * @param nt Number of threads.
     * @param lo Receives the first item of this thread's range.
     * @param hi Receives one past the last item of this thread's range.
     */
    inline void splitRange(int64_t n, int tid, int nt, int64_t &lo, int64_t &hi) {
        const int64_t per = n / nt;
        const int64_t rem = n % nt;
        lo = tid * per + (tid < rem ? tid : rem);
        hi = lo + per + (tid < rem ? 1 : 0);
    }

    /** @brief Process-wide thread pool. */
    class ThreadPool {
    public:
        /** @brief Returns the single pool instance. */
        static ThreadPool &instance();

        /**
         * @brief Starts the pool, or resizes it if it is already running.
         *
         * @param threads Thread count including the caller. Values below one select one.
         */
        void start(int threads);

        /** @brief Stops the workers and joins them. */
        void stop();

        /** @brief Returns the thread count including the caller, one when stopped. */
        int size() const;

        /**
         * @brief Runs a function once on every thread and waits for all of them.
         *
         * @tparam F Callable taking (int tid, int threads).
         * @param fn The work. It partitions its own range, for example with splitRange().
         */
        template <typename F> void run(F &&fn) {
            auto trampoline = [](void *ctx, int tid, int nt) {
                (*static_cast<std::remove_reference_t<F> *>(ctx))(tid, nt);
            };
            dispatch(trampoline, &fn);
        }

    private:
        ThreadPool();
        ~ThreadPool();
        ThreadPool(const ThreadPool &) = delete;
        ThreadPool &operator=(const ThreadPool &) = delete;

        using Task = void (*)(void *, int, int);
        void dispatch(Task task, void *ctx);

        struct Impl;
        Impl *impl_;
    };

}  // namespace pissm

#endif  // PISSM_CORE_THREADPOOL_HPP

/**
 * @file threadpool.cpp
 * @brief Implementation of the fork-join thread pool.
 */

#include "pissm/core/threadpool.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace pissm {

    namespace {

        /** @brief Nanoseconds a worker spins before it sleeps. */
        constexpr int64_t kSpinNs = 60000;

        /** @brief Hints to the CPU that the caller is in a spin loop. */
        inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#else
            __asm__ volatile("" ::: "memory");
#endif
        }

        /** @brief Monotonic clock in nanoseconds. */
        inline int64_t nowNs() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

    }  // namespace

    /** @brief State shared between the caller and the workers. */
    struct ThreadPool::Impl {
        std::vector<std::thread> threads;   ///< Worker threads, excluding the caller.
        std::atomic<int> generation{0};     ///< Incremented to start a parallel region.
        std::atomic<int> finished{0};       ///< Workers done with the current region.
        std::atomic<bool> stopping{false};  ///< Set to make workers exit.
        Task task = nullptr;                ///< Function of the current region.
        void *ctx = nullptr;                ///< Argument passed to the task.
        std::mutex mutex;                   ///< Guards the sleeping workers' condition.
        std::condition_variable wake;       ///< Wakes sleeping workers.
        int nthreads = 1;                   ///< Threads including the caller.
        bool running = false;               ///< True while a region is executing.

        /**
         * @brief Worker loop: wait for a new generation, run the task, report completion.
         *
         * @param tid This worker's index, from 1.
         */
        void workerMain(int tid) {
            int seen = 0;

            for (;;) {
                int gen;
                int64_t start = nowNs();
                int spins = 0;

                while ((gen = generation.load(std::memory_order_acquire)) == seen) {
                    if (stopping.load(std::memory_order_relaxed)) {
                        return;
                    }

                    cpuRelax();

                    if ((++spins & 63) == 0 && nowNs() - start > kSpinNs) {
                        std::unique_lock<std::mutex> lock(mutex);
                        wake.wait(lock, [&] {
                            return generation.load(std::memory_order_acquire) != seen ||
                                   stopping.load(std::memory_order_relaxed);
                        });
                        start = nowNs();
                        spins = 0;
                    }
                }

                if (stopping.load(std::memory_order_relaxed)) {
                    return;
                }

                seen = gen;
                task(ctx, tid, nthreads);
                finished.fetch_add(1, std::memory_order_release);
            }
        }
    };

    ThreadPool::ThreadPool() : impl_(new Impl) {
    }

    ThreadPool::~ThreadPool() {
        stop();
        delete impl_;
    }

    ThreadPool &ThreadPool::instance() {
        static ThreadPool pool;
        return pool;
    }

    void ThreadPool::start(int threads) {
        threads = threads < 1 ? 1 : (threads > kMaxThreads ? kMaxThreads : threads);
        Impl &s = *impl_;

        if (s.running) {
            if (s.nthreads == threads) {
                return;
            }

            stop();
        }

        s.nthreads = threads;
        s.stopping.store(false);
        s.generation.store(0);
        s.finished.store(0);

        for (int i = 1; i < threads; i++) {
            try {
                s.threads.emplace_back([this, i] { impl_->workerMain(i); });
            } catch (...) {
                s.nthreads = i;
                break;
            }
        }

        s.running = true;
    }

    void ThreadPool::stop() {
        Impl &s = *impl_;

        if (!s.running) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.stopping.store(true);
        }

        s.wake.notify_all();

        for (auto &t : s.threads) {
            t.join();
        }

        s.threads.clear();
        s.running = false;
        s.nthreads = 1;
    }

    int ThreadPool::size() const {
        return impl_->running ? impl_->nthreads : 1;
    }

    void ThreadPool::dispatch(Task task, void *ctx) {
        Impl &s = *impl_;
        const int nt = size();

        if (nt == 1) {
            task(ctx, 0, 1);
            return;
        }

        s.task = task;
        s.ctx = ctx;
        s.finished.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.generation.fetch_add(1, std::memory_order_release);
        }

        s.wake.notify_all();

        task(ctx, 0, nt);

        while (s.finished.load(std::memory_order_acquire) < nt - 1) {
            cpuRelax();
        }
    }

}  // namespace pissm

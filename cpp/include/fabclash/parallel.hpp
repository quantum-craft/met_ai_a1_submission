// parallel.hpp: a small persistent thread pool with dynamic (work-sharing) scheduling.
//
// Narrow-phase cost per object pair varies by orders of magnitude, so static
// partitioning would leave most cores idle behind the few expensive pairs; every
// loop here hands out small chunks from a shared atomic counter instead.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace fc {

class ThreadPool {
   public:
    explicit ThreadPool(int threads = 0);  // 0 = one per hardware thread
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Number of threads that execute a parallel_for, including the caller.
    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls fn(worker, i) for every i in [0, n).  `worker` is in [0, size()) and is
    // stable for the duration of the call, so it can index per-thread scratch data.
    // Blocks until all iterations are done; the calling thread takes part.
    // Not re-entrant: a nested call from inside fn runs inline on that thread.
    void parallel_for(size_t n, size_t grain, const std::function<void(int, size_t)>& fn);

    // Keep the selected pool alive throughout dispatch, even when another
    // scene requests a different size while the Python GIL is released.
    static std::shared_ptr<ThreadPool> acquire(int threads = 0);

   private:
    struct Job {
        const std::function<void(int, size_t)>* fn = nullptr;
        size_t n = 0, grain = 1;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::exception_ptr error;
        std::mutex error_mutex;
    };
    void worker_main(int index);
    static void run(Job& job, int worker);

    std::vector<std::thread> workers_;
    std::mutex dispatch_, mutex_;
    std::condition_variable cv_start_, cv_done_;
    Job* job_ = nullptr;
    unsigned long long generation_ = 0;
    int busy_ = 0;
    bool stop_ = false;
};

}  // namespace fc

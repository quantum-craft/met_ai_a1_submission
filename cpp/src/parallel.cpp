#include "fabclash/parallel.hpp"

#include <algorithm>
#include <memory>

namespace fc {
namespace {
thread_local bool tls_in_job = false;
}

ThreadPool::ThreadPool(int threads) {
    if (threads <= 0) threads = static_cast<int>(std::thread::hardware_concurrency());
    threads = std::max(1, threads);
    workers_.reserve(static_cast<size_t>(threads - 1));
    try {
        for (int i = 1; i < threads; ++i) workers_.emplace_back([this, i] { worker_main(i); });
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) t.join();
        throw;
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        stop_ = true;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::run(Job& job, int worker) {
    tls_in_job = true;
    for (;;) {
        if (job.failed.load(std::memory_order_relaxed)) break;
        const size_t begin = job.next.fetch_add(job.grain, std::memory_order_relaxed);
        if (begin >= job.n) break;
        const size_t end = std::min(job.n, begin + job.grain);
        try {
            for (size_t i = begin; i < end; ++i) (*job.fn)(worker, i);
        } catch (...) {
            std::lock_guard<std::mutex> lk(job.error_mutex);
            if (!job.error) job.error = std::current_exception();
            job.failed.store(true, std::memory_order_relaxed);
        }
    }
    tls_in_job = false;
}

void ThreadPool::worker_main(int index) {
    unsigned long long seen = 0;
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(mutex_);
            cv_start_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            job = job_;  // may already be null if the job finished before we woke up
            if (!job) continue;
            ++busy_;
        }
        run(*job, index);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (--busy_ == 0) cv_done_.notify_all();
        }
    }
}

void ThreadPool::parallel_for(size_t n, size_t grain, const std::function<void(int, size_t)>& fn) {
    if (n == 0) return;
    grain = std::max<size_t>(1, grain);
    if (tls_in_job || workers_.empty() || n <= grain) {
        for (size_t i = 0; i < n; ++i) fn(0, i);
        return;
    }
    // The pool owns a single job slot. Inline / nested calls bypass this lock.
    std::lock_guard<std::mutex> dispatch(dispatch_);
    Job job;
    job.fn = &fn;
    job.n = n;
    job.grain = grain;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        job_ = &job;
        ++generation_;
    }
    cv_start_.notify_all();
    run(job, 0);
    {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_done_.wait(lk, [&] { return busy_ == 0; });
        job_ = nullptr;
    }
    if (job.error) std::rethrow_exception(job.error);
}

std::shared_ptr<ThreadPool> ThreadPool::acquire(int threads) {
    static std::mutex m;
    static std::shared_ptr<ThreadPool> pool;
    std::lock_guard<std::mutex> lk(m);
    if (threads <= 0) threads = static_cast<int>(std::thread::hardware_concurrency());
    threads = std::max(1, threads);
    if (!pool || pool->size() != threads) pool = std::make_shared<ThreadPool>(threads);
    return pool;
}

}  // namespace fc

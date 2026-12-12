#pragma once
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace data::inference::mt {
// Synchronous static partitioning. N workers (N=1 runs inline); concurrent callers
// are serialized. Callbacks must not submit to any pool or destroy this pool.
// Pool must outlive all callers. Each range is disjoint; callback may run concurrently.
class ThreadPool {
public:
    using Task = std::function<void(std::size_t,std::size_t)>;
    explicit ThreadPool(std::size_t workers);
    ~ThreadPool();
    ThreadPool(const ThreadPool&)=delete;
    ThreadPool& operator=(const ThreadPool&)=delete;
    std::size_t workers() const noexcept {return count_;}
    void parallel_for(std::size_t count, const Task& task, std::size_t min_grain=1);
private:
    void worker(std::size_t id);
    void stop();
    const std::size_t count_;
    std::vector<std::thread> threads_;
    std::mutex submit_, mutex_;
    std::condition_variable ready_, done_;
    bool stopping_=false;
    std::size_t epoch_=0, remaining_=0, items_=0, active_=0;
    const Task* task_=nullptr;
    std::exception_ptr error_;
};
}

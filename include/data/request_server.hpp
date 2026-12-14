#pragma once
#include "data/generation.hpp"
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace data::server {
struct Request {
    std::string prompt;
    inference::generation::Options options;
};
struct Completion {
    std::uint64_t id=0;
    inference::generation::Result result;
    std::uint64_t queue_ns=0, service_ns=0;
};
struct Ticket {
    std::uint64_t id;
    std::future<Completion> future;
};
struct Metrics {
    std::uint64_t accepted=0, succeeded=0, failed=0, rejected=0;
    std::size_t queued=0, active=0, peak_outstanding=0;
    bool accepting=false;
};
// The factory, Engine::run and Engine destruction execute on one owner thread.
// Engine implementations must not call close() on their own server.
class Engine {
public:
    virtual ~Engine()=default;
    virtual inference::generation::Result run(const Request& request)=0;
};
using EngineFactory=std::function<std::unique_ptr<Engine>()>;
// Bounded FIFO; capacity counts queued plus running requests. submit rejects
// synchronously when full/closed; accepted requests always resolve their future.
// close drains, joins, and is idempotent. Caller must keep Server alive until
// external calls finish. No mutex held during engine creation/run/destruction.
class Server {
public:
    Server(std::size_t capacity,EngineFactory factory);
    ~Server();
    Server(const Server&)=delete;
    Server& operator=(const Server&)=delete;
    Ticket submit(Request request);
    Metrics metrics() const;
    // Stop admissions immediately; pending requests still drain.
    void stop_accepting();
    void close();
private:
    using Clock=std::chrono::steady_clock;
    struct Job {
        std::uint64_t id;
        Request request;
        Clock::time_point enqueued;
        std::promise<Completion> promise;
    };
    void worker(EngineFactory factory,std::promise<void> ready);
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::mutex join_mutex_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    Metrics stats_;
    std::thread owner_;
};
}

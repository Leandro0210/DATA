#pragma once
#include "data/request_server.hpp"
#include "data/batch_backend.hpp"
namespace data::server {
struct BatchCompletion {
    Completion completion;
    std::size_t slot=0;
    std::uint64_t ttft_ns=0; // from submission, zero if no tokens
    std::vector<std::uint64_t> itl_ns;
    std::vector<std::size_t> decode_batch_sizes;
};
struct BatchTicket {std::uint64_t id;std::future<BatchCompletion> future;};
struct BatchMetrics {
    Metrics requests;
    std::size_t peak_active=0,cache_bytes=0,slot_reuses=0,refills_while_active=0;
    std::uint64_t generated_tokens=0;
    std::vector<std::uint64_t> decode_histogram; // index = batch width
};
using BatchFactory=std::function<std::unique_ptr<BatchBackend>()>;
class ContinuousServer {
public:
    ContinuousServer(std::size_t capacity,std::size_t slots,std::vector<bpe::Merge> merges,BatchFactory factory,bool continuous=true);
    ~ContinuousServer();
    ContinuousServer(const ContinuousServer&)=delete;
    ContinuousServer& operator=(const ContinuousServer&)=delete;
    BatchTicket submit(Request request);
    BatchMetrics metrics()const;
    void stop_accepting();
    void close();
private:
    struct Job;
    void worker(BatchFactory factory,std::promise<void> ready);
    const std::size_t capacity_,slots_;
    const bool continuous_;
    const std::vector<bpe::Merge> merges_;
    std::vector<std::size_t> lengths_;
    mutable std::mutex mutex_;
    std::mutex join_mutex_;
    std::condition_variable cv_;
    std::deque<std::unique_ptr<Job>> queue_;
    BatchMetrics stats_;
    std::thread owner_;
};
}

#include "data/request_server.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
namespace data::server {
namespace {
template<class Duration> std::uint64_t ns(Duration d){return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());}
}
Server::Server(std::size_t capacity,EngineFactory factory):capacity_(capacity){
    if(!capacity_||!factory)throw std::invalid_argument("invalid server capacity or factory");
    std::promise<void> ready;auto startup=ready.get_future();
    owner_=std::thread(&Server::worker,this,std::move(factory),std::move(ready));
    try{startup.get();}catch(...){owner_.join();throw;}
}
Server::~Server(){close();}
Ticket Server::submit(Request request){
    std::unique_lock<std::mutex> lock(mutex_);
    if(!stats_.accepting||stats_.queued+stats_.active>=capacity_||stats_.accepted==std::numeric_limits<std::uint64_t>::max()){
        ++stats_.rejected;throw std::runtime_error("server closed or capacity exhausted");
    }
    if(request.prompt.empty()||request.prompt.size()>1024*1024||request.options.capture_logits){
        ++stats_.rejected;throw std::invalid_argument("invalid request or server logits capture unsupported");
    }
    const auto id=stats_.accepted+1;
    Job job{id,std::move(request),Clock::now(),{}};auto future=job.promise.get_future();
    queue_.push_back(std::move(job));++stats_.accepted;++stats_.queued;
    stats_.peak_outstanding=std::max(stats_.peak_outstanding,stats_.queued+stats_.active);
    lock.unlock();cv_.notify_one();return {id,std::move(future)};
}
Metrics Server::metrics() const{std::lock_guard<std::mutex> lock(mutex_);return stats_;}
void Server::stop_accepting(){
    {std::lock_guard<std::mutex> lock(mutex_);stats_.accepting=false;}
    cv_.notify_all();
}
void Server::close(){
    std::lock_guard<std::mutex> join(join_mutex_);
    stop_accepting();if(owner_.joinable())owner_.join();
}
void Server::worker(EngineFactory factory,std::promise<void> ready){
    std::unique_ptr<Engine> engine;
    try{
        engine=factory();if(!engine)throw std::runtime_error("null engine");
        {std::lock_guard<std::mutex> lock(mutex_);stats_.accepting=true;}
        ready.set_value();
    }catch(...){ready.set_exception(std::current_exception());return;}
    for(;;){
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock,[&]{return !queue_.empty()||!stats_.accepting;});
        if(queue_.empty())break;
        auto job=std::move(queue_.front());queue_.pop_front();--stats_.queued;++stats_.active;
        const auto start=Clock::now();lock.unlock();
        Completion completion;completion.id=job.id;completion.queue_ns=ns(start-job.enqueued);
        std::exception_ptr failure;
        try{completion.result=engine->run(job.request);}catch(...){failure=std::current_exception();}
        completion.service_ns=ns(Clock::now()-start);
        // Update metrics before publishing completion; snapshot invariant holds
        // even when a client immediately submits after future.get().
        {std::lock_guard<std::mutex> done(mutex_);--stats_.active;if(failure)++stats_.failed;else ++stats_.succeeded;}
        if(failure)job.promise.set_exception(failure);else job.promise.set_value(std::move(completion));
    }
    // engine and factory are destroyed here, on the owning thread.
}
}

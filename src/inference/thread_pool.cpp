#include "data/thread_pool.hpp"
#include <algorithm>
#include <stdexcept>
namespace data::inference::mt {
namespace {
thread_local bool inside_task=false;
struct Guard { Guard(){inside_task=true;} ~Guard(){inside_task=false;} };
}
ThreadPool::ThreadPool(std::size_t workers):count_(workers) {
    if(!count_ || count_>256) throw std::invalid_argument("worker count must be 1..256");
    if(count_==1) return;
    try {
        threads_.reserve(count_);
        for(std::size_t id=0;id<count_;++id) threads_.emplace_back([this,id]{worker(id);});
    } catch(...) {stop();throw;}
}
ThreadPool::~ThreadPool(){stop();}
void ThreadPool::stop(){
    {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;}
    ready_.notify_all();
    for(auto& t:threads_) if(t.joinable())t.join();
}
void ThreadPool::parallel_for(std::size_t count,const Task& task,std::size_t grain){
    if(inside_task)throw std::logic_error("nested pool submission is unsupported");
    if(!task || !grain)throw std::invalid_argument("invalid task or grain");
    if(!count)return;
    std::lock_guard<std::mutex> submission(submit_);
    const auto active=std::min(count_,1+(count-1)/grain);
    if(active==1){Guard guard;task(0,count);return;}
    std::unique_lock<std::mutex> lock(mutex_);
    items_=count;active_=active;task_=&task;error_=nullptr;remaining_=threads_.size();++epoch_;
    ready_.notify_all();
    done_.wait(lock,[this]{return remaining_==0;});
    task_=nullptr;
    auto error=error_;error_=nullptr;
    lock.unlock();
    if(error)std::rethrow_exception(error);
}
void ThreadPool::worker(std::size_t id){
    std::size_t seen=0;
    std::unique_lock<std::mutex> lock(mutex_);
    for(;;){
        ready_.wait(lock,[&]{return stopping_||epoch_!=seen;});
        if(stopping_)return;
        seen=epoch_;const auto active=active_,n=items_;const auto* task=task_;
        lock.unlock();
        std::exception_ptr err;
        if(id<active){
            // Balanced partition, avoiding overflow of n*id.
            const auto q=n/active,r=n%active;
            const auto begin=id*q+std::min(id,r),end=begin+q+(id<r?1:0);
            try{Guard guard;(*task)(begin,end);}catch(...){err=std::current_exception();}
        }
        lock.lock();
        if(err&&!error_)error_=err;
        if(--remaining_==0)done_.notify_one();
    }
}
}

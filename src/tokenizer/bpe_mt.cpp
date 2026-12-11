#include "data/bpe_mt.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
namespace data::bpe {
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {return std::chrono::duration<double>(Clock::now()-start).count();}
class Pool {
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::vector<std::thread> threads_;
    std::function<void(unsigned)> job_;
    std::size_t generation_=0, remaining_=0;
    bool stop_=false;
    std::exception_ptr error_;
    void loop(unsigned id) {
        std::size_t seen=0;
        std::unique_lock<std::mutex> lock(mutex_);
        while(true) {
            ready_.wait(lock,[&]{return stop_ || generation_!=seen;});
            if(stop_) return;
            seen=generation_;
            lock.unlock();
            std::exception_ptr error;
            try { job_(id); } catch(...) { error=std::current_exception(); }
            lock.lock();
            if(error && !error_) error_=error;
            if(--remaining_==0) done_.notify_one();
        }
    }
    void shutdown() {
        {std::lock_guard<std::mutex> lock(mutex_); stop_=true;}
        ready_.notify_all();
        for(auto& thread:threads_) if(thread.joinable()) thread.join();
    }
public:
    explicit Pool(unsigned n) {
        try {for(unsigned i=0;i<n;++i) threads_.emplace_back([this,i]{loop(i);});}
        catch(...) {shutdown(); throw;}
    }
    ~Pool() {shutdown();}
    Pool(const Pool&)=delete;
    Pool& operator=(const Pool&)=delete;
    void run(std::function<void(unsigned)> job) {
        std::unique_lock<std::mutex> lock(mutex_);
        job_=std::move(job); error_=nullptr; remaining_=threads_.size(); ++generation_;
        ready_.notify_all();
        done_.wait(lock,[&]{return remaining_==0;});
        job_=nullptr;
        if(error_) std::rethrow_exception(error_);
    }
};
}
TrainingResult train_mt(Corpus docs,unsigned target,unsigned workers) {
    if(target<base_vocab || target>max_vocab) throw std::runtime_error("target must be 256..1024");
    if(workers<1 || workers>16) throw std::runtime_error("workers must be 1..16");
    TrainingResult result; result.input_tokens=count_tokens(docs);
    if(!result.input_tokens) throw std::runtime_error("empty training corpus");
    for(const auto& d:docs) for(auto t:d) if(t>=base_vocab) throw std::runtime_error("training must start from bytes");
    // Static longest-document-first assignment; each document has exactly one owner.
    std::vector<std::size_t> order(docs.size()); std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return docs[a].size()>docs[b].size();});
    std::vector<std::vector<std::size_t>> assigned(workers);
    std::vector<std::uint64_t> load(workers,0);
    for(auto d:order) {auto w=std::min_element(load.begin(),load.end())-load.begin(); assigned[w].push_back(d); load[w]+=docs[d].size();}
    constexpr std::size_t cells=std::size_t(max_vocab)*max_vocab;
    std::vector<std::vector<std::uint64_t>> local(workers);
    std::vector<std::uint64_t> counts(cells,0);
    Pool pool(workers);
    pool.run([&](unsigned w){local[w].resize(cells);});
    for(unsigned v=base_vocab;v<target;++v) {
        auto start=Clock::now();
        pool.run([&](unsigned w){
            auto& h=local[w];
            // Clear only active rows/columns. Newly active cells are cleared before use.
            for(unsigned a=0;a<v;++a) std::fill_n(h.data()+std::size_t(a)*max_vocab,v,std::uint64_t{0});
            for(auto d:assigned[w]) {
                const auto& seq=docs[d];
                for(std::size_t j=1;j<seq.size();++j) ++h[std::size_t(seq[j-1])*max_vocab+seq[j]];
            }
        });
        // Barrier above publishes all private histograms. Each reducer owns distinct rows.
        pool.run([&](unsigned w){
            const auto first=v*w/workers, last=v*(w+1)/workers;
            for(unsigned a=first;a<last;++a) {
                const auto row=std::size_t(a)*max_vocab;
                std::copy_n(local[0].data()+row,v,counts.data()+row);
                for(unsigned k=1;k<workers;++k)
                    for(unsigned b=0;b<v;++b) counts[row+b]+=local[k][row+b];
            }
        });
        result.histogram_seconds+=elapsed(start);
        start=Clock::now(); auto m=select_pair(counts,v); result.argmax_seconds+=elapsed(start);
        if(!m.count) throw std::runtime_error("corpus exhausted before requested vocabulary");
        start=Clock::now();
        pool.run([&](unsigned w){for(auto d:assigned[w]) merge_in_place(docs[d],m);});
        result.compact_seconds+=elapsed(start); result.merges.push_back(m);
    }
    result.output_tokens=count_tokens(docs); return result;
}
}

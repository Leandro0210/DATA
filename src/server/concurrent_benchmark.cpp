#include "data/continuous_server.hpp"
#include <atomic>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <algorithm>
using namespace data::server;
namespace {
using Clock=std::chrono::steady_clock;
using U=std::uint64_t;
U ns(Clock::duration t){return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count();}
std::string hex(const std::string& s){const char* h="0123456789abcdef";std::string out;for(unsigned char c:s){out+=h[c>>4];out+=h[c&15];}return out;}
template<class T>void arr(const std::vector<T>& a){std::cout<<'[';for(std::size_t i=0;i<a.size();++i){if(i)std::cout<<',';std::cout<<a[i];}std::cout<<']';}
std::size_t number(const char* p,std::size_t min,std::size_t max){std::string s(p);if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("invalid integer");auto n=std::stoull(s);if(n<min||n>max)throw std::invalid_argument("integer out of bounds");return static_cast<std::size_t>(n);}
Request request(std::size_t i){Request r;const char* prompts[]={"La selecci\xc3\xb3n boliviana de f\xc3\xbatbol","La selecci\xc3\xb3n boliviana de f\xc3\xbatbol","F\xc3\xbatbol\nBolivia \xf0\x9f\x87\xa7\xf0\x9f\x87\xb4"};r.prompt=prompts[i];r.options.max_new_tokens=std::array<std::size_t,3>{12,6,4}[i];r.options.seed=1337+i;if(i==1)r.options.sampling={.8,40,.9};if(i==2)r.options.sampling={1,0,.9};return r;}
// Producers announce readiness before timing. No spin or sleeps.
template<class Work> U wave(std::size_t clients,Work work){
    std::mutex mutex;std::condition_variable cv;std::size_t ready=0;bool go=false;std::vector<std::future<void>> fs;fs.reserve(clients);std::exception_ptr error;
    try{for(std::size_t i=0;i<clients;++i)fs.push_back(std::async(std::launch::async,[&,i]{{std::unique_lock<std::mutex> lock(mutex);++ready;cv.notify_all();cv.wait(lock,[&]{return go;});}work(i);}));}catch(...){error=std::current_exception();}
    Clock::time_point start;{std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{return ready==fs.size();});start=Clock::now();go=true;}cv.notify_all();
    for(auto& f:fs)try{f.get();}catch(...){if(!error)error=std::current_exception();}
    const auto elapsed=ns(Clock::now()-start);if(error)std::rethrow_exception(error);return elapsed;
}
struct Row{BatchCompletion value;U client_ns=0;};
void row(const Row& row,std::size_t i,std::size_t j){const auto& c=row.value;const auto& x=c.completion;const auto& r=x.result;std::cout<<"{\"client\":"<<i<<",\"request\":"<<j<<",\"case\":"<<(i+j)%3<<",\"id\":"<<x.id<<",\"slot\":"<<c.slot<<",\"client_ns\":"<<row.client_ns<<",\"queue_ns\":"<<x.queue_ns<<",\"service_ns\":"<<x.service_ns<<",\"ttft_ns\":"<<c.ttft_ns<<",\"itl_ns\":";arr(c.itl_ns);std::cout<<",\"decode_batch_sizes\":";arr(c.decode_batch_sizes);std::cout<<",\"prompt_ids\":";arr(r.prompt_ids);std::cout<<",\"generated_ids\":";arr(r.generated_ids);std::cout<<",\"continuation_hex\":\""<<hex(r.continuation)<<"\",\"position\":"<<r.position<<",\"stop_reason\":\""<<r.stop_reason<<"\"}";}
void server(int argc,char** argv){
    if(argc!=9)throw std::invalid_argument("server WEIGHTS MERGES BACKEND CLIENTS POLICY WARMUPS RUNS");
    std::string backend=argv[4],policy=argv[6];auto clients=number(argv[5],1,16),warm=number(argv[7],1,20),runs=number(argv[8],1,100);if(policy!="fifo"&&policy!="static"&&policy!="continuous")throw std::invalid_argument("policy");const std::size_t slots=policy=="fifo"?1:4,requests=6;
    ContinuousServer s(std::max(clients,slots),slots,data::bpe::load_merges(argv[3]),[&]{return make_batch_backend(argv[2],backend,slots);},policy=="continuous");
    std::cout<<"{\"backend\":\""<<backend<<"\",\"policy\":\""<<policy<<"\",\"clients\":"<<clients<<",\"slots\":"<<slots<<",\"warmups\":"<<warm<<",\"runs\":"<<runs<<",\"requests_per_client\":"<<requests<<",\"rounds\":[";
    for(std::size_t k=0;k<warm+runs;++k){auto before=s.metrics();std::vector<Row> rows(clients*requests);auto elapsed=wave(clients,[&](std::size_t i){for(std::size_t j=0;j<requests;++j){auto r=request((i+j)%3);auto start=Clock::now();auto ticket=s.submit(std::move(r));auto completion=ticket.future.get();auto end=Clock::now();if(ticket.id!=completion.completion.id)throw std::runtime_error("ticket id");rows[i*requests+j]={std::move(completion),ns(end-start)};}});auto after=s.metrics();
        if(k)std::cout<<',';
        std::cout<<"{\"round\":"<<k<<",\"warmup\":"<<(k<warm?"true":"false")<<",\"elapsed_ns\":"<<elapsed<<",\"metrics\":{\"accepted\":"<<after.requests.accepted-before.requests.accepted<<",\"succeeded\":"<<after.requests.succeeded-before.requests.succeeded<<",\"failed\":"<<after.requests.failed-before.requests.failed<<",\"rejected\":"<<after.requests.rejected-before.requests.rejected<<",\"active\":"<<after.requests.active<<",\"queued\":"<<after.requests.queued<<",\"peak_active_cumulative\":"<<after.peak_active<<",\"peak_outstanding_cumulative\":"<<after.requests.peak_outstanding<<",\"cache_bytes\":"<<after.cache_bytes<<",\"generated_tokens\":"<<after.generated_tokens-before.generated_tokens<<",\"refills\":"<<after.refills_while_active-before.refills_while_active<<",\"slot_reuses\":"<<after.slot_reuses-before.slot_reuses<<",\"decode_histogram\":";auto hist=after.decode_histogram;for(std::size_t i=0;i<hist.size();++i)hist[i]-=before.decode_histogram[i];arr(hist);std::cout<<"},\"rows\":[";
        for(std::size_t i=0;i<clients;++i){for(std::size_t j=0;j<requests;++j){if(i||j)std::cout<<',';row(rows[i*requests+j],i,j);}}std::cout<<"]}";
    }s.close();auto m=s.metrics().requests;if(m.accepting||m.active||m.queued||m.accepted!=m.succeeded||m.failed||m.rejected)throw std::runtime_error("final metrics");std::cout<<"],\"closed\":true}\n";
}
void counters(int argc,char** argv){if(argc!=6)throw std::invalid_argument("counters CLIENTS UPDATES WARMUPS RUNS");auto clients=number(argv[2],1,16),updates=number(argv[3],1,10000000),warm=number(argv[4],1,20),runs=number(argv[5],1,100);std::cout<<"{\"clients\":"<<clients<<",\"updates_per_client\":"<<updates<<",\"warmups\":"<<warm<<",\"runs\":"<<runs<<",\"rows\":[";
    for(std::size_t k=0;k<warm+runs;++k){for(std::size_t j=0;j<2;++j){bool atomic=(k+j)%2;std::atomic<U> a{0};U m=0;std::mutex mutex;auto elapsed=wave(clients,[&](std::size_t){if(atomic){for(std::size_t n=0;n<updates;++n)a.fetch_add(1,std::memory_order_relaxed);}else{for(std::size_t n=0;n<updates;++n){std::lock_guard<std::mutex> lock(mutex);++m;}}});auto count=atomic?a.load(std::memory_order_relaxed):m;if(count!=clients*updates)throw std::runtime_error("lost counter update");if(k||j)std::cout<<',';std::cout<<"{\"round\":"<<k<<",\"warmup\":"<<(k<warm?"true":"false")<<",\"mode\":\""<<(atomic?"atomic":"mutex")<<"\",\"elapsed_ns\":"<<elapsed<<",\"count\":"<<count<<"}";}}std::cout<<"]}\n";
}
}
int main(int argc,char** argv){try{if(argc<2)throw std::invalid_argument("server or counters");std::string mode=argv[1];if(mode=="server")server(argc,argv);else if(mode=="counters")counters(argc,argv);else throw std::invalid_argument("mode");return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

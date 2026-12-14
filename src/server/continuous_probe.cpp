#include "data/continuous_server.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <array>
#include <stdexcept>
#include <algorithm>
using namespace data::server;
namespace {
using data::inference::generation::IDs;
using data::inference::generation::Options;
std::string hex(const std::string& s){const char* h="0123456789abcdef";std::string out;for(unsigned char c:s){out+=h[c>>4];out+=h[c&15];}return out;}
template<class T>void arr(const std::vector<T>& v){std::cout<<'[';for(std::size_t i=0;i<v.size();++i){if(i)std::cout<<',';std::cout<<v[i];}std::cout<<']';}
Request req(std::size_t i){Request r;const char* prompts[]={"La selecci\xc3\xb3n boliviana de f\xc3\xbatbol","La selecci\xc3\xb3n boliviana de f\xc3\xbatbol","F\xc3\xbatbol\nBolivia \xf0\x9f\x87\xa7\xf0\x9f\x87\xb4","Bolivia"};r.prompt=prompts[i];r.options.max_new_tokens=std::array<std::size_t,4>{12,6,4,0}[i];r.options.seed=1337+i;if(i==1)r.options.sampling={.8,40,.9};if(i==2)r.options.sampling={1,0,.9};return r;}
// Diagnostic-only first-prefill barrier: lets every client enqueue two jobs
// before processing the first wave; never used in performance measurements.
class Gated final:public BatchBackend {
    std::unique_ptr<BatchBackend> inner_;std::shared_future<void> gate_;bool first_=true;
public:
    Gated(std::unique_ptr<BatchBackend> inner,std::shared_future<void> gate):inner_(std::move(inner)),gate_(std::move(gate)){}
    std::size_t context()const noexcept override{return inner_->context();}std::size_t vocab()const noexcept override{return inner_->vocab();}std::size_t cache_bytes()const noexcept override{return inner_->cache_bytes();}
    std::vector<float> prefill(std::size_t s,const IDs& ids)override{if(first_){first_=false;gate_.wait();}return inner_->prefill(s,ids);}
    std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& ids)override{return inner_->decode(ids);}void reset(std::size_t s)noexcept override{inner_->reset(s);}
};
void print(const BatchCompletion& c,std::size_t client,std::size_t round,std::size_t which){const auto& x=c.completion;const auto& r=x.result;std::cout<<"{\"client\":"<<client<<",\"round\":"<<round<<",\"case\":"<<which<<",\"id\":"<<x.id<<",\"slot\":"<<c.slot<<",\"queue_ns\":"<<x.queue_ns<<",\"service_ns\":"<<x.service_ns<<",\"ttft_ns\":"<<c.ttft_ns<<",\"itl_ns\":";arr(c.itl_ns);std::cout<<",\"decode_batch_sizes\":";arr(c.decode_batch_sizes);std::cout<<",\"prompt_ids\":";arr(r.prompt_ids);std::cout<<",\"generated_ids\":";arr(r.generated_ids);std::cout<<",\"continuation_hex\":\""<<hex(r.continuation)<<"\",\"position\":"<<r.position<<",\"stop_reason\":\""<<r.stop_reason<<"\"}";}
}
int main(int argc,char** argv){try{
    if(argc!=7)throw std::invalid_argument("WEIGHTS MERGES BACKEND CLIENTS SLOTS continuous|static");std::size_t clients=std::stoul(argv[4]),slots=std::stoul(argv[5]);std::string backend=argv[3],policy=argv[6];if(!clients||clients>16||!slots||slots>16||(policy!="continuous"&&policy!="static"))throw std::invalid_argument("invalid probe controls");
    std::promise<void> release;auto gate=release.get_future().share();ContinuousServer s(2*clients+slots+2,slots,data::bpe::load_merges(argv[2]),[&]{return std::make_unique<Gated>(make_batch_backend(argv[1],backend,slots),gate);},policy=="continuous");
    std::vector<std::future<std::array<BatchTicket,2>>> submissions;std::exception_ptr err;
    try{for(std::size_t i=0;i<clients;++i)submissions.push_back(std::async(std::launch::async,[&,i]{return std::array<BatchTicket,2>{s.submit(req(i%4)),s.submit(req((i+1)%4))};}));}catch(...){err=std::current_exception();}
    std::vector<std::array<BatchTicket,2>> tickets;for(auto& f:submissions){try{tickets.push_back(f.get());}catch(...){err=std::current_exception();}}
    release.set_value();if(err)std::rethrow_exception(err);
    std::cout<<"{\"backend\":\""<<backend<<"\",\"policy\":\""<<policy<<"\",\"clients\":"<<clients<<",\"slots\":"<<slots<<",\"rows\":[";bool first=true;
    for(std::size_t i=0;i<clients;++i)for(std::size_t j=0;j<2;++j){auto row=tickets[i][j].future.get();if(row.completion.id!=tickets[i][j].id)throw std::runtime_error("ticket ID mismatch");if(!first)std::cout<<',';first=false;print(row,i,j,(i+j)%4);}
    auto bad=req(0);bad.options.sampling.temperature=-1;auto failure=s.submit(bad);bool rejected=false;try{(void)failure.future.get();}catch(const std::invalid_argument&){rejected=true;}if(!rejected)throw std::runtime_error("bad request accepted");auto recovery=s.submit(req(0));s.close();auto row=recovery.future.get();std::cout<<',';print(row,clients,0,0);
    auto m=s.metrics();auto r=m.requests;std::cout<<"],\"failed_id\":"<<failure.id<<",\"metrics\":{\"accepted\":"<<r.accepted<<",\"succeeded\":"<<r.succeeded<<",\"failed\":"<<r.failed<<",\"rejected\":"<<r.rejected<<",\"queued\":"<<r.queued<<",\"active\":"<<r.active<<",\"accepting\":"<<(r.accepting?"true":"false")<<",\"peak_outstanding\":"<<r.peak_outstanding<<",\"peak_active\":"<<m.peak_active<<",\"cache_bytes\":"<<m.cache_bytes<<",\"slot_reuses\":"<<m.slot_reuses<<",\"refills_while_active\":"<<m.refills_while_active<<",\"generated_tokens\":"<<m.generated_tokens<<",\"decode_histogram\":";arr(m.decode_histogram);std::cout<<"}}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

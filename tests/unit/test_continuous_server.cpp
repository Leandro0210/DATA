#include "data/continuous_server.hpp"
#include <atomic>
#include <iostream>
#include <stdexcept>
using namespace data::server;
using data::inference::generation::IDs;
namespace {
void need(bool ok){if(!ok)throw std::runtime_error("continuous invariant");}
struct Control {std::promise<void> entered,release;std::atomic<bool> destroyed{false};std::shared_future<void> gate=release.get_future().share();};
class Fake final:public BatchBackend {
    Control& c_;std::thread::id owner_=std::this_thread::get_id();std::vector<std::size_t> pos_=std::vector<std::size_t>(4);bool first_=true;
    void owner(){need(owner_==std::this_thread::get_id());}
    std::vector<float> logits(std::size_t s){std::vector<float> v(256,-1);v[(pos_[s]+32)%256]=1;return v;}
public:
    explicit Fake(Control& c):c_(c){}~Fake(){if(owner_!=std::this_thread::get_id())std::terminate();c_.destroyed=true;}
    std::size_t context()const noexcept override{return 32;}std::size_t vocab()const noexcept override{return 256;}std::size_t cache_bytes()const noexcept override{return 4096;}
    std::vector<float> prefill(std::size_t s,const IDs& ids)override{owner();need(!pos_[s]);if(first_){first_=false;c_.entered.set_value();c_.gate.wait();}pos_[s]=ids.size();return logits(s);}
    std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& items)override{owner();std::vector<std::vector<float>> out;for(auto item:items){need(pos_[item.slot]>0);++pos_[item.slot];out.push_back(logits(item.slot));}return out;}
    void reset(std::size_t s)noexcept override{if(owner_!=std::this_thread::get_id())std::terminate();pos_[s]=0;}
};
Request req(std::size_t n,std::size_t count){Request r;r.prompt=std::string(n,'a');r.options.max_new_tokens=count;return r;}
void check(const BatchCompletion& c,std::size_t n,std::size_t count){auto& r=c.completion.result;need(r.prompt_ids.size()==n&&r.generated_ids.size()==count&&r.position==(count?n+count-1:0));need(c.itl_ns.size()==(count?count-1:0));need(c.decode_batch_sizes.size()==c.itl_ns.size());for(std::size_t i=0;i<count;++i)need(r.generated_ids[i]==int(n+i+32));}
void exercise(bool continuous){Control c;ContinuousServer s(10,4,{},[&]{return std::make_unique<Fake>(c);},continuous);auto entered=c.entered.get_future();auto first=s.submit(req(2,12));entered.get();std::vector<BatchTicket> rest;for(std::size_t i=0;i<8;++i)rest.push_back(s.submit(req(i+1,i%3+2)));auto bad=req(1,1);bad.options.sampling.temperature=-1;auto failure=s.submit(bad);bool full=false;try{(void)s.submit(req(1,1));}catch(const std::runtime_error&){full=true;}c.release.set_value();need(full);s.stop_accepting();auto a=std::async(std::launch::async,[&]{s.close();});s.close();a.get();check(first.future.get(),2,12);for(std::size_t i=0;i<rest.size();++i)check(rest[i].future.get(),i+1,i%3+2);bool failed=false;try{(void)failure.future.get();}catch(const std::invalid_argument&){failed=true;}need(failed&&c.destroyed);auto m=s.metrics();need(m.requests.accepted==10&&m.requests.succeeded==9&&m.requests.failed==1&&m.requests.rejected==1&&!m.requests.active&&!m.requests.queued&&!m.requests.accepting&&m.peak_active==4&&m.slot_reuses>0&&m.decode_histogram[4]>0);need(continuous?m.refills_while_active>0:m.refills_while_active==0);std::cout<<"PASS: "<<(continuous?"continuous":"static")<<" batch, refill, FIFO admissions, isolated state, full queue, exception and drain\n";}
}
int main(){try{exercise(true);exercise(false);return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

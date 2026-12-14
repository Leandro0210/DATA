#include "data/request_server.hpp"
#include <atomic>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
using namespace data::server;
using data::inference::generation::Result;
void check(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class F> void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,"expected exception");}
struct Shared {
    std::thread::id owner;
    std::atomic<bool> destroyed{false},wrong_owner{false};
    std::mutex mutex;
    std::condition_variable cv;
    bool entered=false,release=false;
    std::vector<std::string> order;
};
class Mock final: public Engine {
    Shared& s_;
public:
    explicit Mock(Shared& s):s_(s){s_.owner=std::this_thread::get_id();}
    ~Mock() override{if(s_.owner!=std::this_thread::get_id())s_.wrong_owner=true;s_.destroyed=true;}
    Result run(const Request& r) override{
        check(s_.owner==std::this_thread::get_id(),"engine owner");
        s_.order.push_back(r.prompt);
        if(r.prompt=="gate") {std::unique_lock<std::mutex> lock(s_.mutex);s_.entered=true;s_.cv.notify_all();s_.cv.wait(lock,[&]{return s_.release;});}
        if(r.prompt=="fail")throw std::runtime_error("mock failure");
        Result o;o.continuation=r.prompt+":"+std::to_string(r.options.seed);o.stop_reason="max_new_tokens";return o;
    }
};
Request req(std::string p,std::uint64_t seed=1337){Request r;r.prompt=std::move(p);r.options.seed=seed;return r;}
void invariant(const Metrics& m){check(m.accepted==m.succeeded+m.failed+m.queued+m.active,"metric conservation");check(m.active<=1,"single worker");}
void clients(std::size_t count){
    Shared s;Server server(count,[&]{return std::make_unique<Mock>(s);});
    check(s.owner!=std::this_thread::get_id(),"factory runs on worker");
    std::vector<std::thread> threads;std::vector<std::vector<std::uint64_t>> ids(count);std::vector<std::exception_ptr> errors(count);
    std::mutex start_mutex;std::condition_variable start_cv;std::size_t ready=0;bool go=false;
    for(std::size_t i=0;i<count;++i)threads.emplace_back([&,i]{try{
        {std::unique_lock<std::mutex> lock(start_mutex);++ready;start_cv.notify_all();start_cv.wait(lock,[&]{return go;});}
        for(std::size_t j=0;j<12;++j){auto p=std::to_string(i)+"/"+std::to_string(j);auto seed=i*100+j;auto t=server.submit(req(p,seed));auto c=t.future.get();check(c.id==t.id&&c.result.continuation==p+":"+std::to_string(seed),"request isolation");ids[i].push_back(c.id);invariant(server.metrics());}
    }catch(...){errors[i]=std::current_exception();}});
    {std::unique_lock<std::mutex> lock(start_mutex);start_cv.wait(lock,[&]{return ready==count;});go=true;}start_cv.notify_all();
    for(auto& t:threads)t.join();
    server.close();
    for(auto e:errors)if(e)std::rethrow_exception(e);
    std::set<std::uint64_t> unique;for(auto& v:ids)unique.insert(v.begin(),v.end());
    check(unique.size()==count*12&&*unique.begin()==1&&*unique.rbegin()==count*12,"unique contiguous ids");
    auto m=server.metrics();invariant(m);check(m.succeeded==count*12&&m.failed==0&&m.rejected==0&&m.peak_outstanding<=count&&!m.accepting,"client metrics");
    check(s.destroyed&&!s.wrong_owner,"owner destruction");
    std::cout<<"PASS: "<<count<<" clients, "<<m.succeeded<<" unique completions\n";
}
void drain(){
    Shared s;Server server(3,[&]{return std::make_unique<Mock>(s);});
    auto a=server.submit(req("gate"));
    {std::unique_lock<std::mutex> lock(s.mutex);s.cv.wait(lock,[&]{return s.entered;});}
    // Do not leave the worker blocked even if an assertion fails.
    std::exception_ptr err;Ticket b{},c{};
    try{b=server.submit(req("fail"));c=server.submit(req("last"));auto m=server.metrics();invariant(m);check(m.queued==2&&m.active==1&&m.peak_outstanding==3,"bounded queue");rejects([&]{server.submit(req("overflow"));});}catch(...){err=std::current_exception();}
    // Stop admissions while the first request is blocked and two are queued.
    server.stop_accepting();
    try{auto m=server.metrics();check(!m.accepting&&m.queued==2&&m.active==1,"stop with pending work");rejects([&]{server.submit(req("draining"));});}catch(...){if(!err)err=std::current_exception();}
    std::thread closer([&]{server.close();});
    std::thread closer2([&]{server.close();});
    {std::lock_guard<std::mutex> lock(s.mutex);s.release=true;}s.cv.notify_all();closer.join();closer2.join();server.close();if(err)std::rethrow_exception(err);
    check(a.future.get().result.continuation=="gate:1337","first completion");rejects([&]{b.future.get();});check(c.future.get().result.continuation=="last:1337","later request survives exception");rejects([&]{server.submit(req("closed"));});
    auto m=server.metrics();invariant(m);check(m.accepted==3&&m.succeeded==2&&m.failed==1&&m.rejected==3&&!m.accepting&&m.queued==0&&m.active==0,"drain metrics");check(s.order==std::vector<std::string>({"gate","fail","last"}),"FIFO order");check(s.destroyed&&!s.wrong_owner,"drain destruction");
    std::cout<<"PASS: FIFO, capacity, exception propagation, drain and closed rejection\n";
}
int main(){try{
    rejects([]{Server x(0,[]()->std::unique_ptr<Engine>{return {};});});
    rejects([]{Server x(1,{});});
    rejects([]{Server x(1,[]()->std::unique_ptr<Engine>{throw std::runtime_error("startup");});});
    rejects([]{Server x(1,[]()->std::unique_ptr<Engine>{return {};});});
    {Shared s;Server x(1,[&]{return std::make_unique<Mock>(s);});rejects([&]{x.submit(req(""));});auto r=req("trace");r.options.capture_logits=true;rejects([&]{x.submit(r);});x.close();check(x.metrics().rejected==2,"invalid request count");}
    for(auto n:{1u,4u,16u})clients(n);
    drain();
    {Shared s;std::future<Completion> f;{Server x(1,[&]{return std::make_unique<Mock>(s);});f=x.submit(req("destructor")).future;}check(f.get().result.continuation=="destructor:1337"&&s.destroyed&&!s.wrong_owner,"destructor drains");}
    std::cout<<"PASS: startup errors and invalid requests\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

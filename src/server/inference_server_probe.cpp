#include "data/inference_engine.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace {
using namespace data::server;
using data::inference::generation::Options;
struct Case {std::string prompt;Options options;};
const std::array<Case,4> cases{{
    {u8"La selección boliviana de fútbol",{6,{0,0,1},1337,false}},
    {u8"La selección boliviana de fútbol",{6,{.8,40,.9},1338,false}},
    {u8"Fútbol\nBolivia 🇧🇴",{4,{1,0,.9},1339,false}},
    {"Bolivia",{0,{0,0,1},1340,false}}
}};
std::string hex(const std::string& s){std::string r;const char* d="0123456789abcdef";for(unsigned char c:s){r+=d[c>>4];r+=d[c&15];}return r;}
template<class T> void array(const std::vector<T>& xs){std::cout<<'[';bool first=true;for(auto x:xs){if(!first)std::cout<<',';first=false;std::cout<<x;}std::cout<<']';}
struct Row {std::size_t client,round,which;Completion completion;};
Row perform(Server& s,std::size_t client,std::size_t round,std::size_t which){
    const auto& c=cases.at(which);auto ticket=s.submit({c.prompt,c.options});auto result=ticket.future.get();
    if(ticket.id!=result.id)throw std::runtime_error("ticket mismatch");
    return {client,round,which,std::move(result)};
}
void print(const Row& r){const auto& c=r.completion;const auto& x=c.result;
    if(!x.logits.empty())throw std::runtime_error("unexpected capture");
    std::cout<<"{\"client\":"<<r.client<<",\"round\":"<<r.round<<",\"case\":"<<r.which<<",\"id\":"<<c.id<<",\"queue_ns\":"<<c.queue_ns<<",\"service_ns\":"<<c.service_ns<<",\"prompt_ids\":";array(x.prompt_ids);std::cout<<",\"generated_ids\":";array(x.generated_ids);std::cout<<",\"continuation_hex\":\""<<hex(x.continuation)<<"\",\"position\":"<<x.position<<",\"stop_reason\":\""<<x.stop_reason<<"\"}";
}
}
int main(int argc,char** argv){try{
    if(argc!=5)throw std::invalid_argument("usage: data_inference_server_probe WEIGHTS MERGES BACKEND CLIENTS(1|4|16)");
    const std::string count=argv[4];if(count!="1"&&count!="4"&&count!="16")throw std::invalid_argument("client count");
    const auto clients=static_cast<std::size_t>(std::stoul(count));
    Server s(clients+1,inference_factory({argv[1],argv[2],argv[3],2}));
    std::promise<void> start;auto gate=start.get_future().share();std::vector<std::future<std::vector<Row>>> jobs;jobs.reserve(clients);
    try{for(std::size_t i=0;i<clients;++i)jobs.push_back(std::async(std::launch::async,[&,i,gate]{gate.get();std::vector<Row> rows;for(std::size_t r=0;r<2;++r)rows.push_back(perform(s,i,r,(i+r)%cases.size()));return rows;}));}
    catch(...){start.set_value();throw;}
    start.set_value();std::vector<Row> rows;for(auto& j:jobs){auto result=j.get();for(auto& r:result)rows.push_back(std::move(r));}
    auto bad=cases[0].options;bad.sampling.temperature=-1;auto failed=s.submit({cases[0].prompt,bad});bool rejected=false;try{(void)failed.future.get();}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("invalid sampling accepted");
    rows.push_back(perform(s,clients,0,0));s.close();const auto m=s.metrics();
    if(m.accepted!=2*clients+2||m.succeeded!=2*clients+1||m.failed!=1||m.rejected||m.queued||m.active||m.accepting)throw std::runtime_error("metrics invariant");
    std::cout<<"{\"backend\":\""<<argv[3]<<"\",\"clients\":"<<clients<<",\"failed_id\":"<<failed.id<<",\"metrics\":{\"accepted\":"<<m.accepted<<",\"succeeded\":"<<m.succeeded<<",\"failed\":"<<m.failed<<",\"rejected\":"<<m.rejected<<",\"peak_outstanding\":"<<m.peak_outstanding<<",\"queued\":"<<m.queued<<",\"active\":"<<m.active<<",\"accepting\":false},\"rows\":[";
    bool first=true;for(const auto& r:rows){if(!first)std::cout<<',';first=false;print(r);}std::cout<<"]}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

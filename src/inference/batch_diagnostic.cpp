#include "data/batch_backend.hpp"
#include "data/cpu_cache.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace data::server;
using namespace data::inference;
using S=std::size_t;
namespace {
void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void floats(const std::vector<float>& a){std::cout<<'[';for(S i=0;i<a.size();++i){if(i)std::cout<<',';std::cout<<a[i];}std::cout<<']';}
void compare(const std::vector<float>& actual,const cpu::Matrix& expected,S slot,S pos,S width,const char* phase,bool& first){need(actual.size()==expected.size(),"shape");std::vector<float> ref(expected.data(),expected.data()+expected.size());for(S i=0;i<ref.size();++i)need(std::isfinite(actual[i])&&std::isfinite(ref[i])&&std::abs(actual[i]-ref[i])<=.001+.0001*std::abs(ref[i]),"logit mismatch");need(std::max_element(actual.begin(),actual.end())-actual.begin()==std::max_element(ref.begin(),ref.end())-ref.begin(),"argmax mismatch");if(!first)std::cout<<',';first=false;std::cout<<"{\"phase\":\""<<phase<<"\",\"slot\":"<<slot<<",\"position\":"<<pos<<",\"width\":"<<width<<",\"actual\":";floats(actual);std::cout<<",\"reference\":";floats(ref);std::cout<<'}';}
}
int main(int argc,char** argv){try{need(argc==3,"WEIGHTS BACKEND");auto model=ModelWeights::load(argv[1]);auto b=make_batch_backend(argv[1],argv[2],16);std::vector<std::unique_ptr<cpu::InferenceState>> ref;for(S i=0;i<16;++i)ref.push_back(std::make_unique<cpu::InferenceState>(model));std::cout<<std::setprecision(9)<<"{\"backend\":\""<<argv[2]<<"\",\"cache_bytes\":"<<b->cache_bytes()<<",\"rows\":[";bool first=true;
    auto prefill=[&](S s,S n){generation::IDs ids;for(S j=0;j<n;++j)ids.push_back(int((s*17+j*13+5)%b->vocab()));auto actual=b->prefill(s,ids);auto expected=ref[s]->prefill(ids);compare(actual,expected,s,n,1,"prefill",first);};
    for(S i=0;i<16;++i)prefill(i,1+i%9);
    int invalid=0;auto reject=[&](auto f){try{f();}catch(const std::exception&){++invalid;return;}throw std::runtime_error("invalid call accepted");};
    reject([&]{b->decode({});});reject([&]{b->decode({{0,1},{0,2}});});reject([&]{b->decode({{16,0}});});reject([&]{b->decode({{0,-1}});});reject([&]{b->prefill(0,{1});});
    for(S width:{1,2,4,8,16}){std::vector<DecodeItem> items;for(S i=0;i<width;++i){S s=15-i;items.push_back({s,int((width*19+i*11)%b->vocab())});}auto logits=b->decode(items);need(logits.size()==width,"batch shape");for(S i=0;i<width;++i){auto a=items[i];auto y=ref[a.slot]->decode_step(a.token);compare(logits[i],y,a.slot,ref[a.slot]->position(),width,"decode",first);}}
    b->reset(15);ref[15]->reset();reject([&]{b->decode({{15,1}});});prefill(15,b->context());reject([&]{b->decode({{15,1}});});b->reset(15);ref[15]->reset();prefill(15,2);auto rows=b->decode({{15,3},{1,4}});for(S i=0;i<2;++i){S slot=i?1:15;auto y=ref[slot]->decode_step(i?4:3);compare(rows[i],y,slot,ref[slot]->position(),2,"reuse",first);}need(invalid==7,"invalid count");std::cout<<"],\"invalid\":"<<invalid<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

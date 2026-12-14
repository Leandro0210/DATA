#include "data/generation.hpp"
#include <iostream>
#include <stdexcept>
using namespace data::inference::generation;
void check(bool ok){if(!ok)throw std::runtime_error("generation test failed");}
template<class F> void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
int main(){try{
    std::vector<data::bpe::Merge> merges={{'a','b',256,1}};
    std::size_t pos=0,pre=0,dec=0;auto row=[](){std::vector<float> x(257,-1);x[256]=3;return x;};
    Backend b{3,257,[&](const IDs& ids){++pre;pos=ids.size();return row();},[&](std::int32_t t){check(t==256);++dec;++pos;return row();},[&](){return pos;}};
    auto r=generate("ab",merges,b,{9,{0,0,1},1,true});check(r.prompt_ids==IDs{256}&&r.generated_ids==IDs({256,256,256})&&r.continuation=="ababab"&&r.position==3&&r.logits.size()==3&&r.stop_reason=="context_limit"&&pre==1&&dec==2);
    rejects([&]{generate("ab",merges,b,{});});pos=0;
    r=generate("ababab",merges,b,{4,{0,0,1},1,false});check(r.generated_ids==IDs{256}&&r.position==3&&dec==2&&r.logits.empty());pos=0;
    r=generate("ab",merges,b,{0,{0,0,1},1,true});check(r.generated_ids.empty()&&r.position==0&&pre==2&&r.stop_reason=="max_new_tokens");
    rejects([&]{generate("",merges,b,{});});rejects([&]{generate("abcdx",merges,b,{});});rejects([&]{generate("a",{},b,{});});rejects([&]{generate("a",merges,b,{1,{1,258,1},1,false});});
    auto bad=b;bad.prefill=[&](const IDs&){return row();};rejects([&]{generate("a",merges,bad,{});});
    std::cout<<"PASS: BPE, generation, context, zero tokens, state and invalid input\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

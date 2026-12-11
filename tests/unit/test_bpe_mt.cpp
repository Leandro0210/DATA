#include "data/bpe_mt.hpp"
#include <iostream>
#include <stdexcept>
#include <random>
using namespace data::bpe;
void check(bool ok,const char* message){if(!ok) throw std::runtime_error(message);}
template<class F> void rejects(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
void equivalent(const Corpus& docs,unsigned target,unsigned workers) {
    auto a=train(docs,target), b=train_mt(docs,target,workers);
    check(a.input_tokens==b.input_tokens && a.output_tokens==b.output_tokens && a.merges.size()==b.merges.size(),"counts differ");
    for(std::size_t i=0;i<a.merges.size();++i){auto x=a.merges[i],y=b.merges[i];check(x.left==y.left && x.right==y.right && x.id==y.id && x.count==y.count,"merge differs");}
}
int main(){try{
    for(unsigned w:{1u,2u,4u,8u,16u}) {
        equivalent({bytes_to_tokens("banana"),bytes_to_tokens("aaaaa")},259,w);
        equivalent({bytes_to_tokens("ab"),bytes_to_tokens("cd"),{}},258,w);
        equivalent({bytes_to_tokens("a"),bytes_to_tokens("b")},256,w);
        auto text=std::string(u8"fútbol ñ ⚽")+std::string("\0\xff",2);
        equivalent({bytes_to_tokens(text+text+text),bytes_to_tokens(text)},266,w);
        rejects([&]{train_mt({bytes_to_tokens("a"),bytes_to_tokens("b")},257,w);});
        std::cout<<"PASS: ties, overlap, document boundaries, binary UTF-8, idle workers: "<<w<<" workers\n";
    }
    Corpus docs; std::mt19937 rng(1337);
    for(unsigned d=0;d<19;++d){Sequence s;for(unsigned i=0;i<(d+1)*117;++i)s.push_back(static_cast<Token>(rng()%256));docs.push_back(s);}
    for(unsigned w:{1u,2u,4u,8u}) equivalent(docs,320,w);
    std::cout<<"PASS: deterministic randomized unequal document sizes\n";
    rejects([]{train_mt({{1,2}},257,0);}); rejects([]{train_mt({{1,2}},257,17);});
    rejects([]{train_mt({},256,2);}); rejects([]{train_mt({{256}},257,2);}); rejects([]{train_mt({{1,2}},1025,2);});
    std::cout<<"PASS: invalid inputs and worker count\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

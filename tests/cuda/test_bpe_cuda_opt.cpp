#include "data/bpe_cuda_opt.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace data::bpe;
void check(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void rejects(F f){bool bad=false;try{f();}catch(const std::exception&){bad=true;}check(bad,"expected rejection");}
void equivalent(const Corpus& d,unsigned target){auto a=train(d,target),b=train_cuda_optimized(d,target);check(a.input_tokens==b.input_tokens && a.output_tokens==b.output_tokens && a.merges.size()==b.merges.size(),"counts differ");for(std::size_t i=0;i<a.merges.size();++i){auto x=a.merges[i],y=b.merges[i];check(x.left==y.left && x.right==y.right && x.id==y.id && x.count==y.count,"merge differs");}}
int main(){try{
    equivalent({bytes_to_tokens("banana"),bytes_to_tokens("aaaaa")},259);
    equivalent({bytes_to_tokens("ab"),{},bytes_to_tokens("cd")},258);
    equivalent({bytes_to_tokens("a"),bytes_to_tokens("b")},256);
    rejects([]{train_cuda_optimized({{1},{2}},257);});
    std::cout<<"PASS: ties, overlap, boundaries, empty documents, exhaustion\n";
    std::string s(65539,'a');equivalent({bytes_to_tokens(s),bytes_to_tokens("aaa"),bytes_to_tokens("aaaa")},265);
    std::cout<<"PASS: equal runs, multi-level scan, partial blocks\n";
    std::string u=std::string(u8"fútbol ñ ⚽")+std::string("\0\xff",2);equivalent({bytes_to_tokens(u+u+u),bytes_to_tokens(u)},266);
    Corpus d;std::mt19937 rng(1337);for(unsigned i=0;i<19;++i){Sequence a;for(unsigned j=0;j<(i+1)*411;++j)a.push_back(static_cast<Token>(rng()%256));d.push_back(a);}equivalent(d,320);
    std::cout<<"PASS: UTF-8 and randomized unequal lengths\n";
    rejects([]{train_cuda_optimized({},256);});rejects([]{train_cuda_optimized({{256}},257);});rejects([]{train_cuda_optimized({{1,2}},1025);});
    for(unsigned n:{31u,32u,33u,255u,256u,257u,65535u,65536u,65537u}){
        std::string a;for(unsigned i=0;i<n;++i)a+=i%3?'a':'b';
        equivalent({bytes_to_tokens(a),bytes_to_tokens("aaaabbbb")},260);
    }
    std::cout<<"PASS: warp and block boundary cases\n";
    std::cout<<"PASS: invalid inputs\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

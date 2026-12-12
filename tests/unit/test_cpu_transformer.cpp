#include "data/cpu_transformer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace data::inference;
using namespace data::inference::cpu;
namespace {
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void put32(std::string& s,std::size_t pos,std::uint32_t v){for(unsigned i=0;i<4;++i)s.at(pos+i)=static_cast<char>((v>>(8*i))&255);}
void putf(std::string& s,std::size_t i,float v){std::uint32_t bits;std::memcpy(&bits,&v,4);put32(s,36+4*i,bits);}
ModelWeights fixture(bool nontrivial,std::uint32_t window){
    // V=5,D=2,L=2,H=1,C=3,W=2: 188 floats (independent layout).
    std::string raw(36+188*4,'\0');raw.replace(0,4,"TLLM");
    const std::uint32_t h[]={1,5,2,2,1,3,2,window};
    for(std::size_t i=0;i<8;++i)put32(raw,4+4*i,h[i]);
    if(nontrivial) for(std::size_t i=0;i<188;++i)putf(raw,i,static_cast<float>(static_cast<int>(i%13)-6)*.03125f);
    // Token 0=(1,-1), token 1=(-1,1), token 2=(0,0).
    putf(raw,0,1);putf(raw,1,-1);putf(raw,2,-1);putf(raw,3,1);putf(raw,4,0);putf(raw,5,0);
    putf(raw,184,1);putf(raw,185,1);putf(raw,186,0);putf(raw,187,0);
    std::istringstream in(raw,std::ios::binary);return ModelWeights::read(in);
}
template<class F>void reject(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,"expected rejection");}
void close(float a,float b){check(std::isfinite(a)&&std::abs(a-b)<=1e-5f,"numeric mismatch");}
void analytic(){
    const auto m=fixture(false,0);const auto y=forward(m,{0,1,2});
    check(y.rows()==3&&y.cols()==5,"forward shape");
    const float expected=2/std::sqrt(1.00001f);
    close(y.row(0)[0],expected);close(y.row(0)[1],-expected);close(y.row(1)[0],-expected);close(y.row(1)[1],expected);
    for(std::size_t j=0;j<5;++j)close(y.row(2)[j],0);
}
void causal_and_last(std::uint32_t window){
    const auto m=fixture(true,window);const auto a=forward(m,{0,1,2});const auto b=forward(m,{0,1,3});
    const auto prefix=forward(m,{0,1});const auto last=prefill(m,{0,1,2});
    check(last.rows()==1&&last.cols()==5,"prefill shape");
    for(std::size_t i=0;i<prefix.size();++i){close(a.data()[i],b.data()[i]);close(a.data()[i],prefix.data()[i]);}
    for(std::size_t i=0;i<5;++i)close(last.data()[i],a.row(2)[i]);
    const auto repeat=prefill(m,{0,1,2});check(std::equal(last.data(),last.data()+last.size(),repeat.data()),"determinism");
    check(prefill(m,{0}).cols()==5,"single token");
}
void invalid(){const auto m=fixture(false,0);reject([&]{forward(m,{});});reject([&]{prefill(m,{});});reject([&]{forward(m,{0,1,2,3});});reject([&]{prefill(m,{0,1,2,3});});reject([&]{forward(m,{-1});});reject([&]{prefill(m,{5});});}
}
int main(){try{analytic();causal_and_last(0);causal_and_last(2);invalid();std::cout<<"PASS: analytic tied projection, causal prefix, window, prefill, determinism, invalid prompts\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

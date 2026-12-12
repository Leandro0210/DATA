#include "data/weights.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
using namespace data::inference;
#define CHECK(x) do { if(!(x)) throw std::runtime_error("FAIL: " #x); } while(false)
template<class F> void reject(F f){bool ok=false;try{f();}catch(const std::exception&){ok=true;}CHECK(ok);}
void set32(std::string& s,std::size_t pos,std::uint32_t v){for(unsigned i=0;i<4;++i)s.at(pos+i)=static_cast<char>((v>>(8*i))&255);}
ModelWeights read(const std::string& s,std::uint64_t limit=default_max_weight_bytes){std::istringstream f(s,std::ios::binary);return ModelWeights::read(f,limit);}
int main(){try{
    // Independent hand-written fixture: V=5,D=2,L=2,H=1,C=3,W=2,window=2.
    // 2* (48+36) + 10+6+4 = 188 floats.
    std::string raw(36+188*4,'\0'); raw.replace(0,4,"TLLM");
    const std::uint32_t header[]={1,5,2,2,1,3,2,2};
    for(std::size_t i=0;i<8;++i)set32(raw,4+4*i,header[i]);
    for(std::size_t i=0;i<188;++i)set32(raw,36+4*i,0x3f800000u+static_cast<std::uint32_t>(i));
    set32(raw,36,0x80000000u); set32(raw,40,0x00000001u);
    const auto m=read(raw); CHECK(m.parameter_count()==188); CHECK(m.file_bytes()==raw.size()); CHECK(m.specs().size()==36);
    CHECK(m.config().window==2 && m.config().n_layers==2); CHECK(m.token_embedding().rows==5 && m.token_embedding().cols==2);
    CHECK(std::signbit(m.token_embedding().at(0,0))); CHECK(m.token_embedding().at(0,1)==std::numeric_limits<float>::denorm_min());
    CHECK(m.position_embedding().data==m.data()+10);
    CHECK(m.layer(0,LayerTensor::ln1_weight).data==m.data()+16);
    CHECK(m.layer(1,LayerTensor::ln1_weight).data==m.data()+100);
    CHECK(m.layer(1,LayerTensor::qkv_weight).rows==6 && m.layer(1,LayerTensor::qkv_weight).cols==2);
    CHECK(m.layer(1,LayerTensor::fc2_weight).rows==2 && m.layer(1,LayerTensor::fc2_weight).cols==8);
    CHECK(m.final_norm_weight().data==m.data()+184); CHECK(m.final_norm_bias().data==m.data()+186);
    std::size_t offset=0; for(const auto& s:m.specs()){CHECK(s.offset==offset); CHECK(s.count==s.rows*s.cols); offset+=s.count;} CHECK(offset==188);
    std::ostringstream out(std::ios::binary);m.write(out);CHECK(out.str()==raw);
    auto copy=m;CHECK(copy.data()!=m.data());CHECK(copy.layer(1,LayerTensor::fc2_weight).at(0,0)==m.layer(1,LayerTensor::fc2_weight).at(0,0));
    reject([&]{m.tensor(36);});reject([&]{m.layer(2,LayerTensor::ln1_weight);});reject([&]{m.layer(0,static_cast<LayerTensor>(16));});reject([&]{m.token_embedding().at(5,0);});reject([&]{m.final_norm_bias().at(0,0);});
    reject([&]{read(raw.substr(0,35));});reject([&]{read(raw.substr(0,raw.size()-1));});reject([&]{read(raw+"x");});reject([&]{read(raw,raw.size()-1);});
    auto bad=raw;bad[0]='X';reject([&]{read(bad);});
    for(auto item:{std::pair<std::size_t,std::uint32_t>{4,2},{8,0},{12,0xffffffffu},{20,3},{32,4},{16,4097},{36,0x7fc00000u},{40,0x7f800000u},{40,0xff800000u}}){bad=raw;set32(bad,item.first,item.second);reject([&]{read(bad);});}
    bad=raw;set32(bad,12,0x7fffffffu);reject([&]{read(bad);});
    std::cout<<"PASS: TLLM layout, exact float bits, ownership, bounds, malformed headers, size limits, non-finite weights\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

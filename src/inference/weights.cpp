#include "data/weights.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace data::inference {
namespace {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559, "TLLM needs IEEE-754 binary32");
using U=std::uint64_t;
constexpr U header_bytes=36;
U add(U a,U b) { if (b>std::numeric_limits<U>::max()-a) throw std::overflow_error("TLLM size overflow"); return a+b; }
U mul(U a,U b) { if (a && b>std::numeric_limits<U>::max()/a) throw std::overflow_error("TLLM size overflow"); return a*b; }
std::uint32_t get32(const unsigned char* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1])<<8) | (std::uint32_t(p[2])<<16) | (std::uint32_t(p[3])<<24);
}
void put32(unsigned char* p,std::uint32_t v) { for(unsigned i=0;i<4;++i) p[i]=static_cast<unsigned char>(v>>(8*i)); }
void read_exact(std::istream& in,unsigned char* p,std::size_t n) {
    if(!in.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(n))) throw std::runtime_error("truncated TLLM read");
}
void write_exact(std::ostream& out,const unsigned char* p,std::size_t n) {
    if(!out.write(reinterpret_cast<const char*>(p),static_cast<std::streamsize>(n))) throw std::runtime_error("TLLM write failed");
}
std::array<std::int32_t,7> fields(const Config& c) {
    return {c.vocab_size,c.d_model,c.n_layers,c.n_heads,c.context,c.conv_width,c.window};
}
U count(const Config& c) {
    c.validate();
    if(c.window>c.context) throw std::invalid_argument("TLLM window exceeds context");
    // Policy limit protects metadata allocation, not a format restriction.
    if(c.n_layers>4096) throw std::invalid_argument("TLLM layer limit exceeded (4096)");
    const U d=c.d_model;
    // 12*d*d matrix weights, 16*d biases/norm coefficients, d*conv_width.
    const U layer=add(mul(12,mul(d,d)),mul(add(16,c.conv_width),d));
    return add(add(mul(add(c.vocab_size,c.context),d),mul(c.n_layers,layer)),mul(2,d));
}
std::vector<TensorSpec> make_specs(const Config& c) {
    std::vector<TensorSpec> specs;
    specs.reserve(4+16*static_cast<std::size_t>(c.n_layers));
    std::size_t offset=0;
    auto matrix=[&](std::string n,std::size_t r,std::size_t col,std::size_t rank=2) {
        const auto size=static_cast<std::size_t>(mul(r,col));
        specs.push_back({std::move(n),rank,r,col,offset,size}); offset+=size;
    };
    const std::size_t d=c.d_model;
    auto vector=[&](std::string n){matrix(std::move(n),d,1,1);};
    matrix("tok_emb.weight",c.vocab_size,d); matrix("pos_emb.weight",c.context,d);
    for(int i=0;i<c.n_layers;++i) {
        const auto p="blocks."+std::to_string(i)+".";
        vector(p+"ln1.weight"); vector(p+"ln1.bias"); matrix(p+"conv.weight",d,c.conv_width); vector(p+"conv.bias");
        vector(p+"ln2.weight"); vector(p+"ln2.bias"); matrix(p+"attn.qkv.weight",3*d,d); matrix(p+"attn.qkv.bias",3*d,1,1);
        matrix(p+"attn.proj.weight",d,d); vector(p+"attn.proj.bias"); vector(p+"ln3.weight"); vector(p+"ln3.bias");
        matrix(p+"fc1.weight",4*d,d); matrix(p+"fc1.bias",4*d,1,1); matrix(p+"fc2.weight",d,4*d); vector(p+"fc2.bias");
    }
    vector("ln_f.weight"); vector("ln_f.bias");
    return specs;
}
} // namespace
float TensorView::at(std::size_t i) const { if(i>=count) throw std::out_of_range("tensor index"); return data[i]; }
float TensorView::at(std::size_t r,std::size_t c) const {
    if(rank!=2 || r>=rows || c>=cols) throw std::out_of_range("matrix index");
    return data[r*cols+c];
}
TensorView ModelWeights::tensor(std::size_t i) const {
    const auto& s=specs_.at(i); return {values_.data()+s.offset,s.rank,s.rows,s.cols,s.count};
}
TensorView ModelWeights::layer(std::size_t i,LayerTensor which) const {
    const auto k=static_cast<std::size_t>(which);
    if(i>=static_cast<std::size_t>(cfg_.n_layers)||k>=16) throw std::out_of_range("layer tensor index");
    return tensor(2+i*16+k);
}
ModelWeights ModelWeights::load(const std::filesystem::path& path,U max_bytes) {
    std::ifstream f(path,std::ios::binary); if(!f) throw std::runtime_error("cannot open TLLM file"); return read(f,max_bytes);
}
ModelWeights ModelWeights::read(std::istream& in,U max_bytes) {
    in.seekg(0,std::ios::end); const auto end=in.tellg();
    if(end<0) throw std::runtime_error("TLLM requires seekable input");
    const auto bytes=static_cast<U>(static_cast<std::streamoff>(end));
    if(bytes<header_bytes || bytes>max_bytes) throw std::runtime_error("TLLM file size outside limits");
    in.seekg(0,std::ios::beg);
    std::array<unsigned char,36> h{}; read_exact(in,h.data(),h.size());
    if(std::memcmp(h.data(),"TLLM",4)!=0 || get32(h.data()+4)!=1) throw std::runtime_error("invalid TLLM magic/version");
    std::array<std::int32_t,7> v{};
    for(std::size_t i=0;i<v.size();++i) {
        const auto raw=get32(h.data()+8+4*i);
        if(raw>static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) throw std::invalid_argument("negative TLLM dimension");
        v[i]=static_cast<std::int32_t>(raw);
    }
    ModelWeights m; m.cfg_={v[0],v[1],v[2],v[3],v[4],v[5],v[6]};
    const U n=count(m.cfg_);
    if(add(header_bytes,mul(n,4))!=bytes) throw std::runtime_error("TLLM payload size mismatch");
    if(n>m.values_.max_size()) throw std::length_error("TLLM payload exceeds addressable memory");
    m.specs_=make_specs(m.cfg_);
    if(m.specs_.back().offset+m.specs_.back().count!=n) throw std::logic_error("internal TLLM layout mismatch");
    m.values_.resize(static_cast<std::size_t>(n));
    std::array<unsigned char,65536> buf{};
    for(std::size_t off=0;off<m.values_.size();) {
        const auto k=std::min(buf.size()/4,m.values_.size()-off); read_exact(in,buf.data(),4*k);
        for(std::size_t i=0;i<k;++i) {
            const auto bits=get32(buf.data()+4*i);
            if((bits&0x7f800000u)==0x7f800000u) throw std::runtime_error("non-finite TLLM weight");
            std::memcpy(&m.values_[off+i],&bits,4);
        }
        off+=k;
    }
    if(in.peek()!=std::char_traits<char>::eof() || in.bad()) throw std::runtime_error("unexpected trailing TLLM data or I/O error");
    return m;
}
void ModelWeights::write(std::ostream& out) const {
    std::array<unsigned char,36> h{}; std::memcpy(h.data(),"TLLM",4); put32(h.data()+4,1);
    const auto v=fields(cfg_); for(std::size_t i=0;i<v.size();++i) put32(h.data()+8+4*i,static_cast<std::uint32_t>(v[i]));
    write_exact(out,h.data(),h.size()); std::array<unsigned char,65536> buf{};
    for(std::size_t off=0;off<values_.size();) {
        const auto k=std::min(buf.size()/4,values_.size()-off);
        for(std::size_t i=0;i<k;++i) { std::uint32_t bits; std::memcpy(&bits,&values_[off+i],4); put32(buf.data()+4*i,bits); }
        write_exact(out,buf.data(),4*k); off+=k;
    }
}
} // namespace data::inference

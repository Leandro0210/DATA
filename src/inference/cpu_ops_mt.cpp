#include "data/cpu_ops_mt.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace data::inference::mt {
namespace {
std::size_t area(std::size_t r,std::size_t c){
    if(!r||!c)throw std::invalid_argument("empty matrix");
    if(r>std::numeric_limits<std::size_t>::max()/c)throw std::overflow_error("matrix area");
    return r*c;
}
void matrix_view(TensorView t){if(!t.data||t.rank!=2||t.count!=area(t.rows,t.cols))throw std::invalid_argument("invalid matrix tensor");}
void vector_view(TensorView t,std::size_t n){if(!t.data||t.rank!=1||t.rows!=n||t.cols!=1||t.count!=n)throw std::invalid_argument("invalid vector tensor");}
}
Matrix Ops::embedding(const std::vector<std::int32_t>& tokens,TensorView tw,TensorView pw,std::size_t pos)const{
    matrix_view(tw);matrix_view(pw);
    if(tw.cols!=pw.cols||pos>pw.rows||tokens.size()>pw.rows-pos)throw std::invalid_argument("embedding dimensions or positions");
    for(auto t:tokens)if(t<0||static_cast<std::size_t>(t)>=tw.rows)throw std::out_of_range("token ID");
    Matrix out(tokens.size(),tw.cols);
    pool_.parallel_for(out.rows(),[&](auto begin,auto end){for(auto r=begin;r<end;++r){
        const float* t=tw.data+static_cast<std::size_t>(tokens[r])*tw.cols;
        const float* p=pw.data+(pos+r)*pw.cols;
        float* y=out.row(r);
        for(std::size_t j=0;j<out.cols();++j)y[j]=t[j]+p[j];
    }},4);
    return out;
}
Matrix Ops::linear(const Matrix& x,TensorView w,const TensorView* b)const{
    matrix_view(w);if(w.cols!=x.cols())throw std::invalid_argument("linear inner dimensions");
    if(b)vector_view(*b,w.rows);
    Matrix y(x.rows(),w.rows);
    // Flat output cells: parallel even when decode has a single input row.
    pool_.parallel_for(y.size(),[&](auto begin,auto end){for(auto i=begin;i<end;++i){
        const auto r=i/w.rows,o=i%w.rows;
        const float* a=x.row(r);const float* weight=w.data+o*w.cols;
        float sum=0.0f;for(std::size_t j=0;j<x.cols();++j)sum+=a[j]*weight[j];
        y.data()[i]=sum+(b?b->data[o]:0.0f);
    }},16);
    return y;
}
Matrix Ops::layer_norm(const Matrix& x,TensorView w,TensorView b)const{
    vector_view(w,x.cols());vector_view(b,x.cols());Matrix y(x.rows(),x.cols());
    pool_.parallel_for(x.rows(),[&](auto begin,auto end){for(auto r=begin;r<end;++r){
        const float* a=x.row(r);float* out=y.row(r);
        float mean=0.0f;for(std::size_t j=0;j<x.cols();++j)mean+=a[j];mean/=static_cast<float>(x.cols());
        float var=0.0f;for(std::size_t j=0;j<x.cols();++j){const float d=a[j]-mean;var+=d*d;}
        var/=static_cast<float>(x.cols());const float inv=1.0f/std::sqrt(var+1e-5f);
        for(std::size_t j=0;j<x.cols();++j)out[j]=(a[j]-mean)*inv*w.data[j]+b.data[j];
    }},2);return y;
}
Matrix Ops::causal_conv(const Matrix& x,TensorView w,TensorView b)const{
    matrix_view(w);vector_view(b,x.cols());if(w.rows!=x.cols())throw std::invalid_argument("convolution channels");
    Matrix y(x.rows(),x.cols());
    pool_.parallel_for(y.size(),[&](auto begin,auto end){for(auto i=begin;i<end;++i){
        const auto r=i/x.cols(),c=i%x.cols();const auto first=r>=w.cols-1?0:w.cols-1-r;
        float sum=0.0f;for(std::size_t j=first;j<w.cols;++j)sum+=w.data[c*w.cols+j]*x.row(r-(w.cols-1-j))[c];
        y.data()[i]=sum+b.data[c];
    }},64);return y;
}
Matrix Ops::causal_attention(const Matrix& qkv,std::size_t heads,std::size_t window)const{
    if(!heads||qkv.cols()%3||(qkv.cols()/3)%heads)throw std::invalid_argument("attention dimensions");
    const auto d=qkv.cols()/3,hd=d/heads;const float scale=1.0f/std::sqrt(static_cast<float>(hd));
    Matrix out(qkv.rows(),d);
    pool_.parallel_for(area(qkv.rows(),heads),[&](auto begin,auto end){
        std::vector<float> scores(qkv.rows());
        for(auto i=begin;i<end;++i){
            const auto t=i/heads,h=i%heads,first=window&&t>=window?t-window+1:0,n=t-first+1;
            const float* q=qkv.row(t)+h*hd;
            for(auto k=first;k<=t;++k){const float* key=qkv.row(k)+d+h*hd;float dot=0.0f;
                for(std::size_t j=0;j<hd;++j)dot+=q[j]*key[j];
                scores[k-first]=dot*scale;}
            cpu::softmax(scores.data(),n);float* y=out.row(t)+h*hd;
            for(auto k=first;k<=t;++k){const float* v=qkv.row(k)+2*d+h*hd;const float p=scores[k-first];
                for(std::size_t j=0;j<hd;++j)y[j]+=p*v[j];}
        }
    });return out;
}
void Ops::gelu_inplace(Matrix& x)const{
    constexpr float inv_sqrt2=0.7071067811865475244f;
    pool_.parallel_for(x.size(),[&](auto begin,auto end){for(auto i=begin;i<end;++i){const float v=x.data()[i];x.data()[i]=0.5f*v*(1.0f+std::erf(v*inv_sqrt2));}},256);
}
void Ops::add_inplace(Matrix& dst,const Matrix& src)const{
    if(dst.rows()!=src.rows()||dst.cols()!=src.cols())throw std::invalid_argument("residual dimensions");
    pool_.parallel_for(dst.size(),[&](auto begin,auto end){for(auto i=begin;i<end;++i)dst.data()[i]+=src.data()[i];},256);
}
}

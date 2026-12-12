#include "data/cpu_ops.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace data::inference::cpu {
namespace {
std::size_t area(std::size_t rows, std::size_t cols) {
    if (!rows || !cols) throw std::invalid_argument("empty matrix");
    if (rows > std::numeric_limits<std::size_t>::max()/cols) throw std::overflow_error("matrix area");
    return rows*cols;
}
void matrix_view(TensorView t) {
    if (!t.data || t.rank != 2 || t.count != area(t.rows,t.cols)) throw std::invalid_argument("invalid matrix tensor");
}
void vector_view(TensorView t, std::size_t n) {
    if (!t.data || t.rank != 1 || t.rows != n || t.cols != 1 || t.count != n) throw std::invalid_argument("invalid vector tensor");
}
}
Matrix::Matrix(std::size_t rows, std::size_t cols): rows_(rows), cols_(cols), values_(area(rows,cols),0.0f) {}
float* Matrix::row(std::size_t i) { if (i>=rows_) throw std::out_of_range("matrix row"); return data()+i*cols_; }
const float* Matrix::row(std::size_t i) const { if (i>=rows_) throw std::out_of_range("matrix row"); return data()+i*cols_; }
Matrix embedding(const std::vector<std::int32_t>& tokens, TensorView tw, TensorView pw, std::size_t pos) {
    matrix_view(tw); matrix_view(pw);
    if (tw.cols!=pw.cols || pos>pw.rows || tokens.size()>pw.rows-pos) throw std::invalid_argument("embedding dimensions or positions");
    for (auto token:tokens) if(token<0 || static_cast<std::size_t>(token)>=tw.rows) throw std::out_of_range("token ID");
    Matrix out(tokens.size(),tw.cols);
    for (std::size_t r=0;r<out.rows();++r) {
        const float* t=tw.data+static_cast<std::size_t>(tokens[r])*tw.cols;
        const float* p=pw.data+(pos+r)*pw.cols;
        float* y=out.row(r);
        for(std::size_t j=0;j<out.cols();++j) y[j]=t[j]+p[j];
    }
    return out;
}
Matrix linear(const Matrix& x, TensorView w, const TensorView* b) {
    matrix_view(w);
    if(w.cols!=x.cols()) throw std::invalid_argument("linear inner dimensions");
    if(b) vector_view(*b,w.rows);
    Matrix y(x.rows(),w.rows);
    for(std::size_t r=0;r<x.rows();++r) {
        const float* a=x.row(r); float* out=y.row(r);
        for(std::size_t o=0;o<w.rows;++o) {
            const float* weight=w.data+o*w.cols;
            float sum=0.0f;
            for(std::size_t j=0;j<x.cols();++j) sum+=a[j]*weight[j];
            out[o]=sum+(b?b->data[o]:0.0f);
        }
    }
    return y;
}
Matrix layer_norm(const Matrix& x, TensorView w, TensorView b) {
    vector_view(w,x.cols()); vector_view(b,x.cols());
    Matrix y(x.rows(),x.cols());
    for(std::size_t r=0;r<x.rows();++r) {
        const float* a=x.row(r); float* out=y.row(r);
        float mean=0.0f; for(std::size_t j=0;j<x.cols();++j) mean+=a[j];
        mean/=static_cast<float>(x.cols());
        float var=0.0f; for(std::size_t j=0;j<x.cols();++j) {const float d=a[j]-mean;var+=d*d;}
        var/=static_cast<float>(x.cols());
        const float inv=1.0f/std::sqrt(var+1e-5f);
        for(std::size_t j=0;j<x.cols();++j) out[j]=(a[j]-mean)*inv*w.data[j]+b.data[j];
    }
    return y;
}
Matrix causal_conv(const Matrix& x, TensorView w, TensorView b) {
    matrix_view(w); vector_view(b,x.cols());
    if(w.rows!=x.cols()) throw std::invalid_argument("convolution channels");
    Matrix y(x.rows(),x.cols());
    for(std::size_t r=0;r<x.rows();++r) {
        float* out=y.row(r);
        const auto first=r>=w.cols-1?0:w.cols-1-r;
        for(std::size_t c=0;c<x.cols();++c) {
            float sum=0.0f;
            for(std::size_t j=first;j<w.cols;++j) sum+=w.data[c*w.cols+j]*x.row(r-(w.cols-1-j))[c];
            out[c]=sum+b.data[c];
        }
    }
    return y;
}
void softmax(float* x, std::size_t n) {
    if(!x || !n) throw std::invalid_argument("empty softmax");
    for(std::size_t i=0;i<n;++i) if(!std::isfinite(x[i])) throw std::invalid_argument("nonfinite softmax input");
    const float max=*std::max_element(x,x+n);
    float sum=0.0f;
    for(std::size_t i=0;i<n;++i) {x[i]=std::exp(x[i]-max);sum+=x[i];}
    for(std::size_t i=0;i<n;++i) x[i]/=sum;
}
Matrix causal_attention(const Matrix& qkv, std::size_t heads, std::size_t window) {
    if(!heads || qkv.cols()%3 || (qkv.cols()/3)%heads) throw std::invalid_argument("attention dimensions");
    const std::size_t d=qkv.cols()/3, hd=d/heads;
    const float scale=1.0f/std::sqrt(static_cast<float>(hd));
    Matrix out(qkv.rows(),d);
    std::vector<float> scores(qkv.rows());
    for(std::size_t t=0;t<qkv.rows();++t) {
        const std::size_t first=window && t>=window?t-window+1:0;
        const std::size_t n=t-first+1;
        for(std::size_t h=0;h<heads;++h) {
            const float* q=qkv.row(t)+h*hd;
            for(std::size_t k=first;k<=t;++k) {
                const float* key=qkv.row(k)+d+h*hd;
                float dot=0.0f; for(std::size_t j=0;j<hd;++j) dot+=q[j]*key[j];
                scores[k-first]=dot*scale;
            }
            softmax(scores.data(),n);
            float* y=out.row(t)+h*hd;
            for(std::size_t k=first;k<=t;++k) {
                const float* v=qkv.row(k)+2*d+h*hd;
                const float p=scores[k-first];
                for(std::size_t j=0;j<hd;++j) y[j]+=p*v[j];
            }
        }
    }
    return out;
}
void gelu_inplace(Matrix& x) {
    constexpr float inv_sqrt2=0.7071067811865475244f;
    for(std::size_t i=0;i<x.size();++i) { const float v=x.data()[i]; x.data()[i]=0.5f*v*(1.0f+std::erf(v*inv_sqrt2)); }
}
void add_inplace(Matrix& dst,const Matrix& src) {
    if(dst.rows()!=src.rows() || dst.cols()!=src.cols()) throw std::invalid_argument("residual dimensions");
    for(std::size_t i=0;i<dst.size();++i) dst.data()[i]+=src.data()[i];
}
}

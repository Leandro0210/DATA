#include "data/cuda_norm_attention_opt.hpp"
#include "data/cpu_ops.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace g=data::inference::cuda;namespace o=g::opt;namespace c=data::inference::cpu;
using S=std::size_t;
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class F>void rejects(F f){bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}require(ok,"invalid not rejected");}
std::vector<float> get(const g::Matrix& x){std::vector<float> y(x.size());x.download(y.data(),y.size());return y;}
g::Matrix upload(const c::Matrix& x){g::Matrix y(x.rows(),x.cols());y.upload(x.data(),x.size());return y;}
void close(const std::vector<float>& a,const float* b,S n){require(a.size()==n,"shape");for(S i=0;i<n;++i)require(std::isfinite(a[i])&&std::abs(a[i]-b[i])<=.001f+.0001f*std::abs(b[i]),"numerical error");}
void norms(S n,S d){c::Matrix x(n,d);std::vector<float> w(d),b(d);for(S i=0;i<x.size();++i)x.data()[i]=float(int(i*17%101)-50)/16;for(S i=0;i<d;++i){w[i]=.8f+float(i%7)/10;b[i]=float(i%5)/10;}
 g::Buffer gw(d),gb(d);gw.upload(w.data(),d);gb.upload(b.data(),d);g::DeviceTensor wt{gw.data(),1,d,1,d},bt{gb.data(),1,d,1,d};auto gx=upload(x);g::Matrix out(n,d);o::layer_norm_into(gx,wt,bt,out);auto a=get(out),ref=get(g::layer_norm(gx,wt,bt));close(a,ref.data(),ref.size());require(a==get(o::layer_norm(gx,wt,bt)),"norm repeat");
 for(S i=0;i<x.size();++i){x.data()[i]=1000.f+float(int(i%19)-9)*4;}
 auto p=upload(x),q=upload(x);o::softmax_rows_inplace(p);g::softmax_rows_inplace(q);a=get(p);ref=get(q);close(a,ref.data(),ref.size());for(S r=0;r<n;++r){double sum=0;for(S j=0;j<d;++j)sum+=a[r*d+j];require(std::abs(sum-1)<1e-5,"softmax normalization");}
}
void att(S n,S h,S hd,S window){std::cout<<"attention n="<<n<<" heads="<<h<<" hd="<<hd<<" window="<<window<<std::endl;S d=h*hd;c::Matrix x(n,3*d);for(S i=0;i<x.size();++i)x.data()[i]=float(int(i*17%97)-48)/32;auto gx=upload(x);auto y=o::causal_attention(gx,h,window);auto ref=c::causal_attention(x,h,window);auto a=get(y);close(a,ref.data(),ref.size());require(a==get(o::causal_attention(gx,h,window)),"attention repeat");
 if(n>1){c::Matrix prefix(n/2,3*d);std::copy_n(x.data(),prefix.size(),prefix.data());auto p=get(o::causal_attention(upload(prefix),h,window));require(std::equal(p.begin(),p.end(),a.begin()),"causal prefix mismatch");}
 // Full K/V uploaded; cached results must ignore future positions.
 g::Buffer keys(n*d),vals(n*d);std::vector<float> k(n*d),v(n*d);for(S r=0;r<n;++r){std::copy_n(x.row(r)+d,d,k.data()+r*d);std::copy_n(x.row(r)+2*d,d,v.data()+r*d);}keys.upload(k.data(),k.size());vals.upload(v.data(),v.size());
 for(S pos:std::vector<S>{0,n/2,n-1}){c::Matrix row(1,3*d);std::copy_n(x.row(pos),3*d,row.data());auto q=upload(row);g::Matrix dst(1,d);o::cached_attention_into(q,keys,vals,pos,h,window,dst);close(get(dst),ref.row(pos),d);require(get(dst)==get(o::cached_attention(q,keys,vals,pos,h,window)),"cached repeat");}
}
void analytic_cache(){
 g::Matrix q(1,3);const float qkv[3]={100,0,0};q.upload(qkv,3);
 g::Buffer keys(4097),vals(4097);std::vector<float> k(4097,100),v(4097,2);v[4096]=-9999;keys.upload(k.data(),k.size());vals.upload(v.data(),v.size());
 auto a=get(o::cached_attention(q,keys,vals,4095,1,0));const float expected=2;close(a,&expected,1);
 rejects([&]{o::cached_attention(q,keys,vals,4096,1,0);});
}
int main(){try{for(S d:{1,7,127,128,129,256,1024,2049})norms(3,d);for(S n:{1,3,17,257})for(S w:{0,1,8})att(n,3,5,w);att(2,3,5,0);att(4,3,5,0);att(5,3,5,0);att(129,3,5,1);att(9,4,64,8);att(2048,1,5,128);att(4096,1,1,1);analytic_cache();
 g::Matrix bad(1,7),x(2,12),y(2,4);rejects([&]{o::causal_attention(bad,1);});rejects([&]{o::causal_attention(x,0);});rejects([&]{o::causal_attention(x,3);});rejects([&]{o::causal_attention_into(x,2,0,x);});g::Buffer k(8),v(8);rejects([&]{o::cached_attention(x,k,v,0,2);});g::Matrix q(1,12);rejects([&]{o::cached_attention(q,k,v,2,2);});g::Matrix longq(4097,3);rejects([&]{o::causal_attention(longq,1);});g::synchronize();std::cout<<"PASS: 8 norm/softmax widths, 19 attention shapes, cached parity including 4096 visible keys, prefix invariance, repeats, 8 invalid cases\n";return 0;}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}

#include "data/cpu_ops.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace data::inference;
using namespace data::inference::cpu;
namespace {
void check(bool ok,const char* label){if(!ok)throw std::runtime_error(label);}
void close(float actual,float expected,float tol=1e-5f){check(std::isfinite(actual)&&std::abs(actual-expected)<=tol,"numeric mismatch");}
TensorView vec(const std::vector<float>& a){return {a.data(),1,a.size(),1,a.size()};}
TensorView mat(const std::vector<float>& a,std::size_t r,std::size_t c){return {a.data(),2,r,c,a.size()};}
Matrix from(std::size_t r,std::size_t c,std::initializer_list<float> v){Matrix m(r,c);check(v.size()==m.size(),"fixture shape");std::copy(v.begin(),v.end(),m.data());return m;}
template<class F>void rejects(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,"expected rejection");}
void test_embedding(){std::vector<float> a{1,2,3,4,5,6},p{.1f,.2f,.3f,.4f};auto x=embedding({2,0},mat(a,3,2),mat(p,2,2));close(x.row(0)[0],5.1f);close(x.row(1)[1],2.4f);auto y=embedding({1},mat(a,3,2),mat(p,2,2),1);close(y.data()[0],3.3f);rejects([&]{embedding({-1},mat(a,3,2),mat(p,2,2));});rejects([&]{embedding({1,2},mat(a,3,2),mat(p,2,2),1);});}
void test_linear(){auto x=from(2,3,{1,2,3,-1,0,2});std::vector<float>w{1,0,-1,2,3,4},b{.5f,-2};auto bv=vec(b);auto y=linear(x,mat(w,2,3),&bv);for(std::size_t i=0;i<4;++i)close(y.data()[i],std::vector<float>{-1.5f,18,-2.5f,4}[i]);auto z=linear(x,mat(w,2,3));close(z.data()[1],20);rejects([&]{linear(x,mat(w,3,2));});}
void test_norm(){auto x=from(2,2,{1,3,7,7});std::vector<float>w{2,3},b{.5f,-.5f};auto y=layer_norm(x,vec(w),vec(b));close(y.data()[0],.5f-2/std::sqrt(1.00001f));close(y.data()[1],-.5f+3/std::sqrt(1.00001f));close(y.data()[2],.5f);close(y.data()[3],-.5f);}
void test_conv(){auto x=from(3,2,{1,10,2,20,3,30});std::vector<float>w{1,2,3,4,5,6},b{.5f,-1};auto y=causal_conv(x,mat(w,2,3),vec(b));const float e[]{3.5f,59,8.5f,169,14.5f,319};for(int i=0;i<6;++i)close(y.data()[i],e[i]);}
void test_softmax(){float a[]{10000,10000,9999};softmax(a,3);close(a[0],1/(2+std::exp(-1.f)));close(a[0]+a[1]+a[2],1);float b[]{-1000};softmax(b,1);close(b[0],1);float bad[]{std::numeric_limits<float>::infinity()};rejects([&]{softmax(bad,1);});rejects([&]{softmax(nullptr,0);});}
void test_attention(){// 2 heads of dimension 1: equal scores -> mean of permitted V.
 auto q=from(3,6,{0,0,0,0,1,10,0,0,0,0,3,30,0,0,0,0,8,80});auto a=causal_attention(q,2);const float e[]{1,10,2,20,4,40};for(int i=0;i<6;++i)close(a.data()[i],e[i]);auto w=causal_attention(q,2,2);close(w.data()[4],5.5f);close(w.data()[5],55);auto one=causal_attention(q,2,1);close(one.data()[4],8);auto s=from(2,6,{1,0,1,0,2,4,1,0,2,0,8,10});auto y=causal_attention(s,1);const float p=std::exp(1/std::sqrt(2.f))/(1+std::exp(1/std::sqrt(2.f)));close(y.row(1)[0],2*(1-p)+8*p);close(y.row(1)[1],4*(1-p)+10*p);rejects([&]{causal_attention(q,3);});}
void test_gelu_add(){auto a=from(1,3,{-1,0,1});gelu_inplace(a);close(a.data()[0],-.15865525f);close(a.data()[1],0);close(a.data()[2],.84134475f);auto b=from(1,3,{1,2,3});add_inplace(a,b);close(a.data()[2],3.84134475f);rejects([&]{add_inplace(a,from(3,1,{1,2,3}));});}
void test_shapes(){rejects([]{Matrix x(0,1);});rejects([]{Matrix x(std::numeric_limits<std::size_t>::max(),2);});auto a=from(1,1,{1});rejects([&]{a.row(1);});std::vector<float>w{1};auto bad=TensorView{w.data(),2,1,1,2};rejects([&]{linear(a,bad);});}
}
int main(){try{test_embedding();test_linear();test_norm();test_conv();test_softmax();test_attention();test_gelu_add();test_shapes();std::cout<<"PASS: 8 CPU operation test groups\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

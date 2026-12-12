#include "data/cpu_ops_mt.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
using namespace data::inference;
using cpu::Matrix;
namespace {
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
template<class F>void rejects(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
void same(const Matrix& a,const Matrix& b){check(a.rows()==b.rows()&&a.cols()==b.cols(),"shape");for(std::size_t i=0;i<a.size();++i)check(std::isfinite(a.data()[i])&&std::abs(a.data()[i]-b.data()[i])<=1e-6f,"numeric mismatch");}
TensorView vec(const std::vector<float>& a){return {a.data(),1,a.size(),1,a.size()};}
TensorView mat(const std::vector<float>& a,std::size_t r,std::size_t c){return {a.data(),2,r,c,a.size()};}
void pool_test(std::size_t n){
    mt::ThreadPool pool(n);check(pool.workers()==n,"worker count");
    for(auto count:{0u,1u,3u,37u,1025u})for(auto grain:{1u,16u,256u}){
        std::vector<std::atomic<int>> hits(count);for(auto& h:hits)h.store(0);
        pool.parallel_for(count,[&](auto b,auto e){check(b<e&&e<=count,"bad range");for(auto i=b;i<e;++i)++hits[i];},grain);
        for(auto& h:hits)check(h.load()==1,"lost or duplicate item");
    }
    std::mutex lock;std::set<std::thread::id> first,second;
    for(auto* ids:{&first,&second})pool.parallel_for(n*8,[&](auto,auto){std::lock_guard<std::mutex> l(lock);ids->insert(std::this_thread::get_id());});
    check(first.size()==n&&first==second,"worker persistence");
    rejects([&]{pool.parallel_for(32,[](auto b,auto){if(b==0)throw std::runtime_error("test exception");});});
    rejects([&]{pool.parallel_for(32,[&](auto,auto){pool.parallel_for(1,[](auto,auto){});});});
    rejects([&]{pool.parallel_for(1,[](auto,auto){},0);});
    std::atomic<int> total{0};
    auto submit=[&]{for(int r=0;r<30;++r)pool.parallel_for(101,[&](auto b,auto e){total.fetch_add(static_cast<int>(e-b));});};
    std::thread a(submit),b(submit);a.join();b.join();check(total==6060,"concurrent submissions");
}
void ops_test(std::size_t n){
    mt::ThreadPool pool(n);mt::Ops ops(pool);
    Matrix x(17,32),qkv(17,96);std::vector<float> w(37*32),b(37),norm(32),bias(32),conv(32*8),pos(24*32);
    auto fill=[](float* p,std::size_t size){for(std::size_t i=0;i<size;++i)p[i]=static_cast<float>(static_cast<int>(i%23)-11)/16.f;};
    fill(x.data(),x.size());fill(qkv.data(),qkv.size());for(auto* a:{&w,&b,&norm,&bias,&conv,&pos})fill(a->data(),a->size());
    auto wv=mat(w,37,32),bv=vec(b);same(ops.linear(x,wv,&bv),cpu::linear(x,wv,&bv));
    Matrix one(1,32);std::copy_n(x.data(),32,one.data());same(ops.linear(one,wv),cpu::linear(one,wv));
    same(ops.layer_norm(x,vec(norm),vec(bias)),cpu::layer_norm(x,vec(norm),vec(bias)));
    same(ops.causal_conv(x,mat(conv,32,8),vec(bias)),cpu::causal_conv(x,mat(conv,32,8),vec(bias)));
    for(auto window:{0u,1u,8u,32u})same(ops.causal_attention(qkv,4,window),cpu::causal_attention(qkv,4,window));
    std::vector<std::int32_t> ids{0,36,1,3,5,7,10,11,15};same(ops.embedding(ids,wv,mat(pos,24,32),2),cpu::embedding(ids,wv,mat(pos,24,32),2));
    auto a=x,c=x;ops.gelu_inplace(a);cpu::gelu_inplace(c);same(a,c);ops.add_inplace(a,x);cpu::add_inplace(c,x);same(a,c);
    ops.add_inplace(a,a);cpu::add_inplace(c,c);same(a,c);
    rejects([&]{ops.embedding({-1},wv,mat(pos,24,32));});rejects([&]{ops.linear(x,mat(w,32,37));});
    rejects([&]{ops.layer_norm(x,bv,bv);});rejects([&]{ops.causal_conv(x,wv,bv);});rejects([&]{ops.causal_attention(qkv,3);});rejects([&]{ops.add_inplace(a,one);});
    qkv.data()[0]=std::numeric_limits<float>::infinity();rejects([&]{ops.causal_attention(qkv,4);});
    same(ops.linear(one,wv),cpu::linear(one,wv));
}
}
int main(){try{rejects([]{mt::ThreadPool p(0);});rejects([]{mt::ThreadPool p(257);});for(auto n:{1u,2u,4u,8u,16u}){pool_test(n);ops_test(n);}std::cout<<"PASS: pool and ops at 1,2,4,8,16 workers\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

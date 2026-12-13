#include "data/sampling.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
namespace s = data::inference::sampling;
void check(bool condition, const char* msg) { if(!condition) throw std::runtime_error(msg); }
template<class F> void rejects(F f) { try { f(); } catch(const std::invalid_argument&) { return; } throw std::runtime_error("invalid input accepted"); }
int main() {
    try {
        const float x[]{2, 2, 1, -1000};
        auto d = s::distribution(x,4,{}); check(d.size()==1 && d[0].token==0 && d[0].probability==1,"greedy tie");
        d=s::distribution(x,4,{1,2,1}); check(d.size()==2&&d[0].token==0&&d[1].token==1&&d[0].probability==.5,"top-k ties");
        check(s::sample_at(d,0)==0&&s::sample_at(d,.499)==0&&s::sample_at(d,.5)==1&&s::sample_at(d,std::nextafter(1.,0.))==1,"interval boundaries");
        check(s::distribution(x,4,{1,2,.5}).size()==1,"exact nucleus boundary");
        check(s::distribution(x,4,{1,2,.50001}).size()==2,"above nucleus boundary");
        check(s::distribution(x,4,{1,0,.9}).size()==3,"nucleus prefix");
        const float y[]{1,0};
        auto cold=s::distribution(y,2,{.5,0,1}), hot=s::distribution(y,2,{2,0,1});
        check(cold[0].probability>hot[0].probability&&std::abs(hot[0].probability-1/(1+std::exp(-.5)))<1e-14,"temperature");
        const float near[]{1,std::nextafter(1.f,2.f)}; check(s::distribution(near,2,{}).front().token==1,"near tie");
        const float extreme[]{std::numeric_limits<float>::max(),-std::numeric_limits<float>::max()};
        check(s::distribution(extreme,2,{1e-300,0,1}).size()==1,"stable extreme");
        const float equal[]{5,5,5,5}; check(s::distribution(equal,4,{1,0,.5}).size()==2,"equal nucleus");
        s::Sampler a(0),b(0),c(1); check(a.next_uniform()==static_cast<double>(UINT64_C(0xe220a8397b1dcdaf)>>11)*0x1.0p-53,"RNG known answer"); b.next_uniform();
        for(int i=0;i<100;++i) { c.next_uniform(); check(a.next_uniform()==b.next_uniform(),"independent RNG"); }
        s::Sampler g(42),h(42); check(g.sample(x,4,{})==0&&g.next_uniform()==h.next_uniform(),"greedy does not consume RNG");
        s::Sampler r(1337); int hits=0; for(int i=0;i<20000;++i) hits+=r.sample(y,2,{1,0,1})==0;
        check(std::abs(hits/20000.0-1/(1+std::exp(-1.)))<.015,"empirical distribution");
        const float bad[]{0,std::numeric_limits<float>::quiet_NaN()};
        rejects([&]{s::distribution(bad,2,{});}); rejects([&]{s::distribution(nullptr,0,{});});
        rejects([&]{s::distribution(x,4,{-1,0,1});}); rejects([&]{s::distribution(x,4,{1,5,1});});
        rejects([&]{s::distribution(x,4,{1,0,0});}); rejects([&]{s::distribution(x,4,{1,0,1.1});});
        rejects([&]{s::distribution(x,4,{std::numeric_limits<double>::infinity(),0,1});});
        rejects([&]{s::sample_at(d,1);}); rejects([&]{s::sample_at({},0);}); rejects([&]{s::sample_at({{0,.3}},0);});
        rejects([&]{s::sample_at({{0,-.1},{1,1.1}},0);});
        std::cout << "PASS: sampling boundaries, stability, RNG, distribution and invalid inputs\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}

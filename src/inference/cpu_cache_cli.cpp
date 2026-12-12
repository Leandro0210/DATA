#include "data/cpu_cache.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>

int main(int argc,char** argv) {
    using namespace data::inference;
    try {
        if(argc<5)throw std::invalid_argument("usage: data_cpu_cache_cli WEIGHTS trace|greedy COUNT TOKEN...");
        const auto m=ModelWeights::load(argv[1]);const std::string mode=argv[2];
        auto integer=[](const std::string& s){std::size_t n=0;const auto v=std::stoll(s,&n);if(n!=s.size()||v<0)throw std::invalid_argument("invalid nonnegative integer");return v;};
        const auto count=integer(argv[3]);if(mode=="trace" && count>m.config().context)throw std::invalid_argument("trace count exceeds context");
        std::vector<std::int32_t> ids;for(int i=4;i<argc;++i){const auto v=integer(argv[i]);if(v>=m.config().vocab_size)throw std::invalid_argument("invalid token ID");ids.push_back(static_cast<std::int32_t>(v));}
        cpu::InferenceState state(m);
        std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10);
        if(mode=="trace") {
            if(count==0||static_cast<std::size_t>(count)>ids.size()||ids.size()>state.capacity())throw std::invalid_argument("invalid trace lengths");
            const auto split=ids.begin()+count;
            std::vector<cpu::Matrix> outputs;outputs.push_back(state.prefill(std::vector<std::int32_t>(ids.begin(),split)));
            for(auto it=split;it!=ids.end();++it)outputs.push_back(state.decode_step(*it));
            std::cout<<"{\"shape\":["<<outputs.size()<<','<<m.config().vocab_size<<"],\"values\":[";
            bool first=true;for(const auto& y:outputs)for(std::size_t j=0;j<y.size();++j){if(!first)std::cout<<',';first=false;std::cout<<y.data()[j];}
        } else if(mode=="greedy") {
            const auto out=cpu::greedy_generate(state,ids,static_cast<std::size_t>(std::min(count,m.config().context+1LL)));
            std::cout<<"{\"generated_ids\":[";for(std::size_t i=0;i<out.size();++i){if(i)std::cout<<',';std::cout<<out[i];}
        } else throw std::invalid_argument("unknown mode");
        std::cout<<"],\"position\":"<<state.position()<<",\"cache_bytes\":"<<state.cache_bytes()<<"}\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

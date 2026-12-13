#include "data/cuda_transformer_opt.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
int main(int argc,char** argv){
    using namespace data::inference;
    try{
        if(argc<4)throw std::invalid_argument("usage: data_cuda_transformer_opt_cli WEIGHTS forward|prefill|trace|greedy [COUNT] TOKEN...");
        const auto host=ModelWeights::load(argv[1]);const std::string mode=argv[2];
        const bool stateless=mode=="forward"||mode=="prefill";
        if(!stateless&&(argc<5||(mode!="trace"&&mode!="greedy")))throw std::invalid_argument("unknown mode or missing count/tokens");
        auto integer=[](const std::string& s){std::size_t n=0;const auto v=std::stoll(s,&n);if(n!=s.size()||v<0)throw std::invalid_argument("invalid nonnegative integer");return v;};
        const auto count=stateless?0:integer(argv[3]);
        std::vector<std::int32_t> ids;for(int i=stateless?3:4;i<argc;++i){auto v=integer(argv[i]);if(v>=host.config().vocab_size)throw std::invalid_argument("token ID");ids.push_back(static_cast<std::int32_t>(v));}
        if(ids.empty()||ids.size()>static_cast<std::size_t>(host.config().context)||(mode=="trace"&&(count==0||static_cast<unsigned long long>(count)>ids.size())))throw std::invalid_argument("invalid lengths");
        const cuda::DeviceWeights m(host);
        std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10);
        auto print=[](const auto& values){bool first=true;for(auto x:values){if(!first)std::cout<<',';first=false;std::cout<<x;}};
        if(stateless){auto y=mode=="forward"?cuda::opt::forward(m,ids):cuda::opt::prefill(m,ids);auto v=cuda::download_logits(y);std::cout<<"{\"shape\":["<<y.rows()<<','<<y.cols()<<"],\"values\":[";print(v);std::cout<<"]}\n";return 0;}
        cuda::opt::InferenceState state(m);
        if(mode=="trace"){
            auto split=ids.begin()+count;auto v=cuda::download_logits(state.prefill(std::vector<std::int32_t>(ids.begin(),split)));
            for(auto it=split;it!=ids.end();++it){auto next=cuda::download_logits(state.decode_step(*it));v.insert(v.end(),next.begin(),next.end());}
            std::cout<<"{\"shape\":["<<(ids.size()-count+1)<<','<<m.config().vocab_size<<"],\"values\":[";print(v);
        }else{auto v=cuda::opt::greedy_generate(state,ids,static_cast<std::size_t>(std::min(count,host.config().context+1LL)));std::cout<<"{\"generated_ids\":[";print(v);}
        std::cout<<"],\"position\":"<<state.position()<<",\"cache_bytes\":"<<state.cache_bytes()<<"}\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

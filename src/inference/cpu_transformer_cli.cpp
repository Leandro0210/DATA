#include "data/cpu_transformer.hpp"
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>

int main(int argc,char** argv) {
    using namespace data::inference;
    try {
        if(argc<4) throw std::invalid_argument("usage: data_cpu_transformer_cli WEIGHTS forward|prefill TOKEN [TOKEN ...]");
        const std::string mode=argv[2];
        if(mode!="forward" && mode!="prefill") throw std::invalid_argument("invalid mode");
        const auto model=ModelWeights::load(argv[1]);
        std::vector<std::int32_t> tokens;
        for(int i=3;i<argc;++i) {
            std::size_t n=0;const std::string s=argv[i];const auto v=std::stoll(s,&n);
            if(n!=s.size() || v<0 || v>=model.config().vocab_size) throw std::invalid_argument("invalid token ID");
            tokens.push_back(static_cast<std::int32_t>(v));
        }
        const auto y=mode=="forward"?cpu::forward(model,tokens):cpu::prefill(model,tokens);
        std::cout.imbue(std::locale::classic());
        std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10)
                 <<"{\"shape\":["<<y.rows()<<','<<y.cols()<<"],\"values\":[";
        for(std::size_t i=0;i<y.size();++i){if(i)std::cout<<',';std::cout<<y.data()[i];}
        std::cout<<"]}\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}

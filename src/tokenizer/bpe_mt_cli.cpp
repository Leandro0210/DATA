#include "data/bpe_mt.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <utility>
int main(int argc,char** argv) {
    try {
        if(argc!=7 || std::string(argv[1])!="train") {
            std::cerr<<"Usage: data_bpe_mt_cli train TEXT OFFSETS VOCAB MERGES_TSV WORKERS\n"; return 2;
        }
        std::string arg=argv[4]; std::size_t used=0; auto vocab=std::stoul(arg,&used);
        if(used!=arg.size() || vocab<256 || vocab>1024) throw std::runtime_error("invalid target vocabulary");
        std::string warg=argv[6]; std::size_t wused=0; auto workers=std::stoul(warg,&wused);
        if(wused!=warg.size() || workers<1 || workers>16) throw std::runtime_error("invalid worker count");
        auto docs=data::bpe::load_documents(argv[2],argv[3]); auto ndocs=docs.size();
        auto start=std::chrono::steady_clock::now();
        auto r=data::bpe::train_mt(std::move(docs),static_cast<unsigned>(vocab),static_cast<unsigned>(workers));
        double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        data::bpe::save_merges(argv[5],r.merges);
        std::cout<<std::setprecision(17)<<"{\n  \"backend\": \"cpu_mt\",\n  \"documents\": "<<ndocs<<",\n  \"workers\": "<<workers
          <<",\n  \"vocab_size\": "<<256+r.merges.size()<<",\n  \"merges\": "<<r.merges.size()
          <<",\n  \"input_tokens\": "<<r.input_tokens<<",\n  \"output_tokens\": "<<r.output_tokens
          <<",\n  \"histogram_seconds\": "<<r.histogram_seconds<<",\n  \"argmax_seconds\": "<<r.argmax_seconds
          <<",\n  \"compact_seconds\": "<<r.compact_seconds<<",\n  \"training_seconds\": "<<secs<<"\n}\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1; }
}

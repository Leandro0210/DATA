#include "data/bpe.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
namespace bpe = data::bpe;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
std::string read_bytes(const char* path) {
    std::ifstream f(path, std::ios::binary); require(bool(f), "cannot read input");
    std::string s((std::istreambuf_iterator<char>(f)), {}); require(!f.bad(), "read failed"); return s;
}
void write_bytes(const char* path, const std::string& s) {
    require(!fs::exists(path), "output already exists");
    std::ofstream f(path, std::ios::binary); require(bool(f), "cannot create output");
    f.write(s.data(), static_cast<std::streamsize>(s.size())); f.close(); require(bool(f), "write failed");
}
void append_le(std::string& bytes, const bpe::Sequence& tokens) {
    for(auto t: tokens) {
        const unsigned char pair[2] = {static_cast<unsigned char>(t & 255), static_cast<unsigned char>(t >> 8)};
        bytes.append(reinterpret_cast<const char*>(pair), 2);
    }
}
bpe::Sequence read_le(const std::string& bytes) {
    require(bytes.size()%2==0, "odd token byte length"); bpe::Sequence tokens; tokens.reserve(bytes.size()/2);
    for(std::size_t i=0;i<bytes.size();i+=2) tokens.push_back(static_cast<bpe::Token>(static_cast<unsigned char>(bytes[i]) | (static_cast<unsigned>(static_cast<unsigned char>(bytes[i+1]))<<8)));
    return tokens;
}
int main(int argc,char** argv) {
    try {
        if(argc<2) throw std::runtime_error("usage: data_bpe_codec encode|decode MODEL INPUT OUTPUT; corpus MODEL TEXT OFFSETS OUTPUT");
        std::string cmd=argv[1];
        require(((cmd=="encode" || cmd=="decode") && argc==5) || (cmd=="corpus" && argc==6), "invalid command or arguments");
        auto merges=bpe::load_merges(argv[2]);
        if(cmd=="encode") { std::string bytes; append_le(bytes,bpe::encode(read_bytes(argv[3]),merges)); write_bytes(argv[4],bytes); }
        else if(cmd=="decode") { write_bytes(argv[4],bpe::decode(read_le(read_bytes(argv[3])),merges)); }
        else {
            auto docs=bpe::load_documents(argv[3],argv[4]);
            const auto input=bpe::count_tokens(docs);
            const auto start=Clock::now();
            for(auto& doc:docs) for(const auto& m:merges) bpe::merge_in_place(doc,m);
            const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
            std::string bytes; bytes.reserve(static_cast<std::size_t>(bpe::count_tokens(docs))*2);
            for(const auto& doc:docs) append_le(bytes,doc);
            write_bytes(argv[5],bytes);
            std::cout<<std::setprecision(17)<<"{\"input_bytes\":"<<input<<",\"output_tokens\":"<<bpe::count_tokens(docs)<<",\"encode_seconds\":"<<seconds<<",\"lengths\":[";
            for(std::size_t i=0;i<docs.size();++i) std::cout<<(i?",":"")<<docs[i].size();
            std::cout<<"]}\n";
        }
        return 0;
    } catch(const std::exception& e) { std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1; }
}

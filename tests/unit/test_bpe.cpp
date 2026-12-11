#include "data/bpe.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace data::bpe;
void check(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
template<class F> void rejects(F f) { bool failed=false; try{f();}catch(const std::exception&){failed=true;} check(failed,"expected rejection"); }
int main() {
    try {
        auto r=train({bytes_to_tokens("banana")},257);
        check(r.merges.size()==1 && r.merges[0].left=='a' && r.merges[0].right=='n' && r.merges[0].count==2 && r.output_tokens==4,"tie");
        std::cout<<"PASS: lexicographic argmax tie\n";
        r=train({bytes_to_tokens("aaaaa")},257);
        check(r.merges[0].count==4 && r.output_tokens==3 && encode("aaaaa",r.merges)==Sequence{256,256,97},"non-overlap");
        std::cout<<"PASS: overlapping counts, non-overlapping merge\n";
        r=train({bytes_to_tokens("ab"),bytes_to_tokens("cd")},258);
        check(r.merges[0].left=='a' && r.merges[1].left=='c' && r.output_tokens==2,"boundaries");
        rejects([]{train({bytes_to_tokens("a"),bytes_to_tokens("b")},257);});
        std::cout<<"PASS: no cross-document pairs\n";
        auto text=std::string(u8"fútbol, ñ, ⚽ ")+std::string("\0\xff",2);
        r=train({bytes_to_tokens(text+text+text)},265);
        check(decode(encode(text,r.merges),r.merges)==text,"utf8 binary roundtrip");
        std::string all; for(unsigned i=0;i<256;++i) { unsigned char c=static_cast<unsigned char>(i); all.append(reinterpret_cast<const char*>(&c),1); }
        check(decode(encode(all,r.merges),r.merges)==all,"all bytes");
        check(decode(encode("",r.merges),r.merges).empty(),"empty");
        std::cout<<"PASS: UTF-8, NUL, all 256 bytes, empty prompt\n";
        auto another=train({bytes_to_tokens(text+text+text)},265);
        for(std::size_t i=0;i<r.merges.size();++i) {
            auto a=r.merges[i],b=another.merges[i]; check(a.left==b.left && a.right==b.right && a.id==b.id && a.count==b.count,"determinism");
        }
        std::cout<<"PASS: deterministic training\n";
        rejects([]{train({bytes_to_tokens("a")},1024);});
        rejects([]{train({Sequence{256}},257);});
        rejects([]{train({},256);});
        rejects([]{train({bytes_to_tokens("ab")},1025);});
        rejects([]{validate_merges({Merge{256,1,256,1}});});
        rejects([]{validate_merges({Merge{1,2,256,1},Merge{1,2,257,1}});});
        rejects([]{decode({256},{});});
        std::cout<<"PASS: invalid arguments and invalid models\n";
        namespace fs=std::filesystem; auto dir=fs::current_path()/"bpe_test_files"; fs::create_directories(dir);
        auto model=(dir/"merges.tsv").string(); save_merges(model,r.merges); auto restored=load_merges(model);
        check(decode(encode(text,restored),restored)==text && restored.size()==r.merges.size(),"model persistence");
        std::cout<<"PASS: model persistence\n";
        auto path=(dir/"train.txt").string(), offsets=(dir/"train.offsets.tsv").string();
        {std::ofstream f(path,std::ios::binary); f<<u8"ñ\n\nabc";}
        auto write_offsets=[&](int start){std::ofstream f(offsets,std::ios::binary); f<<"page_id\trevision_id\tstart_byte\tlength_bytes\tsha256\n1\t2\t0\t2\t"<<std::string(64,'a')<<"\n3\t4\t"<<start<<"\t3\t"<<std::string(64,'b')<<'\n';};
        write_offsets(4); auto docs=load_documents(path,offsets);
        check(docs==Corpus{bytes_to_tokens(u8"ñ"),bytes_to_tokens("abc")},"offset ranges");
        write_offsets(3); rejects([&]{load_documents(path,offsets);}); fs::remove_all(dir);
        std::cout<<"PASS: binary offsets and invalid range rejection\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}

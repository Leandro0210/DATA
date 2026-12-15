#include "data/cuda_batch.hpp"
#include "data/bpe.hpp"
#include "data/sampling.hpp"
#include <nvtx3/nvToolsExt.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <limits>
#include <cstring>
using namespace data::inference;
using namespace data::server;
namespace {
struct Range { bool active; Range(const char* s,bool a):active(a){if(active)nvtxRangePushA(s);} ~Range(){if(active)nvtxRangePop();} };
using Rows=std::vector<std::vector<float>>;
using IDs=generation::IDs;
constexpr size_t steps=8;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
int forced(size_t s,size_t j){return int((17+31*s+97*j)%1024);}
double uniform(size_t s,size_t j){return double((37+13*s+17*j)%97+1)/100.;}
void capture(std::ostream& f,const Rows& rows){for(const auto& row:rows){require(row.size()==1024,"logit shape");for(float x:row){require(std::isfinite(x),"nonfinite logits");uint32_t bits;std::memcpy(&bits,&x,4);for(unsigned k=0;k<4;++k)f.put(char((bits>>(8*k))&255));}}require(bool(f),"capture write");}
void print(const char* tag,const IDs& ids){std::cout<<tag;for(auto t:ids)std::cout<<' '<<t;std::cout<<'\n';}
}
int main(int argc,char**argv){try{
 static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"FP32");
 require(argc==6,"usage: data_f10_profile WEIGHTS MERGES PROMPT_FILE BATCH CAPTURE");
 std::string b=argv[4];require(b=="1"||b=="16","batch");size_t batch=std::stoul(b);
 auto host=ModelWeights::load(argv[1]);require(host.config().vocab_size==1024,"vocab");cuda::DeviceWeights w(host);
 auto engine=cuda::opt::make_cuda_batch(w,batch);
 auto merges=data::bpe::load_merges(argv[2]);std::ifstream input(argv[3],std::ios::binary);require(bool(input),"prompt file");std::string raw((std::istreambuf_iterator<char>(input)),{});require(!input.bad(),"prompt read");
 std::ofstream out(argv[5],std::ios::binary);require(bool(out),"capture open");
 for(int round=0;round<3;++round){bool measured=round==2;for(size_t s=0;s<batch;++s)engine->reset(s);cuda::synchronize();
  std::vector<IDs> prompts(batch);
  {Range r("tokenize",measured);for(auto& p:prompts){auto t=data::bpe::encode(raw,merges);p.assign(t.begin(),t.end());}}
  require(!prompts[0].empty()&&prompts[0].size()+steps<=engine->context(),"context");if(measured){print("prompt",prompts[0]);std::cout<<"cache "<<engine->cache_bytes()<<'\n';}
  Rows logits;
  {Range r("prefill",measured);for(size_t s=0;s<batch;++s)logits.push_back(engine->prefill(s,prompts[s]));cuda::synchronize();}
  for(size_t j=0;j<=steps;++j){IDs chosen;
   {Range r("sample",measured);for(size_t s=0;s<batch;++s){const auto& x=logits.at(s);chosen.push_back(sampling::sample_at(sampling::distribution(x.data(),x.size(),sampling::Options{1.0,0,.9}),uniform(s,j)));}}
   if(measured){capture(out,logits);print("sample",chosen);}
   if(j==steps)break;
   std::vector<DecodeItem> items;for(size_t s=0;s<batch;++s)items.push_back({s,forced(s,j)});
   {Range r("decode",measured);logits=engine->decode(items);cuda::synchronize();}
  }
 }
 out.close();require(bool(out),"capture close");std::cout<<"PASS: forced-history profile\n";return 0;
}catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}

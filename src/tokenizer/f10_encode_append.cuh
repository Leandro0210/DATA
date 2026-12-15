// Appended only to a generated copy of the existing F02 optimized CUDA trainer.
// Reuses the exact mark/scan/scatter implementation with frozen merges (no retraining).
#include <algorithm>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include <exception>
#include <mutex>
namespace data::bpe {
Corpus encode_fixed_gpu(const Corpus& docs,const std::vector<Merge>& merges) {
    auto total=count_tokens(docs);require(total>0&&total<=0x7fffffffull&&docs.size()<=0x7fffffffull,"corpus extent");
    U n=static_cast<U>(total);std::vector<Token> flat;std::vector<U> ids;flat.reserve(n);ids.reserve(n);
    for(size_t i=0;i<docs.size();++i){for(Token t:docs[i])require(t<base_vocab,"byte input");flat.insert(flat.end(),docs[i].begin(),docs[i].end());ids.insert(ids.end(),docs[i].size(),static_cast<U>(i));}
    Device<Token> a(n),b(n);Device<U> da(n),db(n),removed(n),prefix(n);Scan scan(n);
    CUDA_CHECK(cudaMemcpy(a.p,flat.data(),n*sizeof(Token),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(da.p,ids.data(),n*sizeof(U),cudaMemcpyHostToDevice));
    Token *x=a.p,*y=b.p;U *d=da.p,*dy=db.p;
    for(const auto& m:merges){
        if(m.left!=m.right)mark_unequal<<<blocks(n),B>>>(x,d,n,m.left,m.right,removed.p);
        else{CUDA_CHECK(cudaMemset(removed.p,0,n*sizeof(U)));mark_equal_runs<<<blocks(n),B>>>(x,d,n,m.left,removed.p);}
        CUDA_CHECK(cudaGetLastError());scan.run(removed.p,prefix.p,n);
        scatter<<<blocks(n),B>>>(x,d,removed.p,prefix.p,scan.prefix[0].p,n,m.id,y,dy);CUDA_CHECK(cudaGetLastError());
        U eliminated=0;CUDA_CHECK(cudaMemcpy(&eliminated,(blocks(n)>1?scan.prefix[0].p+blocks(n)-1:scan.sums[0].p),sizeof(U),cudaMemcpyDeviceToHost));sync();require(eliminated<=n/2,"compaction extent");n-=eliminated;std::swap(x,y);std::swap(d,dy);
    }
    flat.resize(n);ids.resize(n);CUDA_CHECK(cudaMemcpy(flat.data(),x,n*sizeof(Token),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(ids.data(),d,n*sizeof(U),cudaMemcpyDeviceToHost));
    Corpus out(docs.size());for(U i=0;i<n;++i){require(ids[i]<docs.size()&&(!i||ids[i]>=ids[i-1]),"document order");out[ids[i]].push_back(flat[i]);}return out;
}
Corpus encode_fixed_cpu(Corpus docs,const std::vector<Merge>& merges,unsigned workers){
    if(workers==1){for(auto& doc:docs)for(auto m:merges)merge_in_place(doc,m);return docs;}
    std::atomic<size_t> next{0};std::exception_ptr error;std::mutex lock;
    auto work=[&]{try{for(;;){size_t i=next.fetch_add(1);if(i>=docs.size())break;for(auto m:merges)merge_in_place(docs[i],m);}}catch(...){std::lock_guard<std::mutex> g(lock);if(!error)error=std::current_exception();}};
    std::thread worker(work);work();worker.join();if(error)std::rethrow_exception(error);return docs;
}
}
int main(int argc,char** argv){try{
    using namespace data::bpe;require(argc==7,"usage: MODE MERGES TEXT OFFSETS CAPTURE ROUNDS");std::string mode=argv[1];require(mode=="cpu_seq"||mode=="cpu_mt"||mode=="cuda_opt","mode");
    auto merges=load_merges(argv[2]);auto docs=load_documents(argv[3],argv[4]);auto input=count_tokens(docs);require(merges.size()==768,"frozen tokenizer");int rounds=std::stoi(argv[6]);require(rounds==12,"12 rounds");
    std::cout<<std::setprecision(17)<<"{\"input_bytes\":"<<input<<",\"documents\":"<<docs.size()<<",\"rounds\":[";
    Corpus first;
    for(int r=0;r<rounds;++r){auto start=Clock::now();Corpus out=mode=="cuda_opt"?encode_fixed_gpu(docs,merges):encode_fixed_cpu(docs,merges,mode=="cpu_mt"?2:1);double s=seconds(start);require(s>0,"positive elapsed");
        if(r==0){first=out;std::ofstream f(argv[5],std::ios::binary|std::ios::trunc);require(bool(f),"capture open");for(const auto& doc:out)for(auto t:doc){f.put(char(t&255));f.put(char(t>>8));}f.close();require(bool(f),"capture close");}else require(first==out,"nondeterministic IDs");
        if(r)std::cout<<',';std::cout<<s;
    }
    std::cout<<"],\"lengths\":[";for(size_t i=0;i<first.size();++i)std::cout<<(i?",":"")<<first[i].size();std::cout<<"]}\n";return 0;
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}

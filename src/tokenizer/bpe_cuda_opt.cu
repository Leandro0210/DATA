#include "data/bpe_cuda_opt.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace data::bpe {
namespace {
using Clock=std::chrono::steady_clock;
using U=unsigned int;
using Key=unsigned long long;
constexpr U B=256, H=max_vocab*max_vocab;
static_assert(sizeof(U)==4 && sizeof(Key)==8,"CUDA integer widths");
void check(cudaError_t e,const char* at){if(e!=cudaSuccess) throw std::runtime_error(std::string(at)+": "+cudaGetErrorString(e));}
#define CUDA_CHECK(expr) check((expr),#expr)
void sync(){CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());}
void require(bool ok,const char* why){if(!ok) throw std::runtime_error(why);}
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
U blocks(U n){return (n-1)/B+1;} // n>0; avoids overflow

template<class T> struct Device {
    T* p=nullptr;
    explicit Device(std::size_t n){CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p) cudaFree(p);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    Device(Device&& x) noexcept:p(x.p){x.p=nullptr;}
    Device& operator=(Device&&)=delete;
};
// All lanes participate in the ballot; only valid lanes enter match_any.
__global__ void count_pairs(const Token* tokens,const U* doc,U n,U v,U* counts){
    U i=blockIdx.x*B+threadIdx.x;
    bool valid=i+1<n && doc[i]==doc[i+1];
    U mask=__ballot_sync(0xffffffffu,valid);
    if(valid){
        U key=U(tokens[i])*v+tokens[i+1];
        U peers=__match_any_sync(mask,key);
        if((threadIdx.x&31)==U(__ffs(peers)-1))atomicAdd(counts+key,U(__popc(peers)));
    }
}
// Pack fixed-stride lexicographic key even though the histogram uses active stride v.
__device__ Key pack(U count,U index){return count?((Key(count)<<32)|Key(0xffffffffu-index)):0ull;}
__device__ Key warp_max(Key x){
    for(int delta=16;delta>0;delta/=2){Key y=__shfl_down_sync(0xffffffffu,x,delta);if(y>x)x=y;}
    return x;
}
__device__ void block_max(Key x,Key* out){
    __shared__ Key warps[B/32];U lane=threadIdx.x&31,warp=threadIdx.x/32;
    x=warp_max(x);if(lane==0)warps[warp]=x;__syncthreads();
    if(warp==0){x=lane<B/32?warps[lane]:0ull;x=warp_max(x);if(lane==0)out[blockIdx.x]=x;}
}
__global__ void reduce_counts(const U* counts,U v,Key* out){
    U i=blockIdx.x*B+threadIdx.x;
    Key x=i<v*v?pack(counts[i],(i/v)*max_vocab+i%v):0ull;
    block_max(x,out);
}
__global__ void reduce_keys(const Key* in,U n,Key* out){
    U i=blockIdx.x*B+threadIdx.x;block_max(i<n?in[i]:0ull,out);
}
// For unequal tokens, matches cannot overlap. Mark only the right token.
__global__ void mark_unequal(const Token* x,const U* doc,U n,Token a,Token b,U* removed){
    U i=blockIdx.x*B+threadIdx.x;
    if(i<n)removed[i]=(i>0 && doc[i-1]==doc[i] && x[i-1]==a && x[i]==b)?1u:0u;
}
// Equal-token runs: one owner per run, with disjoint writes. Buffer zeroed first.
// This deliberately naive serial work inside each run avoids quadratic backtracking.
__global__ void mark_equal_runs(const Token* x,const U* doc,U n,Token a,U* removed){
    U i=blockIdx.x*B+threadIdx.x;
    if(i>=n || x[i]!=a || (i>0 && doc[i-1]==doc[i] && x[i-1]==a))return;
    for(U j=i;j+1<n && doc[j+1]==doc[i] && x[j]==a && x[j+1]==a;j+=2)removed[j+1]=1u;
}
// Inclusive scan: register shuffles within warps, shared memory only for warp totals.
__device__ U warp_scan(U x){
    U lane=threadIdx.x&31;
    for(U delta=1;delta<32;delta*=2){U y=__shfl_up_sync(0xffffffffu,x,delta);if(lane>=delta)x+=y;}
    return x;
}
__global__ void scan_blocks(const U* in,U* out,U* sums,U n){
    __shared__ U totals[B/32];U t=threadIdx.x,i=blockIdx.x*B+t,lane=t&31,warp=t/32;
    U x=warp_scan(i<n?in[i]:0u);
    if(lane==31)totals[warp]=x;__syncthreads();
    if(warp==0){U w=warp_scan(lane<B/32?totals[lane]:0u);if(lane<B/32)totals[lane]=w;}
    __syncthreads();
    if(warp)x+=totals[warp-1];
    if(i<n)out[i]=x;if(t==B-1)sums[blockIdx.x]=x;
}
__global__ void add_offsets(U* out,const U* sums_scan,U n){
    U i=blockIdx.x*B+threadIdx.x;
    if(i<n && blockIdx.x>0)out[i]+=sums_scan[blockIdx.x-1];
}
struct Scan {
    std::vector<Device<U>> sums, prefix;
    explicit Scan(U n){for(;;){U k=blocks(n);sums.emplace_back(k);prefix.emplace_back(k);if(k==1)break;n=k;}}
    void run(const U* in,U* out,U n,std::size_t level=0){
        U k=blocks(n);scan_blocks<<<k,B>>>(in,out,sums[level].p,n);CUDA_CHECK(cudaGetLastError());
        if(k>1){run(sums[level].p,prefix[level].p,k,level+1);if(level>0){add_offsets<<<k,B>>>(out,prefix[level].p,n);CUDA_CHECK(cudaGetLastError());}}
    }
};
__global__ void scatter(const Token* x,const U* doc,const U* removed,const U* prefix,const U* block_prefix,U n,Token id,Token* y,U* new_doc){
    U i=blockIdx.x*B+threadIdx.x;
    if(i>=n || removed[i])return;
    U dst=i-prefix[i]-(blockIdx.x?block_prefix[blockIdx.x-1]:0u);
    y[dst]=(i+1<n && removed[i+1] && doc[i]==doc[i+1])?id:x[i];new_doc[dst]=doc[i];
}
}
TrainingResult train_cuda_optimized(const Corpus& docs,unsigned target){
    require(target>=base_vocab && target<=max_vocab,"target must be 256..1024");
    TrainingResult r;r.input_tokens=count_tokens(docs);
    // A 32-bit count cannot overflow for this bound; keeps scan/grid arithmetic safe.
    require(r.input_tokens>0 && r.input_tokens<=0x7fffffffull && docs.size()<=0x7fffffffull,"unsupported corpus size");
    for(const auto& d:docs)for(auto t:d)require(t<base_vocab,"training must start from bytes");
    U n=static_cast<U>(r.input_tokens);r.output_tokens=n;
    if(target==base_vocab)return r;
    std::vector<Token> flat;std::vector<U> ids;flat.reserve(n);ids.reserve(n);
    for(std::size_t i=0;i<docs.size();++i){flat.insert(flat.end(),docs[i].begin(),docs[i].end());ids.insert(ids.end(),docs[i].size(),static_cast<U>(i));}
    Device<Token> a(n),b(n);Device<U> da(n),db(n),removed(n),prefix(n),hist(H);
    Device<Key> k1(blocks(H)),k2(blocks(H));Scan scan(n);
    CUDA_CHECK(cudaMemcpy(a.p,flat.data(),n*sizeof(Token),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p,ids.data(),n*sizeof(U),cudaMemcpyHostToDevice));
    Token* x=a.p;Token* y=b.p;U* d=da.p;U* dy=db.p;
    for(unsigned v=base_vocab;v<target;++v){
        auto t=Clock::now();CUDA_CHECK(cudaMemset(hist.p,0,v*v*sizeof(U)));
        count_pairs<<<blocks(n),B>>>(x,d,n,v,hist.p);sync();r.histogram_seconds+=seconds(t);
        t=Clock::now();reduce_counts<<<blocks(v*v),B>>>(hist.p,v,k1.p);CUDA_CHECK(cudaGetLastError());
        U k=blocks(v*v);Key* from=k1.p;Key* to=k2.p;
        while(k>1){reduce_keys<<<blocks(k),B>>>(from,k,to);CUDA_CHECK(cudaGetLastError());k=blocks(k);std::swap(from,to);}
        Key best=0;CUDA_CHECK(cudaMemcpy(&best,from,sizeof(best),cudaMemcpyDeviceToHost));sync();r.argmax_seconds+=seconds(t);
        require(best!=0,"corpus exhausted before requested vocabulary");U pair=0xffffffffu-static_cast<U>(best);
        Merge m{static_cast<Token>(pair/max_vocab),static_cast<Token>(pair%max_vocab),static_cast<Token>(v),best>>32};
        require(m.left<v && m.right<v && m.count>0,"invalid GPU argmax");
        t=Clock::now();
        if(m.left!=m.right){mark_unequal<<<blocks(n),B>>>(x,d,n,m.left,m.right,removed.p);}
        else{CUDA_CHECK(cudaMemset(removed.p,0,n*sizeof(U)));mark_equal_runs<<<blocks(n),B>>>(x,d,n,m.left,removed.p);}
        CUDA_CHECK(cudaGetLastError());scan.run(removed.p,prefix.p,n);
        scatter<<<blocks(n),B>>>(x,d,removed.p,prefix.p,scan.prefix[0].p,n,m.id,y,dy);CUDA_CHECK(cudaGetLastError());
        U eliminated=0;CUDA_CHECK(cudaMemcpy(&eliminated,(blocks(n)>1?scan.prefix[0].p+blocks(n)-1:scan.sums[0].p),sizeof(U),cudaMemcpyDeviceToHost));sync();
        require(eliminated>0 && eliminated<=n/2 && eliminated<=m.count,"invalid GPU compaction");
        n-=eliminated;std::swap(x,y);std::swap(d,dy);r.compact_seconds+=seconds(t);r.merges.push_back(m);
    }
    r.output_tokens=n;validate_merges(r.merges);return r;
}
}

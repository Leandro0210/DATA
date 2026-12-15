#include "data/cpu_ops.hpp"
#include "data/cpu_ops_mt.hpp"
#ifdef DATA_SCOREBOARD_CUDA
#include "data/cuda_attention.hpp"
#include "data/cuda_norm_attention_opt.hpp"
#endif
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <cmath>
#include <memory>
#include <algorithm>
using namespace data::inference;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv){try{
    if(argc!=8)throw std::invalid_argument("N D HEADS WINDOW BACKEND ROUNDS CAPTURE");
    std::size_t n=std::stoul(argv[1]),d=std::stoul(argv[2]),h=std::stoul(argv[3]),w=std::stoul(argv[4]),rounds=std::stoul(argv[6]);std::string backend=argv[5];
    if(!n||n>2048||!d||d>1024||!h||d%h||!rounds||rounds>20||w>n)throw std::invalid_argument("shape");
    cpu::Matrix x(n,3*d);std::uint32_t state=1337;for(std::size_t i=0;i<x.size();++i){state=1664525u*state+1013904223u;x.data()[i]=float(int(state>>16)-32768)/32768.0f;}
    mt::ThreadPool pool(backend=="CPU-MT2"?2:1);mt::Ops ops(pool);std::vector<float> ref(n*d),current(n*d);std::ofstream out(argv[7],std::ios::binary);if(!out)throw std::runtime_error("capture open");
#ifdef DATA_SCOREBOARD_CUDA
    const bool gpu=backend=="CUDA-naive"||backend=="CUDA-opt";
    std::unique_ptr<cuda::Matrix> dx;if(gpu){dx=std::make_unique<cuda::Matrix>(n,3*d);dx->upload(x.data(),x.size());cuda::synchronize();}
#endif
    std::cout<<"[";
    for(std::size_t r=0;r<rounds;++r){std::int64_t ns=0;
#ifdef DATA_SCOREBOARD_CUDA
        if(gpu){cuda::synchronize();auto a=Clock::now();auto y=backend=="CUDA-opt"?cuda::opt::causal_attention(*dx,h,w):cuda::causal_attention(*dx,h,w);cuda::synchronize();ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-a).count();y.download(current.data(),current.size());}
        else
#endif
        {if(backend!="CPU-seq"&&backend!="CPU-MT2")throw std::invalid_argument("backend");auto a=Clock::now();auto y=backend=="CPU-seq"?cpu::causal_attention(x,h,w):ops.causal_attention(x,h,w);ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-a).count();std::copy(y.data(),y.data()+y.size(),current.begin());}
        for(float v:current)if(!std::isfinite(v))throw std::runtime_error("nonfinite");if(ns<=0)throw std::runtime_error("timing");
        if(!r){ref=current;out.write(reinterpret_cast<const char*>(ref.data()),ref.size()*sizeof(float));if(!out)throw std::runtime_error("capture");}else if(std::memcmp(ref.data(),current.data(),ref.size()*sizeof(float)))throw std::runtime_error("repeat mismatch");
        if(r)std::cout<<',';std::cout<<ns;
    }std::cout<<"]\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

#include "data/cuda_linear_opt.hpp"
#include "data/cpu_ops_mt.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <stdexcept>
using namespace data::inference;namespace g=cuda;namespace o=cuda::opt;
using Clock=std::chrono::steady_clock;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Event {cudaEvent_t e;Event(){check(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}void record(){check(cudaEventRecord(e));}};
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
int main(int argc,char** argv){try{
 if(argc!=2)throw std::runtime_error("weights required");auto h=ModelWeights::load(argv[1]);g::DeviceWeights w(h);mt::ThreadPool pool(2);mt::Ops ops(pool);Event a,b;
 std::cout<<std::setprecision(17)<<"operation,n,backend,round,warmup,host_ms,device_ms,max_abs\n";
 for(auto which:{LayerTensor::qkv_weight,LayerTensor::fc1_weight,LayerTensor::fc2_weight}){
  auto hb=h.layer(0,static_cast<LayerTensor>(static_cast<size_t>(which)+1));auto hw=h.layer(0,which);auto gb=w.layer(0,static_cast<LayerTensor>(static_cast<size_t>(which)+1));auto gw=w.layer(0,which);
  const char* name=which==LayerTensor::qkv_weight?"qkv":which==LayerTensor::fc1_weight?"fc1":"fc2";
  for(size_t n:{1,8,32,128,512}){cpu::Matrix x(n,hw.cols);for(size_t i=0;i<x.size();++i)x.data()[i]=float(int((i*17+13)%127)-63)/64;auto ref=cpu::linear(x,hw,&hb);g::Matrix dx(n,hw.cols);std::vector<float> actual(ref.size());
   for(int r=0;r<12;++r)for(int j=0;j<3;++j){int mode=(r+j)%3;double wall=0,dev=0,err=0;
    if(mode==0){auto t=Clock::now();auto y=ops.linear(x,hw,&hb);wall=elapsed(t);std::copy(y.data(),y.data()+y.size(),actual.begin());}
    else{g::synchronize();auto t=Clock::now();dx.upload(x.data(),x.size());a.record();auto y=mode==1?g::linear(dx,gw,&gb):o::linear(dx,gw,&gb,o::LinearAlgorithm::automatic);b.record();check(cudaEventSynchronize(b.e));float ms;check(cudaEventElapsedTime(&ms,a.e,b.e));dev=ms;y.download(actual.data(),actual.size());wall=elapsed(t);}
    for(size_t i=0;i<actual.size();++i){double e=std::abs(double(actual[i])-ref.data()[i]);if(!std::isfinite(actual[i])||e>.001+.0001*std::abs(ref.data()[i]))throw std::runtime_error("kernel tolerance");err=std::max(err,e);}
    if(!(wall>0)|| (mode&&!(dev>0)))throw std::runtime_error("nonpositive time");std::cout<<name<<','<<n<<','<<(mode==0?"cpu_mt":mode==1?"cuda_naive":"cuda_opt")<<','<<r<<','<<(r<2)<<','<<wall<<','<<dev<<','<<err<<'\n';
   }
  }
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

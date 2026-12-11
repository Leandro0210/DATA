#pragma once
#include "cuda_compat.h"
#include <array>
#include <iostream>
__global__ void data_smoke_add_one(int* output, int n) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<static_cast<unsigned>(n)) output[i]=static_cast<int>(i)+1;
}
inline int smoke_main() {
    int count=0;
#ifdef __CUDACC__
    const auto status=cudaGetDeviceCount(&count);
    if(status!=cudaSuccess || count==0) {
        std::cerr << "BLOCKED: no usable CUDA device: " << cudaGetErrorString(status) << '\n'; return 77;
    }
#else
    CHECK(cudaGetDeviceCount(&count));
#endif
    constexpr int n=37;
    std::array<int,n> actual{};
    int* device=nullptr;
    CHECK(cudaMalloc(&device,n*sizeof(int)));
    launch(data_smoke_add_one,dim3(cdiv(n,16)),dim3(16),device,n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(actual.data(),device,n*sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(device));
    for(int i=0;i<n;++i) if(actual[i]!=i+1) { std::cerr << "Mismatch at " << i << '\n'; return 1; }
    std::cout << "PASS: " << CUDA_BACKEND << " (37 elements, partial block)\n";
    return 0;
}

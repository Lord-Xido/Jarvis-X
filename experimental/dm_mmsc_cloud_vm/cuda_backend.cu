#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
__global__ void evaluate(const uint32_t* a,size_t n,const uint32_t* p,uint32_t* out){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){uint32_t v=p[0];for(int j=0;j<7;j++)v+=p[j+1]*a[7*i+j];out[i]=v;}}
bool gpu_eval(const uint32_t* in,size_t n,const uint32_t* p,uint32_t* out){if(!n)return true;uint32_t *a=nullptr,*b=nullptr,*c=nullptr;bool ok=false;do{if(cudaMalloc(&a,n*7*4)!=cudaSuccess||cudaMalloc(&b,32)!=cudaSuccess||cudaMalloc(&c,n*4)!=cudaSuccess)break;if(cudaMemcpy(a,in,n*7*4,cudaMemcpyHostToDevice)!=cudaSuccess||cudaMemcpy(b,p,32,cudaMemcpyHostToDevice)!=cudaSuccess)break;evaluate<<<(n+255)/256,256>>>(a,n,b,c);if(cudaGetLastError()!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)break;ok=cudaMemcpy(out,c,n*4,cudaMemcpyDeviceToHost)==cudaSuccess;}while(false);cudaFree(a);cudaFree(b);cudaFree(c);return ok;}

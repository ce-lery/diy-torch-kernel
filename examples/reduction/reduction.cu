#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "reduction.h"

/**
 * @brief Reduction by atomicAdd
**/
__global__ void Reduction0Kernel(float *a, float *gpu_sum, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements&&0<i) {
        atomicAdd(&a[0],a[i]);
    }
}

torch::Tensor Reduction0(torch::Tensor &a)
{
    int numElements = a.numel();
    a = a.contiguous();

    // float* a_ptr = (float*)a.data_ptr();

    // auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor gpu_sum = torch::empty(a.numel());
    gpu_sum[0]=0;
    
    dim3 block = (256);
    dim3 grid = ((numElements+block.x-1)/block.x);
    Reduction0Kernel<<<grid, block>>>((float*)a.data_ptr(), 
                               NULL, 
                               numElements);

    // printf("gpu_sum:%f\n", gpu_sum[0]);

    return a[0];
}


// /**
//  * @brief Reduction by Interleave
//  * @attention numElements is 2^x.
// **/
// __global__ void Reduction1Kernel(float *a, int numElements)
// {
//     int i = blockDim.x * blockIdx.x + threadIdx.x;
//     // int stride = numElements/2;

//     if (i < numElements) {
//         // int n = numElements;
//         for(int stride=numElements/2;stride > 0;stride>>=1){
//             if(i<stride){
//                 a[i] += a[i+stride];
//                 // printf("i:%d,stride:%d,a[i]:%f\n",i,stride,a[i]);
//             }
//             // n >>= 1;
//         }
//     }

// }

// torch::Tensor Reduction1(torch::Tensor &a)
// {
//     int numElements = a.numel();
//     a = a.contiguous();

//     dim3 block = (256);
//     dim3 grid = ((numElements+block.x-1)/block.x);
//     Reduction1Kernel<<<grid, block>>>((float*)a.data_ptr(), 
//                                numElements);

//     return a[0];
// }

// #include <cooperative_groups.h>

// /**
//  * @brief Reduction by Interleave with loop unroll
//  * @attention numElements is 2^x.
// **/
// __global__ void Reduction2Kernel(float *a, int numElements)
// {
//     int i = blockDim.x * blockIdx.x * 2 + threadIdx.x;

//     if(i+blockDim.x < numElements){
//         a[i] += a[i+blockDim.x];
//     }

//     if (i < numElements) {
//         // int n = numElements;
//         for(int stride=numElements/2;stride > 0;stride>>=1){
//             if(i<stride){
//                 a[i] += a[i+stride];
//                 // printf("i:%d,stride:%d,a[i]:%f\n",i,stride,a[i]);
//             }
//             // n >>= 1;
//         }
//     }

// }

// torch::Tensor Reduction2(torch::Tensor &a)
// {
//     int numElements = a.numel();
//     a = a.contiguous();

//     dim3 block = (256);
//     dim3 grid = ((numElements+block.x-1)/block.x);
//     Reduction2Kernel<<<grid, block>>>((float*)a.data_ptr(), 
//                                numElements);

//     return a[0];
// }

__global__ void Reduction3Kernel(float* a, float* gpu_sum, int numElements) 
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    float local_sum = 0.0f;

    // CAUTION: `if(idx<numElements)` isn't needed. 
    // Because the idx is 0 clear in the first grid stride loop, added 0.

    // grid stride loop for numElements >  blockIdx.x * blockDim.x
    for (int i = idx; i < numElements; i += blockDim.x * gridDim.x) {
        local_sum += a[i];
    }

    // shufl down each warp (loop unroll) 
    local_sum += __shfl_down_sync(0xffffffff, local_sum, 16);
    local_sum += __shfl_down_sync(0xffffffff, local_sum, 8);
    local_sum += __shfl_down_sync(0xffffffff, local_sum, 4);
    local_sum += __shfl_down_sync(0xffffffff, local_sum, 2);
    local_sum += __shfl_down_sync(0xffffffff, local_sum, 1);

    // smem[] is individually built each block.
    // For example, block0' s smem is difference from block1's smem.
    __shared__ float smem[32];
    int laneID = threadIdx.x % 32;
    int warpID = threadIdx.x / 32;

    // initialization by 0 clear
    if (warpID == 0) smem[laneID] = 0;
    // sync all threads in one blocks
    __syncthreads();

    // all lane0 of each warp copies local_sum to smem
    // In this case, thread size per block is less than 1024(32*32).
    // Because warp size is 32, and each warp's lane 0 write difference area of smem.
    // The area size max is 32, so thread size per block max is 32*32.
    if (laneID == 0) smem[warpID] = local_sum;
    // sync all threads in one blocks
    __syncthreads();

    // shufl down each block
    // Currently, the warp sum of each block is in smem. So, add these to gpu_sum.
    if (warpID == 0) {
        local_sum = smem[threadIdx.x];
        local_sum += __shfl_down_sync(0xffffffff, local_sum, 16);
        local_sum += __shfl_down_sync(0xffffffff, local_sum, 8);
        local_sum += __shfl_down_sync(0xffffffff, local_sum, 4);
        local_sum += __shfl_down_sync(0xffffffff, local_sum, 2);
        local_sum += __shfl_down_sync(0xffffffff, local_sum, 1);

        // all thread 0 of each blocks add `local_sum` to gpu_sum
        if (threadIdx.x == 0) {
            atomicAdd(&gpu_sum[0], local_sum);
        }
    }

}

torch::Tensor Reduction3(torch::Tensor &a)
{
    int numElements = a.numel();
    a = a.contiguous();

    // float* a_ptr = (float*)a.data_ptr();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor gpu_sum = torch::zeros(1,options);
    // gpu_sum[0]=0;
    
    dim3 block = (256);
    // dim3 grid = ((numElements+block.x-1)/block.x);
    dim3 grid = (1024); // fix it. If tensor size overs of block*grid, grid stride loop is applied in kernel.
    Reduction3Kernel<<<grid, block>>>((float*)a.data_ptr(), 
                                      (float*)gpu_sum.data_ptr(), 
                                      numElements);

    // printf("gpu_sum:%f\n", gpu_sum[0]);

    return gpu_sum;
}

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

    if (i < numElements) {
        atomicAdd(&gpu_sum[0],a[i]);
    }
}

torch::Tensor Reduction0(torch::Tensor &a)
{
    int numElements = a.numel();
    a = a.contiguous();

    float* a_ptr = (float*)a.data_ptr();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor gpu_sum = torch::zeros_like(a, options);
    
    dim3 block = (256);
    dim3 grid = ((numElements+block.x-1)/block.x);
    Reduction0Kernel<<<grid, block>>>((float*)a.data_ptr(), 
                               (float*)gpu_sum.data_ptr(), 
                               numElements);

    // printf("gpu_sum:%f\n", gpu_sum[0]);

    return gpu_sum[0];
}


/**
 * @brief Reduction by Interleave
 * @attention numElements is 2^x.
**/
__global__ void Reduction1Kernel(float *a, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    // int stride = numElements/2;

    if (i < numElements) {
        // int n = numElements;
        for(int stride=numElements/2;stride > 0;stride>>=1){
            if(i<stride){
                a[i] += a[i+stride];
                // printf("i:%d,stride:%d,a[i]:%f\n",i,stride,a[i]);
            }
            // n >>= 1;
        }
    }

}

torch::Tensor Reduction1(torch::Tensor &a)
{
    int numElements = a.numel();
    a = a.contiguous();

    dim3 block = (256);
    dim3 grid = ((numElements+block.x-1)/block.x);
    Reduction1Kernel<<<grid, block>>>((float*)a.data_ptr(), 
                               numElements);

    return a[0];
}
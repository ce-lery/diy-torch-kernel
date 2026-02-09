#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "add.h"
#include "utility.h"

__global__ void AddKernel(float *out, const float *a, const float *b, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        out[i] = a[i] + b[i];
    }
}

torch::Tensor Add(torch::Tensor &a, torch::Tensor &b)
{
    check_tensor_on_cuda(a, "a", __func__);
    check_tensor_on_cuda(b, "b", __func__);

    int numElements = a.numel();

    a = a.contiguous();
    b = b.contiguous();
    torch::Tensor out = torch::empty_like(a);

    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();
    float* out_ptr = (float*)out.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    AddKernel<<<blocksPerGrid, threadsPerBlock>>>(out_ptr, a_ptr, b_ptr, numElements);

    return out;
}

__global__ void MulKernel(float *a, const float *b, int numElements)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    //if (i < numElements) {
        // grid-stride loop
        for(int i=idx;i<numElements;i+=stride){
            a[i] = a[i]*b[i];
        }
    //}
}

torch::Tensor Mul(torch::Tensor &a, torch::Tensor &b)
{
    check_tensor_on_cuda(a, "a", __func__);
    check_tensor_on_cuda(b, "b", __func__);

    int numElements = a.numel();
    a = a.contiguous();
    b = b.contiguous();

    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();

    //int threadsPerBlock = 256;
    //int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    //int blocksPerGrid = 1024;
    MulKernel<<<1024, 256>>>(a_ptr, b_ptr, numElements);

    return a;
}

__global__ void SubKernel(float *a, const float* __restrict__ b, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        a[i] -=  b[i];
    }
}

torch::Tensor Sub(torch::Tensor &a, torch::Tensor &b)
{
    check_tensor_on_cuda(a, "a", __func__);
    check_tensor_on_cuda(b, "b", __func__);

    int numElements = a.numel();
    a = a.contiguous();
    b = b.contiguous();

    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SubKernel<<<blocksPerGrid, threadsPerBlock>>>(a_ptr, b_ptr, numElements);

    return a;
}

#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "add.h"
#include "utility.h"

__global__ void AddKernel(float *a, const float *b, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        a[i] = a[i] + b[i];
    }
}

torch::Tensor Add(torch::Tensor &a, torch::Tensor &b)
{
    check_tensor_on_cuda(a, "a", __func__);
    check_tensor_on_cuda(b, "b", __func__);

    // Allocate the host input vector A, B, and C
    int numElements = a.numel();

    a = a.contiguous();
    b = b.contiguous();
    
    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    AddKernel<<<blocksPerGrid, threadsPerBlock>>>(a_ptr, b_ptr, numElements);

    #ifdef DEBUG
        std::cout << "output: " << std::endl << a << std::endl;
    #endif

    return a;
}

__global__ void MulKernel(float *a, const float *b, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        a[i] = a[i] * b[i];
    }
}

torch::Tensor Mul(torch::Tensor &a, torch::Tensor &b)
{
    check_tensor_on_cuda(a, "a", __func__);
    check_tensor_on_cuda(b, "b", __func__);

    // Allocate the host input vector A, B, and C
    int numElements = a.numel();
    a = a.contiguous();
    b = b.contiguous();

    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    MulKernel<<<blocksPerGrid, threadsPerBlock>>>(a_ptr, b_ptr, numElements);

    #ifdef DEBUG
        std::cout << "output: " << std::endl << a << std::endl;
    #endif

    return a;
}

__global__ void SubKernel(float *a, const float *b, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        a[i] = a[i] - b[i];
    }
}

torch::Tensor Sub(torch::Tensor &a, torch::Tensor &b)
{
    check_tensor_on_cuda(a, "a", __func__);
    check_tensor_on_cuda(b, "b", __func__);

    // Allocate the host input vector A, B, and C
    int numElements = a.numel();
    a = a.contiguous();
    b = b.contiguous();

    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SubKernel<<<blocksPerGrid, threadsPerBlock>>>(a_ptr, b_ptr, numElements);

    #ifdef DEBUG
        std::cout << "output: " << std::endl << a << std::endl;
    #endif

    return a;
}

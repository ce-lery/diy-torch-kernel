#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "gemm.h"

__global__ void AddKernel(float *a, const float *b, float *c, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        c[i] = a[i] + b[i];
    }
}

torch::Tensor Add(torch::Tensor &a, torch::Tensor &b)
{
    int numElements = a.numel();

    a = a.contiguous();
    b = b.contiguous();

    float* a_ptr = (float*)a.data_ptr();
    float* b_ptr = (float*)b.data_ptr();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor c = torch::empty_like(a, options);
    float* c_ptr = (float*)c.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    AddKernel<<<blocksPerGrid, threadsPerBlock>>>(a_ptr, b_ptr, c_ptr, numElements);

    return c;
}
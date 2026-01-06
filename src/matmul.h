#pragma once

#include <cstdio>
#include <stdexcept>
#include <vector>
#include <functional>
#include <iostream>
#include <string>

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime_api.h>
#include <torch/extension.h>


inline void checkCudaStatus(cudaError_t status)
{
    if (status != cudaSuccess) {
        printf("cuda API failed with status %d: %s\n", status, cudaGetErrorString(status));
        throw std::logic_error("cuda API failed");
    }
}

inline void checkCublasStatus(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("cuBLAS API failed with status %d\n", status);
        throw std::logic_error("cuBLAS API failed");
    }
}

//template <typename InType>
//void MakeIdentityMatrix(std::vector<InType> &A, int n, int N);

// torch::Tensor Matmul(const torch::Tensor &_A, const torch::Tensor &_B);
torch::Tensor Matmul(const torch::Tensor &_A, 
                     const torch::Tensor &_B, 
                     const std::optional<torch::Tensor>& bias_opt,
                     bool broadcastA, 
                     bool broadcastB,
                     bool transposeA,
                     bool transposeB);

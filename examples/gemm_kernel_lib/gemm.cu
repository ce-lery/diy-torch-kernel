#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_batched.h>

//#include <cutlass/util/host_tensor.h>

#include "gemm.h"

torch::Tensor CutlassGemmKernel(torch::Tensor &a, torch::Tensor &b)
{
    // Define the GEMM operation
    // refer: https://github.com/NVIDIA/cutlass/blob/main/examples/05_batched_gemm/batched_gemm.cu
    using Gemm = cutlass::gemm::device::GemmBatched<
    float,                           // ElementA
    cutlass::layout::RowMajor,       // LayoutA
    float,                           // ElementB
    cutlass::layout::RowMajor,       // LayoutB
    float,                           // ElementOutput
    cutlass::layout::RowMajor,       // LayoutOutput
    float,                           // ElementAccumulator
    cutlass::arch::OpClassSimt,      // tag indicating Tensor Cores
    cutlass::arch::Sm89              // tag indicating target GPU compute architecture
    >;

    // Define the problem size
    int m     = a.size(-2);//512;
    int k     = a.size(-1);//256;
    int n     = b.size(-1);//128;
    int batch = a.numel() / (m*k);

    // std::cout << "print" << std::endl;
    // std::cout << m << " " << k << " " << n << std::endl;

    float alpha = 1.0f;
    float beta = 0.0f;

    // Allocate device memory
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({batch,m,n}, options);

    a = a.contiguous();
    b = b.contiguous();
    float const *ptrA = a.data_ptr<float>();
    float const *ptrB = b.data_ptr<float>();
    float const *ptrC = out.data_ptr<float>();
    float       *ptrD = out.data_ptr<float>();

    int lda = k;    //leading dimension a (RowMajor)
    int ldb = n;    //leading dimension b (RowMajor)
    int ldc = n;    //leading dimension c (RowMajor)
    int ldd = n;    //leading dimension d (RowMajor)

    long long int stride_a = (a.dim()==2)? 0 : m * k;  // element number of 1 batch of A
    long long int stride_b = (b.dim()==2)? 0 : k * n;  // element number of 1 batch of B
    long long int stride_c = (out.dim()==2)? 0 : m * n;  // element number of 1 batch of C
    long long int stride_d = (out.dim()==2)? 0 : m * n;

    // Launch GEMM on the device
    Gemm gemm_operator;
    Gemm::Arguments args(
        {m, n, k},
        {ptrA, lda}, stride_a,  // TensorRef to A device tensor
        {ptrB, ldb}, stride_b,  // TensorRef to B device tensor
        {ptrC, ldc}, stride_c,  // TensorRef to C device tensor
        {ptrD, ldd}, stride_d,  // TensorRef to D device tensor
        {alpha, beta},           // epilogue operation arguments
        batch
    );
    cutlass::Status status = gemm_operator(args);

    if (status != cutlass::Status::kSuccess) {
        std::cout << "error" << std::endl;
        // return -1;
    }

    return out;
}
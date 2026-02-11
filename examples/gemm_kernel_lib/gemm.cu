#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>

//#include <cutlass/util/host_tensor.h>

#include "gemm.h"

torch::Tensor CutlassGemmKernel(torch::Tensor &a, torch::Tensor &b)
{
    // Define the GEMM operation
    using CutlassGemm = cutlass::gemm::device::Gemm<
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
    int m = a.size(-2);//512;
    int k = a.size(-1);//256;
    int n = b.size(-1);//128;

    std::cout << "print" << std::endl;
    std::cout << m << " " << k << " " << n << std::endl;

    float alpha = 1.0f;
    float beta = 0.0f;

    // Allocate device memory
    // cutlass::HostTensor<cutlass::half_t, cutlass::layout::ColumnMajor> A({M, K});
    // cutlass::HostTensor<cutlass::half_t, cutlass::layout::ColumnMajor> B({K, N});
    // cutlass::HostTensor<cutlass::half_t, cutlass::layout::ColumnMajor> C({M, N});
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({m,n}, options);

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

    // Launch GEMM on the device
    CutlassGemm gemm_operator;
    CutlassGemm::Arguments args(
        {m, n, k},
        {ptrA, lda},            // TensorRef to A device tensor
        {ptrB, ldb},            // TensorRef to B device tensor
        {ptrC, ldc},            // TensorRef to C device tensor
        {ptrD, ldd},            // TensorRef to D device tensor
        {alpha, beta}           // epilogue operation arguments
    );
    cutlass::Status status = gemm_operator(args);

    if (status != cutlass::Status::kSuccess) {
        std::cout << "error" << std::endl;
        // return -1;
    }

    return out;
}
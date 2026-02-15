#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_batched.h>

#include "matmul.h"

/**
 * @brief Matmul funciton between float tensor and float tensor
 * @details
 *      Compute following.
 *          D = alpha*(A*B) + beta*(C)
 *      If you want to calculate "out = input @ weight.T", please set input.T to A, and set weight.T to B. 
 *      Because A is be transposed , and B is't be transposed in this function.
 *  
 * @param a: tensor A that type is float (ex. Activation)
 * @param b: tensor B that type is float (ex. Weight)
 * @param bias_opt: tensor C that type is float (ex. bias). the shape must be (n,)
 * @param transposeA: tensor C that type is float (ex. Bias)
 * @param transposeB: output tensor D that type is float
 * 
 * @ref
 * https://zenn.dev/kojiban_cpp/articles/660ef6893cc762
 * https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul
**/
torch::Tensor Matmul(
    const torch::Tensor &_A, 
    const torch::Tensor &_B,
    const std::optional<torch::Tensor>& bias_opt,
    bool broadcastA, 
    bool broadcastB,
    bool transposeA = false,
    bool transposeB = false
)
{
    torch::Tensor a = _A.contiguous();
    torch::Tensor b = _B.contiguous();

    // Define the problem size
    int m     = (transposeA)? a.size(-1) : a.size(-2);//512;
    int k     = (transposeA)? a.size(-2) : a.size(-1);//256;
    int n     = (transposeB)? b.size(-2): b.size(-1);//128;
    int batch = a.numel() / (m*k);

    // Allocate device memory
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    // torch::Tensor out = torch::zeros({batch,m,n}, options);
    torch::Tensor out;
    if(a.dim()==2)       out = torch::empty({m,n}, options);
    else if(a.dim()==3)  out = torch::empty({a.size(0),m,n}, options);
    else if(a.dim()==4)  out = torch::empty({a.size(0),a.size(1),m,n}, options);
    else if(a.dim()==5)  out = torch::empty({a.size(0),a.size(1),a.size(2),m,n}, options);

    a = a.contiguous();
    b = b.contiguous();
    float const *ptrA = a.data_ptr<float>();
    float const *ptrB = b.data_ptr<float>();
    // float const *ptrC = out.data_ptr<float>();
    float       *ptrD = out.data_ptr<float>();

    int lda = (transposeA)? m : k;    //leading dimension a (RowMajor)
    int ldb = (transposeB)? k : n;    //leading dimension b (RowMajor)
    // int ldc = n;    //leading dimension c (RowMajor)
    int ldd = n;    //leading dimension d (RowMajor)

    long long int stride_a = (a.dim()==2)? 0 : m * k;  // element number of 1 batch of A
    long long int stride_b = (b.dim()==2)? 0 : k * n;  // element number of 1 batch of B
    // long long int stride_c = (out.dim()==1)? 0 : n;  // element number of 1 batch of C
    long long int stride_d = (out.dim()==2)? 0 : m * n;

    // Define bias
    auto bias = bias_opt.has_value()
        ? c10::MaybeOwned<torch::Tensor>::borrowed(*bias_opt)
        : c10::MaybeOwned<torch::Tensor>::owned(std::in_place);
    
    float *ptrC = nullptr ;
    int ldc = 0;
    long long int stride_c = 0;
    // CAUTION!! bias shape must be `(n,)`
    if (bias->defined()) {
        // suport only bias(1 dim.)
        torch::Tensor bias_cast = *bias;
        bias_cast = bias_cast.unsqueeze(0).expand({m, n}).contiguous();

        ptrC = bias_cast.data_ptr<float>();
        ldc = n;
        stride_c = 0;
    }
    else{
        ptrC = out.data_ptr<float>();
        ldc = n;
        stride_c = n;
    }

    float alpha = 1.0f;
    float beta = (bias->defined()) ? 1.0f : 0.0f; 

    // Define the GEMM operation
    cutlass::Status status;
    if(transposeA&&transposeB){
        // refer: https://github.com/NVIDIA/cutlass/blob/main/examples/05_batched_gemm/batched_gemm.cu
        using Gemm = cutlass::gemm::device::GemmBatched<
            float, cutlass::layout::ColumnMajor,    
            float, cutlass::layout::ColumnMajor,       
            float, cutlass::layout::RowMajor,
            float, cutlass::arch::OpClassSimt, cutlass::arch::Sm89>;
        // Launch GEMM on the device
        Gemm::Arguments args(
            {m, n, k},
            {ptrA, lda}, stride_a,  // TensorRef to A device tensor
            {ptrB, ldb}, stride_b,  // TensorRef to B device tensor
            {ptrC, ldc}, stride_c,  // TensorRef to C device tensor
            {ptrD, ldd}, stride_d,  // TensorRef to D device tensor
            {alpha, beta},           // epilogue operation arguments
            batch
        );
        Gemm gemm_operator;
        status = gemm_operator(args);
    }
    else if(transposeA){
        // refer: https://github.com/NVIDIA/cutlass/blob/main/examples/05_batched_gemm/batched_gemm.cu
        using Gemm = cutlass::gemm::device::GemmBatched<
            float, cutlass::layout::ColumnMajor,    
            float, cutlass::layout::RowMajor,       
            float, cutlass::layout::RowMajor,
            float, cutlass::arch::OpClassSimt, cutlass::arch::Sm89>;
        // Launch GEMM on the device
        Gemm::Arguments args(
            {m, n, k},
            {ptrA, lda}, stride_a,  // TensorRef to A device tensor
            {ptrB, ldb}, stride_b,  // TensorRef to B device tensor
            {ptrC, ldc}, stride_c,  // TensorRef to C device tensor
            {ptrD, ldd}, stride_d,  // TensorRef to D device tensor
            {alpha, beta},           // epilogue operation arguments
            batch
        );
        Gemm gemm_operator;
        status = gemm_operator(args);
    }
    else if(transposeB){
        // refer: https://github.com/NVIDIA/cutlass/blob/main/examples/05_batched_gemm/batched_gemm.cu
        using Gemm = cutlass::gemm::device::GemmBatched<
            float, cutlass::layout::RowMajor,    
            float, cutlass::layout::ColumnMajor,       
            float, cutlass::layout::RowMajor,
            float, cutlass::arch::OpClassSimt, cutlass::arch::Sm89>;
        // Launch GEMM on the device
        Gemm::Arguments args(
            {m, n, k},
            {ptrA, lda}, stride_a,  // TensorRef to A device tensor
            {ptrB, ldb}, stride_b,  // TensorRef to B device tensor
            {ptrC, ldc}, stride_c,  // TensorRef to C device tensor
            {ptrD, ldd}, stride_d,  // TensorRef to D device tensor
            {alpha, beta},           // epilogue operation arguments
            batch
        );
        Gemm gemm_operator;
        status = gemm_operator(args);
    }
    else{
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
        // Launch GEMM on the device

        Gemm::Arguments args(
            {m, n, k},
            {ptrA, lda}, stride_a,  // TensorRef to A device tensor
            {ptrB, ldb}, stride_b,  // TensorRef to B device tensor
            {ptrC, ldc}, stride_c,  // TensorRef to C device tensor
            {ptrD, ldd}, stride_d,  // TensorRef to D device tensor
            {alpha, beta},           // epilogue operation arguments
            batch
        );
        Gemm gemm_operator;
        status = gemm_operator(args);
    }

    if (status != cutlass::Status::kSuccess) {
        std::cout << "error" << std::endl;
        // return -1;
    }

    return out;
}
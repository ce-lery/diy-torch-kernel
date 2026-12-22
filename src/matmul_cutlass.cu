#include <iostream>
#include <stdio.h>
#include <vector>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <cutlass/gemm/device/gemm_universal.h>

#include "matmul.h"

/**
 * @brief Run one cutlass SIMT GEMM (multistage mainloop with cp.async, Sm80 or later).
 * @details If split_k > 1, K is split into split_k slices and reduced serially (only for batch == 1).
**/
template <typename LayoutA, typename LayoutB, typename ThreadblockShape, typename WarpShape, int Stages>
cutlass::Status RunGemm(
    int m, int n, int k, int batch, int split_k,
    const float *ptrA, int lda, long long int stride_a,
    const float *ptrB, int ldb, long long int stride_b,
    const float *ptrC, int ldc, long long int stride_c,
    float *ptrD, int ldd, long long int stride_d,
    float alpha, float beta
)
{
    using Gemm = cutlass::gemm::device::GemmUniversal<
        float, LayoutA,
        float, LayoutB,
        float, cutlass::layout::RowMajor,
        float,
        cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
        ThreadblockShape, WarpShape, cutlass::gemm::GemmShape<1, 1, 1>,
        cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        Stages, 1, 1>;

    bool use_split_k = (split_k > 1);
    typename Gemm::Arguments args(
        use_split_k ? cutlass::gemm::GemmUniversalMode::kGemm : cutlass::gemm::GemmUniversalMode::kBatched,
        {m, n, k},
        use_split_k ? split_k : batch,
        {alpha, beta},
        ptrA, ptrB, ptrC, ptrD,
        stride_a, stride_b, stride_c, stride_d,
        lda, ldb, ldc, ldd
    );

    // workspace (semaphores for serial split-k) is taken from the torch caching allocator
    size_t workspace_size = Gemm::get_workspace_size(args);
    torch::Tensor workspace = torch::empty({(long long int)workspace_size},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));

    Gemm gemm_operator;
    cutlass::Status status = gemm_operator.initialize(args, workspace.data_ptr());
    if (status != cutlass::Status::kSuccess) return status;
    return gemm_operator.run();
}

/**
 * @brief Select the tile shape and split-k slices from the problem size, and run the GEMM.
 * @details
 *      - large problem (enough 256x128 tiles to fill the GPU): 256x128 tile, 4 stages
 *      - others: 64x64 tile, 5 stages. If batch == 1, K is split by split-k to increase the number of threadblocks.
**/
template <typename LayoutA, typename LayoutB>
cutlass::Status DispatchGemm(
    int m, int n, int k, int batch,
    const float *ptrA, int lda, long long int stride_a,
    const float *ptrB, int ldb, long long int stride_b,
    const float *ptrC, int ldc, long long int stride_c,
    float *ptrD, int ldd, long long int stride_d,
    float alpha, float beta
)
{
    long long int large_tiles = (long long int)((m + 255) / 256) * ((n + 127) / 128) * batch;
    if (large_tiles >= 96) {
        return RunGemm<LayoutA, LayoutB, cutlass::gemm::GemmShape<256, 128, 8>, cutlass::gemm::GemmShape<64, 64, 8>, 4>(
            m, n, k, batch, 1, ptrA, lda, stride_a, ptrB, ldb, stride_b, ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }
    int split_k = (batch == 1) ? std::min(std::max(k / 320, 1), 32) : 1;
    return RunGemm<LayoutA, LayoutB, cutlass::gemm::GemmShape<64, 64, 8>, cutlass::gemm::GemmShape<32, 64, 8>, 5>(
        m, n, k, batch, split_k, ptrA, lda, stride_a, ptrB, ldb, stride_b, ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
}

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

    // If B is shared by all batches (2D), fold the batch into m and run one large GEMM.
    if(!transposeA && b.dim()==2 && a.dim()>2){
        m = m*batch;
        batch = 1;
    }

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
        bias_cast = bias_cast.contiguous();

        // ldc=0 broadcasts bias to all rows without copying it to (m,n).
        ptrC = bias_cast.data_ptr<float>();
        ldc = 0;
        stride_c = 0;
    }
    else{
        ptrC = out.data_ptr<float>();
        ldc = n;
        stride_c = n;
    }

    float alpha = 1.0f;
    float beta = (bias->defined()) ? 1.0f : 0.0f; 

    // Run the GEMM. ColumnMajor layout means the operand is transposed.
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    cutlass::Status status;
    if(transposeA&&transposeB){
        status = DispatchGemm<Col, Col>(m, n, k, batch, ptrA, lda, stride_a, ptrB, ldb, stride_b,
                                        ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }
    else if(transposeA){
        status = DispatchGemm<Col, Row>(m, n, k, batch, ptrA, lda, stride_a, ptrB, ldb, stride_b,
                                        ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }
    else if(transposeB){
        status = DispatchGemm<Row, Col>(m, n, k, batch, ptrA, lda, stride_a, ptrB, ldb, stride_b,
                                        ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }
    else{
        status = DispatchGemm<Row, Row>(m, n, k, batch, ptrA, lda, stride_a, ptrB, ldb, stride_b,
                                        ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }

    if (status != cutlass::Status::kSuccess) {
        std::cout << "error" << std::endl;
        // return -1;
    }

    return out;
}
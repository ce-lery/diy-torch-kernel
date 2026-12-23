#include <iostream>
#include <stdio.h>
#include <vector>
#include <algorithm>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <cutlass/gemm/device/gemm_universal.h>

#include "matmul.h"

template <typename LayoutA, typename LayoutB, typename ThreadblockShape, typename WarpShape, int Stages>
using SimtGemm = cutlass::gemm::device::GemmUniversal<
    float, LayoutA,
    float, LayoutB,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    ThreadblockShape, WarpShape, cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages, 1, 1>;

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
    using Gemm = SimtGemm<LayoutA, LayoutB, ThreadblockShape, WarpShape, Stages>;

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

// tile candidates: threadblock shape, warp shape, stages
using TileL = cutlass::gemm::GemmShape<256, 128, 8>; using WarpL = cutlass::gemm::GemmShape<64, 64, 8>; constexpr int kStagesL = 4;
using TileM = cutlass::gemm::GemmShape<128, 128, 8>; using WarpM = cutlass::gemm::GemmShape<32, 64, 8>; constexpr int kStagesM = 4;
using TileS = cutlass::gemm::GemmShape<64, 64, 8>;   using WarpS = cutlass::gemm::GemmShape<32, 64, 8>; constexpr int kStagesS = 5;

// number of threadblocks (output tiles)
static long long int EstimateTiles(int m, int n, int batch, int tile_m, int tile_n)
{
    return (long long int)((m + tile_m - 1) / tile_m) * ((n + tile_n - 1) / tile_n) * batch;
}

/**
 * @brief Estimate the GEMM time (arbitrary unit) of one tile shape and split-k slices.
 * @details
 *      time = (threadblocks per SM) * tile_m * tile_n * (k / split_k + overhead) / efficiency
 *      - threadblocks per SM: ceil(threadblocks / SMs).
 *        If only a few threadblocks run on an SM, they cannot use the whole SM,
 *        so at least min_fill * occupancy threadblocks are counted per wave.
 *      - efficiency: relative throughput of the tile shape
 *      - serial split-k adds the reduction cost of split_k partial tiles
 *      The coefficients are fitted to the GEMMs of GPT2 (batch 8 and 12) on RTX 5090.
**/
static double EstimateGemmCost(int m, int n, int k, int batch, int tile_m, int tile_n,
                               int occupancy, double efficiency, double min_fill, int split_k, int num_sms)
{
    long long int tiles = EstimateTiles(m, n, batch, tile_m, tile_n) * split_k;
    long long int waves = (tiles + (long long int)num_sms * occupancy - 1) / ((long long int)num_sms * occupancy);
    double blocks_per_sm = std::max((double)((tiles + num_sms - 1) / num_sms), waves * occupancy * min_fill);
    double cost = blocks_per_sm * tile_m * tile_n * ((double)k / split_k + 32.0) / efficiency;
    if (split_k > 1) cost += 64.0 * tile_m * tile_n * split_k;
    return cost;
}

static int NumSMs()
{
    static int num_sms = 0;
    if (num_sms == 0) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    }
    return num_sms;
}

/**
 * @brief Select the tile shape and split-k slices from the problem size, and run the GEMM.
 * @details
 *      All candidates (256x128, 128x128, 64x64 tile) x (split-k 1, 2, 4, 6) are estimated by EstimateGemmCost,
 *      and the fastest one is run. This avoids the wave quantization (e.g. 192 tiles on 170 SMs) and
 *      too large tiles for small matrices (e.g. 256x256 matrices of attention).
 *      split-k is used only if batch == 1 and the threadblocks without split-k cannot fill one wave.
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
    static const int occupancy[3] = {
        std::max(SimtGemm<LayoutA, LayoutB, TileL, WarpL, kStagesL>::maximum_active_blocks(), 1),
        std::max(SimtGemm<LayoutA, LayoutB, TileM, WarpM, kStagesM>::maximum_active_blocks(), 1),
        std::max(SimtGemm<LayoutA, LayoutB, TileS, WarpS, kStagesS>::maximum_active_blocks(), 1),
    };
    const int tile_m[3] = {TileL::kM, TileM::kM, TileS::kM};
    const int tile_n[3] = {TileL::kN, TileM::kN, TileS::kN};
    const double efficiency[3] = {1.0, 0.8, 0.5};
    const double min_fill[3] = {1.0, 1.0, 0.5};
    const int split_k_candidates[4] = {1, 2, 4, 6};
    int num_sms = NumSMs();

    int best_tile = 0, best_split_k = 1;
    double best_cost = -1.0;
    for (int t = 0; t < 3; t++) {
        for (int split_k : split_k_candidates) {
            // split-k is only for the problem that cannot fill one wave of threadblocks
            if (split_k > 1 && (batch != 1 || EstimateTiles(m, n, batch, tile_m[t], tile_n[t]) >= (long long int)num_sms * occupancy[t])) break;
            double cost = EstimateGemmCost(m, n, k, batch, tile_m[t], tile_n[t], occupancy[t], efficiency[t], min_fill[t], split_k, num_sms);
            if (best_cost < 0 || cost < best_cost) {
                best_cost = cost; best_tile = t; best_split_k = split_k;
            }
        }
    }

    if (best_tile == 0) {
        return RunGemm<LayoutA, LayoutB, TileL, WarpL, kStagesL>(
            m, n, k, batch, best_split_k, ptrA, lda, stride_a, ptrB, ldb, stride_b, ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }
    if (best_tile == 1) {
        return RunGemm<LayoutA, LayoutB, TileM, WarpM, kStagesM>(
            m, n, k, batch, best_split_k, ptrA, lda, stride_a, ptrB, ldb, stride_b, ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
    }
    return RunGemm<LayoutA, LayoutB, TileS, WarpS, kStagesS>(
        m, n, k, batch, best_split_k, ptrA, lda, stride_a, ptrB, ldb, stride_b, ptrC, ldc, stride_c, ptrD, ldd, stride_d, alpha, beta);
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
/*
 * Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

 // Refer: https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuBLASLt/LtFp8Matmul/sample_cublasLt_LtFp8Matmul.cu

#include <iostream>
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <torch/extension.h>

#include "matmul.h"
#include "utility.h"

using namespace torch;


/**
 * @brief Matmul funciton between float tensor and float tensor
 * @details
 *      Compute following.
 *          D = alpha*(A*B) + beta*(C)
 *      If you want to calculate "out = input @ weight.T", please set input.T to A, and set weight.T to B. 
 *      Because A is be transposed , and B is't be transposed in this function.
 *      
 *      Backward in Linear, "input_grad(e5m2) = output_grad(e5m2) @ weight(e4m3)", 
 *      "weight_grad(e5m2) = output_grad.T(e5m2) @ input(e4m3)", 
 *      and "bias_grad(e5m2) = output_grad(e5m2).view(-1, weight_bf16.shape[0]).sum(0)".
 * @param A: tensor A that type is float (ex. Activation)
 * @param B: tensor B that type is float (ex. Weight)
 * @param C: tensor C that type is float (ex. Bias)
 * @param D: output tensor D that type is float
 * 
 * @ref
 * https://zenn.dev/kojiban_cpp/articles/660ef6893cc762
 * https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul
**/

void LtCompute(cublasLtHandle_t ltHandle,
                 int batch_size, int m, int n, int k,
                 size_t strideA, size_t strideB, size_t strideOut,
                 const float *A, const float *B, const float *bias, float *D,
                //  void *workspace, size_t workspaceSize,
                 bool broadcastA = false,
                 bool broadcastB = false,
                 bool transposeA = false,
                 bool transposeB = false)
{
    // create operation desciriptor; see cublasLtMatmulDescAttributes_t for details about defaults; here we just need to
    // set the transforms for A and B
    cublasLtMatmulDesc_t operationDesc = NULL;
    // REFER: https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul:~:text=Ada%20(%E3%82%B3%E3%83%B3%E3%83%94%E3%83%A5%E3%83%BC%E3%83%86%E3%82%A3%E3%83%B3%E3%82%B0%E6%A9%9F%E8%83%BD%208.9)%E3%80%81Hopper%20(%E3%82%B3%E3%83%B3%E3%83%94%E3%83%A5%E3%83%BC%E3%83%86%E3%82%A3%E3%83%B3%E3%82%B0%E6%A9%9F%E8%83%BD%209.0)%E3%80%81%E3%81%8A%E3%82%88%E3%81%B3%20Blackwell%20GeForce%20(%E3%82%B3%E3%83%B3%E3%83%94%E3%83%A5%E3%83%BC%E3%83%86%E3%82%A3%E3%83%B3%E3%82%B0%E6%A9%9F%E8%83%BD%2012.x)%20GPU%20%E3%81%A7%E3%81%AF%E3%80%81A%20%E3%81%AF%E8%BB%A2%E7%BD%AE%E3%81%95%E3%82%8C%E3%80%81B%20%E3%81%AF%E8%BB%A2%E7%BD%AE%E3%81%95%E3%82%8C%E3%81%AA%E3%81%84%20(%E3%80%8CTN%E3%80%8D%E5%BD%A2%E5%BC%8F)%20%E5%BF%85%E8%A6%81%E3%81%8C%E3%81%82%E3%82%8A%E3%81%BE%E3%81%99%E3%80%82
    // A is must be transposed, and B is must be non-transposed.
    cublasOperation_t transa = (transposeA) ? CUBLAS_OP_T : CUBLAS_OP_N; //CUBLAS_OP_T: transposing operation
    cublasOperation_t transb = (transposeB) ? CUBLAS_OP_T : CUBLAS_OP_N; //CUBLAS_OP_N: non-transposing operation
    // cublasOperation_t transc = CUBLAS_OP_N; //CUBLAS_OP_N: non-transposing operation

    // create operation desciriptor; see cublasLtMatmulDescAttributes_t for details about defaults; here we just need to
    // set the transforms for A and B
    // https://docs.nvidia.com/cuda/cublas/#cublasltmatmuldesccreate
    checkCublasStatus(cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    // operation descriptor https://docs.nvidia.com/cuda/cublas/#cublasltmatmuldescsetattribute
    //CUBLASLT_MATMUL_DESC_TRANSA: add (CUBLAS_OP_T) to A https://docs.nvidia.com/cuda/cublas/#cublasltmatmuldescattributes-t
    checkCublasStatus(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
    checkCublasStatus(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
    //  checkCublasStatus(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSC, &transc, sizeof(transc)));

    // create matrix descriptors, we are good with the details here so no need to set any extra attributes
    // table of supported type combinations can be found in the documentation: https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul
    cublasLtMatrixLayout_t Adesc = NULL, Bdesc = NULL, Cdesc = NULL, Ddesc = NULL;
    //std::cout << "a_cuda_data_type: " << a_cuda_data_type << std::endl;
    //std::cout << "b_cuda_data_type: " << b_cuda_data_type << std::endl;
    //std::cout << "d_cuda_data_type: " << d_cuda_data_type << std::endl;

    checkCublasStatus(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_32F, transa == CUBLAS_OP_N ? m : k, transa == CUBLAS_OP_N ? k : m, transa == CUBLAS_OP_N ? m : k));
    checkCublasStatus(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_32F, transb == CUBLAS_OP_N ? k : n, transb == CUBLAS_OP_N ? n : k, transb == CUBLAS_OP_N ? k : n));
    checkCublasStatus(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, m, n, m));
    checkCublasStatus(cublasLtMatrixLayoutCreate(&Ddesc, CUDA_R_32F, m, n, m));

    // Strided Batched GEMM (used for non-flash attention, equivalent to cublasGemmStridedBatchedEx)
    // https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuBLASLt/LtHSHgemmStridedBatchSimple/sample_cublasLt_LtHSHgemmStridedBatchSimple.cu
    if (batch_size > 1) {
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Adesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size, sizeof(batch_size)));
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Bdesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size, sizeof(batch_size)));
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Cdesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size, sizeof(batch_size)));
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Ddesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size, sizeof(batch_size)));

        // if use broadcast, set `actual_strideA` to 0 
        size_t actual_strideA = broadcastA ? 0 : strideA;
        size_t actual_strideB = broadcastB ? 0 : strideB;

        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Adesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &actual_strideA, sizeof(actual_strideA)));
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Bdesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &actual_strideB, sizeof(actual_strideB)));
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Cdesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideOut, sizeof(strideOut)));
        checkCublasStatus(cublasLtMatrixLayoutSetAttribute(Ddesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideOut, sizeof(strideOut)));

    }

    // https://github1s.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/common/gemm/cublaslt_gemm.cu#L318
    if (bias != nullptr) {
        cudaDataType_t bias_type = CUDA_R_32F; 
        checkCublasStatus(cublasLtMatmulDescSetAttribute(
            operationDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));
        checkCublasStatus(cublasLtMatmulDescSetAttribute(
            operationDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        checkCublasStatus(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                &epilogue, sizeof(epilogue)));
    }

    size_t workspaceSize = 1024 * 1024 * 4;
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, 0);
    auto workspace = torch::empty({static_cast<int64_t>(workspaceSize)},options);
    cublasLtMatmulPreference_t preference = NULL;
    checkCublasStatus(cublasLtMatmulPreferenceCreate(&preference));
    //https://docs.nvidia.com/cuda/cublas/#cublasltmatmulpreferenceattributes-t
    checkCublasStatus(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceSize, sizeof(workspaceSize)));

    // choose huristic
    // https://docs.nvidia.com/cuda/cublas/#heuristics-cache
    // https://docs.nvidia.com/cuda/cublas/#cublasltmatmulalgogetheuristic
    int returnedResults = 0;
    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    checkCublasStatus(cublasLtMatmulAlgoGetHeuristic(ltHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, 1, &heuristicResult, &returnedResults));

    if (returnedResults == 0) {
        checkCublasStatus(CUBLAS_STATUS_NOT_SUPPORTED);
    }

    const float alpha_tmp=1.0f;
    float beta_tmp = 0.0f;
    checkCublasStatus(cublasLtMatmul(ltHandle,
                                     operationDesc,
                                     &alpha_tmp,
                                     A,
                                     Adesc,
                                     B,
                                     Bdesc,
                                     &beta_tmp, // if C==nullptr, beta must be 0.
                                     nullptr, // (use_bias == true)?C:nullptr
                                     Cdesc,
                                     D,
                                     Ddesc,
                                     &heuristicResult.algo,
                                     workspace.data_ptr(),
                                     workspaceSize,
                                     0));

    // release resource
    if (preference) checkCublasStatus(cublasLtMatmulPreferenceDestroy(preference));
    if (Ddesc) checkCublasStatus(cublasLtMatrixLayoutDestroy(Ddesc));
    if (Cdesc) checkCublasStatus(cublasLtMatrixLayoutDestroy(Cdesc));
    if (Bdesc) checkCublasStatus(cublasLtMatrixLayoutDestroy(Bdesc));
    if (Adesc) checkCublasStatus(cublasLtMatrixLayoutDestroy(Adesc));
    if (operationDesc) checkCublasStatus(cublasLtMatmulDescDestroy(operationDesc));
}

/**
 * @brief Matmul funciton between float tensor and float tensor
 * @details
 *  Examples:
 *      LtMatmul(float A, float B, float C, float D, 
 *                  float Ascale = float(2.0f), float Bscale = float(0.5f), float Cscale = float(1.0f), float Dscale = float(1.0f),
 *                  float alpha = float(0.0f), float beta = float(0.0f), size_t workspaceSize = 1024 * 1024 * 4, int N = 1);
 * @param A: tensor A that type is float (ex. Activation)
 * @param B: tensor B that type is float (ex. Weight)
 * @param C: tensor C that type is float (ex. Bias)
 * @param D: output tensor D that type is float
 * @ref
 *  https://zenn.dev/kojiban_cpp/articles/660ef6893cc762
 * https://github.com/pytorch/pytorch/blob/638603aafeb4d9309952250b93a447722e1be248/aten/src/ATen/cuda/CUDABlas.cpp#L311
**/

void LtMatmul(
    int batch_size, int m, int n, int k,
    size_t strideA, size_t strideB, size_t strideOut,
    float *Adev,
    float *Bdev,
    float *bias,
    float *Ddev,
    // size_t workspaceSize, int N,
    bool broadcastA = false,
    bool broadcastB = false,
    bool transposeA = false,
    bool transposeB = false
)
{
    // void *workspace;
    // float *Cdev=nullptr;
    cublasLtHandle_t ltHandle;

    /*** create workspace **/
    checkCublasStatus(cublasLtCreate(&ltHandle));
    // checkCudaStatus(cudaMalloc(&workspace, workspaceSize));

    /*** Matmul ***/
    LtCompute(ltHandle,
                 batch_size, m, n, k,
                 strideA, strideB, strideOut,
                 Adev, Bdev, bias, Ddev,
                //  workspace, workspaceSize,
                 broadcastA, broadcastB,
                 transposeA, transposeB);

    checkCublasStatus(cublasLtDestroy(ltHandle));
    // checkCudaStatus(cudaFree(workspace));

    return;
}

/**
 * @brief Matmul funciton
 * @details
 *  Examples:
 *      (1) out = Matmul(x, weight, bias, false, true,false,true);
 *      (2) out = Matmul(x, weight, std::nullopt, false, true,false,true);
 * @ref
 *  https://github.com/pytorch/pytorch/blob/638603aafeb4d9309952250b93a447722e1be248/aten/src/ATen/cuda/CUDABlas.cpp#L1567
 **/
torch::Tensor Matmul(
    const torch::Tensor &_A, 
    const torch::Tensor &_B, 
    const std::optional<torch::Tensor>& bias_opt,
    bool broadcastA, 
    bool broadcastB,
    bool transposeA,
    bool transposeB
)
{
    int m=0, n=0, k=0;
    if(transposeA){
        m = _A.size(-1);
        k = _A.size(-2);
    }
    else{
        m = _A.size(-2);
        k = _A.size(-1);
    }

    if(transposeB){
        n = _B.size(-2);
    }
    else{
        n = _B.size(-1);
    }

    int batch_size = _A.numel()/(m*k);

    torch::Tensor A = _A.contiguous();
    torch::Tensor B = _B.contiguous();

    // get hedder address of tensor
    float* A_ptr = (float* )A.data_ptr();
    // get hedder address of tensor
    float* B_ptr = (float* )B.data_ptr();

    // refs::https://discuss.pytorch.org/t/cannot-move-a-tensor-created-on-the-gpu-to-the-cpu-in-libtorch/180715
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);

    // torch::Tensor output = torch::zeros({m,n}, options);
    torch::Tensor output;
    if(A.dim()==2)  output = torch::empty({m,n}, options);
    else if(A.dim()==3)  output = torch::empty({_A.size(0),m,n}, options);
    else if(A.dim()==4)  output = torch::empty({_A.size(0),_A.size(1),m,n}, options);
    else if(A.dim()==5)  output = torch::empty({_A.size(0),_A.size(1),_A.size(2),m,n}, options);

    // output = output.to(torch::kCUDA);
    float* D_ptr = (float*)output.data_ptr();

    // compute stride
    size_t strideA = broadcastA ? 0 : m*k;
    size_t strideB = broadcastB ? 0 : k*n;


    // extract bias
    auto bias = bias_opt.has_value()
        ? c10::MaybeOwned<Tensor>::borrowed(*bias_opt)
        : c10::MaybeOwned<Tensor>::owned(std::in_place);
    
    float* bias_ptr = nullptr;
    if (bias->defined()) {
        // out.add_(*bias);
        torch::Tensor bias_cast = *bias;
        bias_ptr = (float*)bias_cast.data_ptr();
    }

    LtMatmul(batch_size, n, m, k, 
             strideB,strideA, m*n,
             B_ptr, A_ptr, bias_ptr, D_ptr, 
            //  workspaceSize, 1,
             broadcastB,broadcastA,
             transposeB,transposeA);

    return output;
}

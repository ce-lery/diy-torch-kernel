#include <iostream>
#include <cuda_runtime.h>
#include <torch/torch.h>
#include "utility.h"

namespace py = pybind11;
using namespace torch;
#define BLOCK_SIZE 16

/**
 * @brief matmul function (kernel)
 * @details 
 * @return void
 * @note 
 * https://github.com/hova88/CUDA-MatMul-Practice/tree/main
**/
__global__ void MatmulKernel(
    const float* a, 
    const float* b, 
    float* c, 
    int m, 
    int n, 
    int k,
    int batch_size) 
{
    int row = blockIdx.x * blockDim.x + threadIdx.x ; 
    int col = blockIdx.y * blockDim.y + threadIdx.y ; // conitguous in memory

    if(row<m*batch_size && col<n*batch_size && row/m==col/n){
        float sum = (0.0f);

        for (int i = 0; i < k; ++i) {
            sum += a[row * k + i] * b[i * n + col%n + col/n*k*n];
        }
        // C = α*(A@B)+β*C
        c[row * n + col%n] = sum + c[row * n + col%n];
    }
}

/**
 * @brief matmul function 
 * @details 
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
 * @note 
 * https://github.com/hova88/CUDA-MatMul-Practice/tree/main
**/
torch::Tensor Matmul(const torch::Tensor &_A, const torch::Tensor &_B)
{
    int m = _A.size(-2);
    int k = _A.size(-1);
    int n = _B.size(-1);
    int batch_size = _A.numel()/(m*k);

    check_tensor_on_cuda(_A, "A", __func__);
    check_tensor_on_cuda(_B, "B", __func__);

    torch::Tensor A = _A.contiguous();
    torch::Tensor B = _B.contiguous();

    float* A_ptr = (float*)A.data_ptr();
    float* B_ptr = (float*)B.data_ptr();

    // refs::https://discuss.pytorch.org/t/cannot-move-a-tensor-created-on-the-gpu-to-the-cpu-in-libtorch/180715
    torch::Dtype dtype=torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({batch_size,m,n}, options);

    // output = output.to(torch::kCUDA);
    float* C_ptr = (float*)out.data_ptr();

    // Invoke kernel
    dim3 dimBlock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 dimGrid((batch_size*m+BLOCK_SIZE-1)/ BLOCK_SIZE, (batch_size*n+BLOCK_SIZE-1)/ BLOCK_SIZE);
    MatmulKernel<<<dimGrid, dimBlock>>>(A_ptr,B_ptr,C_ptr,m,n,k,batch_size);

    if(A.dim()==4)  out = out.view({A.size(0),-1,m,n});

    return out;
}

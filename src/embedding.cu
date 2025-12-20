#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include "utility.h"


__global__ void EmbeddingForwardKernel(
    float *weight, 
    int *indices,
    float *out,
    int weight_columns,
    int indecies_numel
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < indecies_numel){
        for(int k=0;k<weight_columns;k++){
            out[i*weight_columns+k] = weight[indices[i]*weight_columns+k];
            #ifdef DEBUG
                printf("i:%d, k:%d, indices[i]:%d, [indices[i]*weight_columns+k]:%d, weight[indices[i]*weight_columns+k]:%f, out[i*weight_columns+k]=%f\n", \
                  i, k, indices[i], indices[i]*weight_columns+k ,float(weight[indices[i]*weight_columns+k]), float(out[i*weight_columns+k]));
            #endif
        }
    }
}


/**
 * @brief embedding_forward
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
 * @param weight: weight table (embededed table)
 * @param indecies: index (tensor of token id)
 * @note 
 * https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/Embedding.cpp#L37
 * https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
**/
torch::Tensor EmbeddingForward(const torch::Tensor &_weight, const torch::Tensor &_indices)
{
    //TODO: check dtype

    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_weight, "weight", __func__);
    check_tensor_on_cuda(_indices, "indices", __func__);

    // Allocate the host input vector A, B, and C
    int m = _weight.size(-1);
    int n = _indices.size(-1);
    int numElements = _indices.numel();
    //std::cout << m <<" "<< n << " " << numElements<<std::endl;

    torch::Tensor weight = _weight.contiguous();
    torch::Tensor indices = _indices.contiguous();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({numElements/n,n,m}, options);

    float* weight_ptr = (float*)weight.data_ptr();
    int* indices_ptr = (int*)indices.data_ptr();
    float* out_ptr = (float*)out.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    EmbeddingForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        weight_ptr,
        indices_ptr,
        out_ptr,
        m,
        numElements
    );

    if(_indices.dim()==1)       out = out.view({n,m});
    else if(_indices.dim()==2)  out = out.view({-1,n,m});
    else if(_indices.dim()==3)  out = out.view({_indices.size(0),_indices.size(1),n,m});

    #ifdef DEBUG
        std::cout << "weight: " << std::endl << weight << std::endl;
        std::cout << "indices: " << std::endl << indices << std::endl;
        std::cout << "out: " << std::endl << out << std::endl;
    #endif
    return out;
}

/**
 * @brief embedding_backward cuda kernel
 * @details 
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
 * @param weight: weight table (embededed table)
 * @param indecies: index (tensor of token id)
 * @param stride: Embedding table's row number x embedding_dim. If embedding is [n,m], stride is n*m.
 * @note 
 * https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/Embedding.cu#L48
**/
__global__ void EmbeddingBackwardKernel(
    float *grad, 
    int *indices,
    float *out,
    int padding_idx,
    int grad_columns,
    int indecies_columns,
    int indecies_numel
)
{
    // i = glad_columns
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    if(i < grad_columns){
        for(int j=0;j<indecies_numel;j++){
            out[indices[j]*grad_columns+i] += (indices[j]!=padding_idx)? grad[j*grad_columns+i] : (0);
        }
    }

}


/**
 * @brief embedding_backward
 * @details 
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
 * @param weight: weight table (embededed table)
 * @param indecies: index (tensor of token id)
 * @param scale_grad_by_freq: If given, this will scale gradients by the inverse of frequency of the words in the mini-batch. Default False.
 * @param padding_idx:  If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training, i.e. it remains as a fixed “pad”. For a newly constructed Embedding, the embedding vector at padding_idx will default to all zeros, but can be updated to another value to be used as the padding vector.
 * @note 
 * https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/Embedding.cu#L248
 * https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
 * @attention
 * Note that the weights in paddind_idx are ignored. 
 * For example, if you set it to 0, the weights in the 0th row will be ignored from the gradient calculation. 
 * Is it better to set it to -1? No. If you set padding_idx=-1, the last embedding vector is ignored.
 * https://gotutiyan.hatenablog.com/entry/2020/09/02/200144#nnEnbedding%E3%81%AE%E5%85%A5%E5%87%BA%E5%8A%9B
**/
torch::Tensor 
EmbeddingBackward(
    torch::Tensor& _grad,
    torch::Tensor& _indices,
    int64_t num_weights,
    int64_t padding_idx //, 
    //bool scale_grad_by_freq
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_grad, "grad", __func__);
    check_tensor_on_cuda(_indices, "indices", __func__);

    // Allocate the host input vector A, B, and C
    int m = _grad.size(-1);
    int n = _indices.size(-1);
    int numElements = _indices.numel();
    //std::cout << m <<" "<< n << std::endl;

    torch::Tensor grad = _grad.contiguous();
    torch::Tensor indices = _indices.contiguous();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({num_weights,m}, options);

    float* grad_ptr = (float*)grad.data_ptr();
    int* indices_ptr = (int*)indices.data_ptr();
    float* out_ptr = (float*)out.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (m + threadsPerBlock - 1) / threadsPerBlock;
    EmbeddingBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        grad_ptr,
        indices_ptr,
        out_ptr,
        padding_idx,
        m,
        n,
        numElements
    );

    #ifdef DEBUG
        std::cout << "grad: " << std::endl << grad << std::endl;
        std::cout << "indices: " << std::endl << indices << std::endl;
        std::cout << "out: " << std::endl << out << std::endl;
    #endif
  
    return out;
}
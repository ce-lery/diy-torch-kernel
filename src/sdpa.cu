#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cuda/barrier>
#include "sdpa.h"
#include "matmul.h"
#include "nn.h"
#include "add.h"
#include "utility.h"
#include <cmath>

__global__ void MaskedFillKernel(
    float *x, // 4D tensor. 
    float *mask, // 2D tensor. row dim & col dim
    float value,
    int numElements,
    int numRows,
    int numColumns
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int sidx = idx%(numRows*numColumns);

    if (idx < numElements) {
        x[idx] = (mask[sidx]!=(0.0f))? x[idx]:(value);
    }
}

torch::Tensor MaskedFill(
    torch::Tensor &x, 
    torch::Tensor &mask,
    float value
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);
    check_tensor_on_cuda(mask, "mask", __func__);

    int m = x.size(-2);
    int n = x.size(-1);

    x = x.contiguous();
    mask = mask.contiguous();

    float* x_ptr = (float*)x.data_ptr();
    float* mask_ptr = (float*)mask.data_ptr();

    // Launch CUDA Kernel
    int numElements = x.numel();
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    MaskedFillKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,mask_ptr,value,numElements,m,n);

    return x;
}


__global__ void DivideSqrtKSizeKernel(
    float *x, 
    float ksize,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        x[i] = (float(x[i])/sqrtf(ksize));
    }
}


torch::Tensor DivideSqrtKSize(
    torch::Tensor &x, 
    float ksize
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);

    int m = x.size(-2);
    int n = x.size(-1);

    x = x.contiguous();

    float* x_ptr = (float*)x.data_ptr();

    // Launch CUDA Kernel
    int numElements = x.numel();
    // TODO: deal with x.dim()>=5, and x.dim()<=1;

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    DivideSqrtKSizeKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,ksize,numElements);

    return x;
}


std::tuple<torch::Tensor, torch::Tensor>
SdpaForward(
    torch::Tensor &q, 
    torch::Tensor &k,
    torch::Tensor &v,
    const std::optional<torch::Tensor>& mask_opt
)
{
    // check mask_opt
    auto mask = mask_opt.has_value()
        ? c10::MaybeOwned<torch::Tensor>::borrowed(*mask_opt)
        : c10::MaybeOwned<torch::Tensor>::owned(std::in_place);

    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();

    // s = q@k.transpose(-1,-2);
    torch::Tensor w = Matmul(q,k,std::nullopt,false,false,false,true);

    w = DivideSqrtKSize(w, k.size(-1));

    if(mask->defined()){
        torch::Tensor mask_cast = *mask;
        mask_cast = mask_cast.contiguous();

        w = MaskedFill(w, mask_cast,-1*INFINITY);
    }

    w = SoftmaxForward(w);
    torch::Tensor out = Matmul(w,v,std::nullopt,false,false,false,false);

    return std::tuple<torch::Tensor, torch::Tensor>{out,w};
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
SdpaBackward(
    const torch::Tensor &_dout,
    const torch::Tensor &_w, 
    const torch::Tensor &_q, 
    const torch::Tensor &_k,
    const torch::Tensor &_v,
    const std::optional<torch::Tensor>& mask_opt
)
{
    // check mask_opt
    auto mask = mask_opt.has_value()
        ? c10::MaybeOwned<torch::Tensor>::borrowed(*mask_opt)
        : c10::MaybeOwned<torch::Tensor>::owned(std::in_place);

    torch::Tensor dout = _dout.contiguous();
    torch::Tensor w = _w.contiguous();
    torch::Tensor q = _q.contiguous();
    torch::Tensor k = _k.contiguous();
    torch::Tensor v = _v.contiguous();

    //dv = w.transpose(-2,-1)@dout
    torch::Tensor dv = Matmul(w,dout,std::nullopt,false,false,true,false);
    
    //dw = dout@v.transpose(-2,-1)
    torch::Tensor dw = Matmul(dout,v,std::nullopt,false,false,false,true);
    //ds = softmax_backward_4d(w,dw)
    torch::Tensor ds = SoftmaxBackward(w,dw);

    //ds = masked_fill_backward(ds,mask)
    if(mask->defined()){
        torch::Tensor mask_cast = *mask;
        ds = MaskedFill(ds,mask_cast,0);
    }

    //ds = ds/((k.size(-1)**0.5))
    ds = DivideSqrtKSize(ds, k.size(-1));
    
    //dq = ds@k
    torch::Tensor dq = Matmul(ds,k,std::nullopt,false,false,false,false);
       
    //dk = (q.transpose(-2,-1)@ds).transpose(-2,-1)
    //   = ds.transpose(-2,-1)@q        (by transposing rule of matrix multiplication)
    torch::Tensor dk = Matmul(ds,q,std::nullopt,false,false,true,false);
    //dk = dk.transpose(-1,-2);

    return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{dv,dq,dk};
}

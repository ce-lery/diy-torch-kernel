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
    float *x, 
    float *mask, 
    float value,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        x[i] = (mask[i]!=(0))? x[i]:(value);
    }
}

torch::Tensor MaskedFill(
    torch::Tensor &x, 
    torch::Tensor &mask,
    float value
)
{
    //TODO: check dtype

    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);
    check_tensor_on_cuda(mask, "mask", __func__);

    // Allocate the host input vector A, B, and C
    int m = x.size(-2);
    int n = x.size(-1);
    //std::cout << m <<" "<< n << std::endl;

    x = x.contiguous();
    mask = mask.contiguous();

    float* x_ptr = (float*)x.data_ptr();
    float* mask_ptr = (float*)mask.data_ptr();

    // Launch CUDA Kernel
    int numElements = x.numel();
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    MaskedFillKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,mask_ptr,value,numElements);

    #ifdef INFO
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "mask: " << std::endl << mask << std::endl;
    #endif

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
        #ifdef DEBUG
            printf("i:%d, x[i]:%f,sqrt(ksize):%f\n",i,float(x[i]),sqrtf(ksize));
        #endif
        x[i] = (float(x[i])/sqrtf(ksize));
        #ifdef DEBUG
            printf("i:%d, x[i]:%f\n",i,float(x[i]));
        #endif
    }
}


torch::Tensor DivideSqrtKSize(
    torch::Tensor &x, 
    float ksize
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);

    // Allocate the host input vector A, B, and C
    int m = x.size(-2);
    int n = x.size(-1);
    //std::cout << m <<" "<< n << std::endl;

    x = x.contiguous();

    float* x_ptr = (float*)x.data_ptr();

    // Launch CUDA Kernel
    int numElements = x.numel();
    // TODO: deal with x.dim()>=5, and x.dim()<=1;

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    DivideSqrtKSizeKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,ksize,numElements);

    #ifdef INFO
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "mask: " << std::endl << mask << std::endl;
    #endif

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
    #ifdef INFO
        std::cout << "\033[36m>>>>>>>>> SOURCE_CODE_LOG >>>>>>>>>\033[m" << std::endl;
    #endif
    // check mask_opt
    auto mask = mask_opt.has_value()
        ? c10::MaybeOwned<torch::Tensor>::borrowed(*mask_opt)
        : c10::MaybeOwned<torch::Tensor>::owned(std::in_place);

    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();

    // s = q@k.transpose(-1,-2);
    torch::Tensor w = Matmul(q, k.transpose(-1,-2));

    if(!torch::all(torch::logical_not(torch::isnan(w))).item().toBool() ) std::cout << "Assert(sdpa forward): after Matmul_fp8" << std::endl;

    #ifdef INFO
        std::cout <<"q@k^T weight: " << std::endl;
        // std::cout <<"q@k^T weight: " << std::endl << w << std::endl;
    #endif

    w = DivideSqrtKSize(w, k.size(-1));
    if(!torch::all(torch::logical_not(torch::isnan(w))).item().toBool() ) std::cout << "Assert(sdpa forward): after fp8_divide_sqrt_ksize" << std::endl;

    #ifdef INFO
        std::cout <<" w/ksize weight: " << std::endl;
        // std::cout <<" w/ksize weight: " << std::endl << w << std::endl;
    #endif

    if(mask->defined()){
        #ifdef INFO
            std::cout <<"mask: " << std::endl ;
            // std::cout <<"mask: " << std::endl << *mask << std::endl;
            // std::cout << -1*INFINITY << std::endl;
        #endif
        torch::Tensor mask_cast = *mask;
        mask_cast = mask_cast.contiguous();

        w = MaskedFill(w, mask_cast,-1*INFINITY);
        if(!torch::all(torch::logical_not(torch::isnan(w))).item().toBool() ) std::cout << "Assert(sdpa forward): after fp8_masked_fill" << std::endl;

        #ifdef INFO
            std::cout <<" masked_fill weight: " << std::endl;
            // std::cout <<" masked_fill weight: " << std::endl << w << std::endl;
        #endif

    }

    if(!torch::all(torch::logical_not(torch::isnan(w))).item().toBool() ) std::cout << "Assert(sdpa forward): berfore fp8_softmax_forward" << std::endl;

    w = SoftmaxForward(w);
    if(!torch::all(torch::logical_not(torch::isnan(w))).item().toBool() ) std::cout << "Assert(sdpa forward): after fp8_softmax_forward" << std::endl;

    torch::Tensor out = Matmul(w,v);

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
    #ifdef INFO
        std::cout << "\033[36m>>>>>>>>> SOURCE_CODE_LOG >>>>>>>>>\033[m" << std::endl;
    #endif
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
    torch::Tensor dv = Matmul(w.transpose(-1,-2),dout);
    
    //dw = dout@v.transpose(-2,-1)
    torch::Tensor dw = Matmul(dout,v.transpose(-1,-2));
    //ds = softmax_backward_4d(w,dw)
    torch::Tensor ds = SoftmaxBackward(w,dw);

    #ifdef INFO
    std::cout << "ds1:" << std::endl << ds << std::endl;
    #endif
    //ds = masked_fill_backward(ds,mask)
    
    if(mask->defined()){
        torch::Tensor mask_cast = *mask;
        ds = MaskedFill(ds,mask_cast,0);
    }
    #ifdef INFO
    std::cout << "ds2:" << std::endl << ds << std::endl;
    #endif
    //ds = ds/((k.size(-1)**0.5))
    ds = DivideSqrtKSize(ds, k.size(-1));
    #ifdef INFO
    std::cout << "ds3:" << std::endl << ds << std::endl;
    #endif
    
    //dq = ds@k
    //cout << "ds:" << endl << ds << endl;
    //cout << "ds:" << endl << ds << endl;

    torch::Tensor dq = Matmul(ds,k);
    //print("dq:",dq)
       
    //dk = (q.transpose(-2,-1)@ds).transpose(-2,-1)
    torch::Tensor dk = Matmul(q.transpose(-1,-2),ds);
    dk = dk.transpose(-1,-2);

    return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{dv,dq,dk};
    //return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{dv,q,k};
}

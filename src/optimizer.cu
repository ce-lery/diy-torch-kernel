#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include "optimizer.h"
#include "utility.h"


__global__ void SgdKernel(
    float *param, 
    const float *dparam, 
    float *state, 
    const float lr,
    const float momentum,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements && momentum != (0)) {
        state[i] = momentum * state[i] + (1)*dparam[i];
        param[i] = param[i] - lr * state[i];
    }
    else if(i < numElements){
        param[i] = param[i] - lr * dparam[i];
    }

}

std::tuple<torch::Tensor, torch::Tensor> 
Sgd(
    torch::Tensor &_param,
    const torch::Tensor &_dparam,
    torch::Tensor &_state,
    const float _lr,
    const float _momentum
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_param, "param", __func__);
    check_tensor_on_cuda(_dparam, "dparam", __func__);
    check_tensor_on_cuda(_state, "state", __func__);

    int numElements = _param.numel();
    // std::cout << m <<" "<< n << std::endl;

    torch::Tensor param = _param.contiguous();
    torch::Tensor dparam = _dparam.contiguous();
    torch::Tensor state = _state.contiguous();

    float* param_ptr = (float*)param.data_ptr();
    float* dparam_ptr = (float*)dparam.data_ptr();
    float* state_ptr = (float*)state.data_ptr();

    float lr = float(_lr);
    float momentum = float(_momentum);

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;

    #ifdef DEBUG
        std::cout << "lr: " << float(lr) << std::endl;
        std::cout << "momentum: " << float(momentum) << std::endl;
        std::cout << "param: " << std::endl << param << std::endl;
        std::cout << "dparam: " << std::endl << dparam << std::endl;
        std::cout << "state: " << std::endl << state << std::endl;

    #endif

    SgdKernel<<<blocksPerGrid, threadsPerBlock>>>(
        param_ptr,
        dparam_ptr,
        state_ptr,
        lr,
        momentum,
        numElements
    );

    #ifdef DEBUG
        std::cout << "output param: " << std::endl << param.to(torch::kCPU) << std::endl;
        std::cout << "output state: " << std::endl << state.to(torch::kCPU) << std::endl;
    #endif

    return std::tuple<torch::Tensor, torch::Tensor>{std::move(param), std::move(state)};
}


__global__ void AdamwKernel(
    float *param, 
    const float *dparam, 
    float *m, 
    float *v, 
    float lr,
    float beta1,
    float beta2,
    float beta1t,
    float beta2t,
    float eps,
    float weight_decay,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        m[i] = (beta1)*m[i] + (1-beta1)*dparam[i];
        v[i] = (beta2)*v[i] + (1-beta2)*(powf(float(dparam[i]),2));

        param[i] = param[i] - (lr*weight_decay)*param[i];
        param[i] = param[i] - ((lr)*(m[i]/(1-beta1t))/((sqrtf(float(v[i]/(1-beta2t))))+(eps)));
    }

}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
Adamw(
    torch::Tensor &_param, 
    const torch::Tensor &_dparam,
    torch::Tensor &_m, 
    torch::Tensor &_v, 
    const float lr,
    const float beta1,
    const float beta2,
    float beta1t,
    float beta2t,
    const float eps,
    const float weight_decay
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_param, "param", __func__);
    check_tensor_on_cuda(_dparam, "dparam", __func__);
    check_tensor_on_cuda(_m, "m", __func__);
    check_tensor_on_cuda(_v, "v", __func__);

    int numElements = _param.numel();

    torch::Tensor param = _param.contiguous();
    torch::Tensor dparam = _dparam.contiguous();
    torch::Tensor m = _m.contiguous();
    torch::Tensor v = _v.contiguous();

    float* param_ptr = (float*)param.data_ptr();
    float* dparam_ptr = (float*)dparam.data_ptr();
    float* m_ptr = (float*)m.data_ptr();
    float* v_ptr = (float*)v.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    AdamwKernel<<<blocksPerGrid, threadsPerBlock>>>(
        param_ptr, 
        dparam_ptr,
        m_ptr, 
        v_ptr, 
        lr,
        beta1,
        beta2,
        beta1t,
        beta2t,
        eps,
        weight_decay,
        numElements
    );

    #ifdef DEBUG
        std::cout << "lr: " << float(lr) << std::endl;
        std::cout << "beta1: " << float(beta1) << std::endl;
        std::cout << "beta2: " << float(beta2) << std::endl;
        std::cout << "eps: " << float(eps) << std::endl;
        std::cout << "weight_decay: " << float(weight_decay) << std::endl;
        std::cout << "param: " << std::endl << param << std::endl;
        std::cout << "dparam: " << std::endl << dparam << std::endl;
        std::cout << "m: " << std::endl << m << std::endl;
        std::cout << "v: " << std::endl << v << std::endl;
    #endif

    return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{std::move(param), 
                                                                   std::move(m), 
                                                                   std::move(v)};
}

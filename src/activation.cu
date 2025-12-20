#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include "utility.h"


/**
 * @brief error function kernel
 * @details 
 * This function is approximate error function by as follows.
 * $$
 * \mathrm{erf}(x) \approx 1-(a_1t+a_2t^2+a_3t^3)e^{-x^2}, t=\frac{1}{1+px}, (x>=0)\\
 * p=0.47047,a_1= 0.3480242,a_2=−0.0958798,a_3= 0.7478556
 * $$
 * @note 
 * https://en.wikipedia.org/wiki/Error_function#Bounds_and_Numerical_approximations
**/
__device__ __forceinline__ float erf_kernel(float x) 
{
    float abs_x = abs(float(x));
    float p = (0.47047);
    float a1 = (0.3480242);
    float a2 = (-0.0958798);
    float a3 = (0.7478556);
    float t = 1 / (1 + p * abs_x);

    float erf_x = (1) - (a1*t + a2*t*t + a3*t*t*t)*expf(-1*abs_x*abs_x);

    if(x>=(0))    return (erf_x);
    else          return (-1)*(erf_x);
}

/**
 * @brief gelu forward kernel
 * @details 
 * $$
 * \mathrm{GELU}(x) = x\cdot\frac{1}{2}(1+\mathrm{erf}(x/\sqrt2))
 * $$
 * @note 
**/
__global__ void GeluForwardKernel(const float *x, float *out, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        out[i] = x[i] * (0.5) * ((1) + erf_kernel(x[i] / (1.41421356)));
    }
}

torch::Tensor GeluForward(const torch::Tensor& _x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);

    int numElements = _x.numel();
    // std::cout << m <<" "<< n << std::endl;

    torch::Tensor x = _x.contiguous();
    float* x_ptr = (float*)x.data_ptr();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::empty_like(x, options);
    float* out_ptr = (float*)out.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    GeluForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr, out_ptr, numElements);

    #ifdef DEBUG
    std::cout << "input: " << std::endl << x << std::endl;
    std::cout << "output: " << std::endl << out << std::endl;
    #endif

    return out;
}

/**
 * @brief gelu backward kernel
 * @details 
 * $$
 * \mathrm{GELU}(x) = x\cdot\frac{1}{2}(1+\mathrm{erf}(x/\sqrt2))
 * $$
 * @note 
 * https://alaaalatif.github.io/2019-04-11-gelu/
**/
__global__ void GeluBackwardKernel(
    const float *x, 
    const float *grad, 
    float *out, 
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        float cdf =  (0.5) * ((1) + erf_kernel(x[i] / (1.41421356)));
        // float pdf = exp_kernel((-0.5)*x[i]*x[i]) / ((1.41421356)*(1.7724538509055));
        float tmp = float(((-0.5)*x[i]*x[i]));
        float pdf = (expf(tmp))/((1.41421356)*(1.7724538509055));
        out[i] = grad[i] * (cdf +  x[i]*pdf);
    }
}

torch::Tensor GeluBackward(const torch::Tensor& _grad, const torch::Tensor& _x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);
    check_tensor_on_cuda(_grad, "grad", __func__);

    int numElements = _x.numel();
    // std::cout << m <<" "<< n << std::endl;

    torch::Tensor x = _x.contiguous();
    float* x_ptr = (float*)x.data_ptr();
    torch::Tensor grad = _grad.contiguous();
    float* grad_ptr = (float*)grad.data_ptr();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::empty_like(x, options);
    float* out_ptr = (float*)out.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    GeluBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr, grad_ptr, out_ptr, numElements);

    #ifdef DEBUG
    std::cout << "input: " << std::endl << x << std::endl;
    std::cout << "grad: " << std::endl << grad << std::endl;
    std::cout << "output: " << std::endl << out << std::endl;
    #endif

    return out;
}
#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <torch/extension.h>
// #include "utility.h"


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
__device__ __forceinline__ float Erf(float x) 
{
    constexpr float p = 0.47047f;
    constexpr float a1 = 0.3480242f;
    constexpr float a2 = -0.0958798f;
    constexpr float a3 = 0.7478556f;
    float abs_x = abs(x);
    float t = 1.0f / (1.0f + p * abs_x);

    float erf_x = (1.0f) - (a1*t + a2*t*t + a3*t*t*t)*expf(-1.0f*abs_x*abs_x);

    if(x>=(0.0f))    return (erf_x);
    else          return (-1.0f)*(erf_x);
}

/**
 * @brief gelu forward kernel
 * @details 
 * $$
 * \mathrm{GELU}(x) = x\cdot\frac{1}{2}(1+\mathrm{erf}(x/\sqrt2))
 * $$
 * @note 
**/
__global__ void GeluForwardKernel(float *x, float *out, int numElements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        out[i] = x[i] * (0.5f) * ((1.0f) + Erf(x[i] / (1.41421356f)));
    }
}

torch::Tensor GeluForward(const torch::Tensor& _x)
{
    //Check argument's tensors are on cuda.
    //check_tensor_on_cuda(_x, "x", __func__);

    int numElements = _x.numel();

    torch::Tensor x = _x.contiguous();
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor out = torch::empty_like(x, options);

    float* x_ptr = (float*)x.data_ptr();
    float* out_ptr = (float*)out.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    GeluForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr, out_ptr, numElements);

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
        float cdf =  (0.5f) * ((1.0f) + Erf(x[i] / (1.41421356f)));
        // float pdf = exp_kernel((-0.5)*x[i]*x[i]) / ((1.41421356)*(1.7724538509055));
        float tmp = float(((-0.5f)*x[i]*x[i]));
        float pdf = (expf(tmp))/((1.41421356f)*(1.7724538509055f));
        out[i] = grad[i] * (cdf +  x[i]*pdf);
    }
}

torch::Tensor GeluBackward(const torch::Tensor& _grad, const torch::Tensor& _x)
{
    //Check argument's tensors are on cuda.
    //check_tensor_on_cuda(_x, "x", __func__);
    //check_tensor_on_cuda(_grad, "grad", __func__);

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

    return out;
}
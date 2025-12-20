#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "fp32_math.h"
#include "utility.h"


__global__ void SumRowwiseKernel(
    const float *a,
    float *out,
    int numRows,
    int numColumns
)
{
    int row = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < numRows) {
        float sum = (0);
        for (int col=0;col<numColumns;++col)  sum += a[row*numColumns+col];
        out[row]=sum;
    }
}

torch::Tensor SumRowwise(const torch::Tensor &_A)
{
    int m = _A.size(0);
    int n = _A.size(1);

    check_tensor_on_cuda(_A, "A", __func__);

    torch::Tensor A = _A.contiguous();
    float* A_ptr = (float*)A.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor output = torch::zeros({m}, options);
    float* out_ptr = (float*)output.data_ptr();

    // Launch kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (m + threadsPerBlock - 1) / threadsPerBlock;
    SumRowwiseKernel<<<blocksPerGrid, threadsPerBlock>>>(A_ptr,out_ptr,m,n);

    return output;
}


__global__ void SumColumnwiseKernel(
    const float *a,
    float *out,
    int numRows,
    int numColumns
)
{
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    if (col < numColumns) {
        float sum = float(0);
        for (int row=0;row<numRows;++row){
            sum += a[row*numColumns+col];
        }
        out[col]=sum;
    }
}


torch::Tensor SumColumnwise(const torch::Tensor &_A)
{
    int m = _A.size(0);
    int n = _A.size(1);

    torch::Tensor A = _A.contiguous();
    float* A_ptr = (float*)A.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor output = torch::zeros({n}, options);
    float* out_ptr = (float*)output.data_ptr();

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    SumColumnwiseKernel<<<blocksPerGrid, threadsPerBlock>>>(A_ptr,out_ptr,m,n);

    return output;
}

__global__ void SumForwardKernel(
    float* x,
    float *out,
    int numElements,
    int numColumns
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < numElements && i%numColumns==0){
        float tmp=0;
        for(int k=0;k<numColumns;k++){
            tmp = (k==0)? float(x[i+k]): tmp+float(x[i+k]);
        }
        atomicAdd(&out[0],tmp);
    }
}

torch::Tensor SumForward(torch::Tensor &_x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);

    int m = _x.size(0);
    int n = _x.size(1);
    int numElements = _x.numel();

    torch::Tensor x = _x.contiguous();

    float* x_ptr = (float*)x.data_ptr();

    torch::Tensor out = torch::zeros({1});
    out = out.contiguous();
    out = out.to(torch::kCUDA);
    out = out.to(torch::kFloat32);
    float* out_ptr = (float*)out.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SumForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,out_ptr,numElements,n);

    return out;
}

__global__ void SumBackwardKernel(
    float* dx,
    float *dout,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < numElements){
        dx[i] = dout[0];
    }
}

torch::Tensor SumBackward(torch::Tensor &_dout, torch::Tensor &_x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_dout, "dout", __func__);

    torch::Tensor dout = _dout.contiguous();
    float* dout_ptr = (float*)dout.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor dx = torch::zeros_like(_x, options);
    float* dx_ptr = (float*)dx.data_ptr();

    int numElements = dx.numel();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SumBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(dx_ptr,dout_ptr,numElements);

    return dx;
}

__global__ void SumBatchwiseKernel(
    float* x,
    float *out,
    int numRows,
    int numColumns,
    int numBatch
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < numColumns * numRows * numBatch && i/(numRows*numColumns)==0){
        for(int k=0;k<numBatch;k++){
            out[i] += x[i+k*numColumns*numRows];
        }
    }
}


torch::Tensor SumBatchwise(const torch::Tensor &_x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);

    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();

    torch::Tensor x = _x.contiguous();
    float* x_ptr = (float*)x.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({m,n}, options);
    float* out_ptr = (float*)out.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    float batch_size = numElements/(m*n);
    SumBatchwiseKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,out_ptr,m,n,batch_size);

    return out;
}

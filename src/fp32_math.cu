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

    //TODO: if _A is not eaual to AType, return.
    check_tensor_on_cuda(_A, "A", __func__);

    torch::Tensor A = _A.contiguous();
    float* A_ptr = (float*)A.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor output = torch::zeros({m}, options);
    float* out_ptr = (float*)output.data_ptr();

    #ifdef DEBUG
        std::cout << "A: " << std::endl << A << std::endl;
    #endif

    // Invoke kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (m + threadsPerBlock - 1) / threadsPerBlock;
    SumRowwiseKernel<<<blocksPerGrid, threadsPerBlock>>>(A_ptr,out_ptr,m,n);

    #ifdef DEBUG
        std::cout << "output: " << std::endl << output << std::endl;
    #endif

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
            #ifdef DEBUG
            printf("col=%d,row*numColumns+col=%d, a[row*numColumns+col]=%f\n",col,row*numColumns+col, float(a[row*numColumns+col]));
            #endif
        }
        out[col]=sum;

        #ifdef DEBUG
        printf("col= %d, out[col]: %f\n", col,  float(out[col]));
        #endif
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

    #ifdef INFO
        std::cout << "A: " << std::endl << A << std::endl;
    #endif

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    SumColumnwiseKernel<<<blocksPerGrid, threadsPerBlock>>>(A_ptr,out_ptr,m,n);

    #ifdef INFO
        std::cout << "output: " << std::endl << output << std::endl;
    #endif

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

            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, sum:%f, x[i+k]:%f\n",i,i+k,i/numColumns, tmp, float(x[i+k]));
            #endif
            tmp = (k==0)? float(x[i+k]): tmp+float(x[i+k]);
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, sum:%f, x[i+k]:%f\n",i,i+k,i/numColumns, tmp, float(x[i+k]));
            #endif
        }
        atomicAdd(&out[0],tmp);
    }
}

torch::Tensor SumForward(torch::Tensor &_x)
{
    //TODO: check dtype

    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);

    // Allocate the host input vector A, B, and C
    int m = _x.size(0);
    int n = _x.size(1);
    int numElements = _x.numel();
    //std::cout << m <<" "<< n << std::endl;

    torch::Tensor x = _x.contiguous();

    float* x_ptr = (float*)x.data_ptr();

    torch::Tensor out = torch::zeros({1});
    out = out.contiguous();
    out = out.to(torch::kCUDA);
    out = out.to(torch::kFloat32);
    float* out_ptr = (float*)out.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SumForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,out_ptr,numElements,n);

    #ifdef DEBUG
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "out: " << out << std::endl;
    #endif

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

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SumBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(dx_ptr,dout_ptr,numElements);

    #ifdef DEBUG
        std::cout << "dx: " << std::endl << dx << std::endl;
        std::cout << "dout: " << dout << std::endl;
    #endif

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
            #ifdef DEBUG
                printf("i:%d, i+k:%d, out[i]:%f, x[i+k]:%f\n",i,i+k*numColumns*numRows,float(out[i]), float(x[i+k*numColumns*numRows]));
            #endif
            out[i] += x[i+k*numColumns*numRows];
            #ifdef DEBUG
                printf("i:%d, i+k:%d, out[i]:%f, x[i+k]:%f\n",i,i+k*numColumns*numRows,float(out[i]), float(x[i+k*numColumns*numRows]));
            #endif
        }
    }
}


torch::Tensor SumBatchwise(const torch::Tensor &_x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);

    // Allocate the host input vector A, B, and C
    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();
    //std::cout << m <<" "<< n << std::endl;

    torch::Tensor x = _x.contiguous();
    float* x_ptr = (float*)x.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor out = torch::zeros({m,n}, options);
    float* out_ptr = (float*)out.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    float batch_size = numElements/(m*n);
    SumBatchwiseKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,out_ptr,m,n,batch_size);

    #ifdef DEBUG
        std::cout << "batch_size:" << batch_size << std::endl;
        std::cout << "m:" << m << std::endl;
        std::cout << "n:" << n << std::endl;
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "out: " <<  std::endl << out << std::endl;
    #endif

    return out;
}

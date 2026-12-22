#include <iostream>
#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <curand_kernel.h>
#include "nn.h"
#include "matmul.h"
#include "utility.h"
#include "add.h"

__global__ void MseLossForwardKernel(
    const float *x, 
    const float *t, 
    float *loss,
    int numRows,
    int numColumns,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < numElements && i%numColumns==0){
        float tmp = 0;
        for(int k=0;k<numElements/numRows;k++){
            float diff = float(t[i+k]) - float(x[i+k]);
            tmp = (k==0) ? diff*diff/numElements : tmp+diff*diff/numElements;
        }
        atomicAdd(&loss[0],tmp);

    }
}


torch::Tensor MseLossForward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_input, "input", __func__);
    check_tensor_on_cuda(_target, "target", __func__);

    int m = _input.size(-2);
    int n = _input.size(-1);
    int numElements = _input.numel();

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();

    float* input_ptr = (float*)input.data_ptr();
    float* target_ptr = (float*)target.data_ptr();

    torch::Tensor loss = torch::zeros({1});
    loss = loss.contiguous();
    loss = loss.to(torch::kCUDA);
    loss = loss.to(torch::kFloat32);
    float* loss_ptr = (float*)loss.data_ptr();

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements+ threadsPerBlock - 1) / threadsPerBlock;
    MseLossForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        input_ptr,
        target_ptr,
        loss_ptr,
        m,
        n,
        numElements
    );


    return loss;
}


__global__ void MseLossBackwardKernel(
    const float *input, 
    const float *target, 
    const float *grad_output,
    float *grad_input,
    float *grad_target,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements){
        grad_input[i] = (2)*(input[i]-target[i])*grad_output[0]/(numElements);
        grad_target[i] = (-2)*(input[i]-target[i])*grad_output[0]/(numElements);
    }
}


std::tuple<torch::Tensor, torch::Tensor>
MseLossBackward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target,
    const torch::Tensor &_grad_output
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_input, "input", __func__);
    check_tensor_on_cuda(_target, "target", __func__);
    check_tensor_on_cuda(_grad_output, "grad_output", __func__);

    int numElements = _input.numel();
    // std::cout << m <<" "<< n << std::endl;

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();
    torch::Tensor grad_output = _grad_output.contiguous();

    float* input_ptr = (float*)input.data_ptr();
    float* target_ptr = (float*)target.data_ptr();
    float* grad_output_ptr = (float*)grad_output.data_ptr();

    torch::Dtype dtype;
    dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor grad_input = torch::zeros_like(input, options);
    torch::Tensor grad_target = torch::zeros_like(input, options);

    float* grad_input_ptr = (float*)grad_input.data_ptr();
    float* grad_target_ptr = (float*)grad_target.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    // printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock);

    MseLossBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        input_ptr,
        target_ptr,
        grad_output_ptr,
        grad_input_ptr,
        grad_target_ptr,
        numElements
    );

    return std::tuple<torch::Tensor, torch::Tensor>{grad_input, grad_target};
}

__global__ void CrossEntropyLossForwardKernel(
    float *x, 
    int * target_idx, 
    float *loss, 
    int numRows,
    int numColumns,
    int numElements,
    int ignore_index,
    float *ignore_cnt
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    
    if(idx < numRows*blockDim.x){
        __shared__ float smem[32];
        float val = 0.0f;

        int warpId = threadIdx.x/32;
        int laneId = threadIdx.x%32;
        /////// exp(x - max_val) ///////
        // reduction 1 
        for(int k=0;k<numRows;k+=gridDim.x){
            // each block deals with each Row
            float max_val = -INFINITY;
            // all reduce ignore_cnt
            for(int i=threadIdx.x;i<numColumns;i+=blockDim.x){
                max_val = fmaxf(max_val, x[numColumns*blockIdx.x+i+k*numColumns]);
            }

            //warp level reduction in each block
            #pragma unroll
            for(int i=16;i>0;i/=2){
                val =__shfl_down_sync(0xffffffff,max_val,i);
                max_val = fmaxf(max_val,val);
            }

            // initialization smem
            if (threadIdx.x < 32) {
                smem[threadIdx.x] = -INFINITY;
            }
            __syncthreads();

            // copoy each warp's lane0 parameter to smem
            if(laneId == 0){
                smem[warpId] = max_val;
            }
            __syncthreads();

            // each block reduce add buf
            if(warpId == 0){
                max_val = smem[laneId];
                #pragma unroll
                for(int i=16;i>0;i/=2){
                    val = __shfl_down_sync(0xffffffff,max_val,i);
                    max_val = fmaxf(max_val,val);
                }
                smem[laneId] = max_val;   // smem[0] is all reduce in block
                // printf("idx:%d, laneId:%d -> smem[%d]:%f\n",idx,laneId,laneId,smem[laneId]);
                if (threadIdx.x == 0 && target_idx[blockIdx.x+k]==ignore_index) {
                    // add 1 to ignore_cnt
                    atomicAdd(&ignore_cnt[0], 1);
                }
            }
            __syncthreads();

            if(threadIdx.x < numColumns){
                // avoid zero division
                for(int col=threadIdx.x;col<numColumns;col+=blockDim.x){
                    int tidx = numColumns*blockIdx.x+col+k*numColumns;
                    max_val = smem[0];
                    x[tidx] = expf(x[tidx] - max_val);
                    // printf("idx:%d, tidx:%d, x[tidx]:%f, smem_buf[0]:%f ->  grad_input[tidx]:%f\n",idx,tidx,x[tidx],smem_buf[0],grad_input[tidx]);
                }
            }
            __syncthreads();
        }
        ///////for i in range(batch_size):
        ///////      probabilities[i] = log_probs[i, targets[i]]
        ///////loss = -probabilities.mean()

        // reduction 2 
        for(int k=0;k<numRows;k+=gridDim.x){
            // each block deals with each Row
            val = 0.0f;
            // all reduce ignore_cnt
            for(int i=threadIdx.x;i<numColumns;i+=blockDim.x){
                val += x[numColumns*blockIdx.x+i+k*numColumns];
            }

            // warp level reduction in each block
            #pragma unroll
            for(int i=16;i>0;i/=2){
                val += __shfl_down_sync(0xffffffff,val,i);
            }

            // initialization smem by 0
            if (threadIdx.x < 32) {
                smem[threadIdx.x] = 0;
            }
            __syncthreads();

            // copoy each warp's lane0 parameter to smem
            if(laneId == 0){
                smem[warpId] = val;
            }
            __syncthreads();

            // each block reduction add val
            if(warpId == 0){
                val = smem[laneId];
                #pragma unroll
                for(int i=16;i>0;i/=2){
                    val += __shfl_down_sync(0xffffffff,val,i);
                }
                smem[laneId] = val;   // smem[0] is all reduce in block
                // printf("idx:%d, laneId:%d -> smem[%d]:%f\n",idx,laneId,laneId,smem[laneId]);
            }
            __syncthreads();

            // if(threadIdx.x < numColumns){
            if(threadIdx.x == 0 && target_idx[blockIdx.x+k]!=ignore_index){
                // avoid zero division
                // for(int col=threadIdx.x;col<numColumns;col+=blockDim.x){
                    int tidx = numColumns*blockIdx.x+k*numColumns;
                    val = smem[0];
                    val = -1.0f*logf(x[tidx+target_idx[blockIdx.x+k]] / (val+1.0e-8f)) / (numElements/numColumns-ignore_cnt[0]+1.0e-8f);
                    // val *= (target_idx[blockIdx.x+k]==ignore_index)? 0.0f : 1.0f;
                    atomicAdd(&loss[0],val);    //TODO: fix here 
                    // printf("idx:%d, tidx:%d, x[tidx]:%f, smem_buf[0]:%f ->  grad_input[tidx]:%f\n",idx,tidx,x[tidx],smem_buf[0],grad_input[tidx]);
                // }
            }
            __syncthreads();
        }
    }
}

torch::Tensor CrossEntropyLossForward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target,
    const int ignore_index
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_input, "input", __func__);
    check_tensor_on_cuda(_target, "target", __func__);

    int m = _input.size(-2);
    int n = _input.size(-1);

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();

    float* input_ptr = (float*)input.data_ptr();
    int* target_ptr = (int*)target.data_ptr();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor loss = torch::zeros({1},options);
    loss = loss.contiguous();
    float* loss_ptr = (float*)loss.data_ptr();

    torch::Tensor ignore_cnt = torch::zeros({1},options);
    ignore_cnt = ignore_cnt.contiguous();
    float* ignore_cnt_ptr = (float*)ignore_cnt.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = 4096;
    //int blocksPerGrid = (input.numel() + threadsPerBlock - 1) / threadsPerBlock;
    CrossEntropyLossForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
                                                                    input_ptr,
                                                                    target_ptr,
                                                                    loss_ptr,
                                                                    m,
                                                                    n,
                                                                    input.numel(),
                                                                    ignore_index,
                                                                    ignore_cnt_ptr
                                                                    );

    return loss;
}

/**
 * @brief cross_entropy function (kernel)
 * @details 
 * @param x: input
 * @return void
 * @note 
**/
__global__ void CrossEntropyLossBackwardKernel(
    float *x, 
    int * target_idx, 
    float *grad_input, 
    int numRows,
    int numColumns,
    int numElements,
    int ignore_index,
    float *ignore_cnt
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
 
    /*** softmax function ***/
    // X has been already changed to exp(X) in cross_entropy_loss_forward_kernel, 
    // so exp(X) is unneccesary. 
    // && threadIdx.x < numColumns
    if(idx < numRows*blockDim.x){

        int warpId = threadIdx.x/32;
        int laneId = threadIdx.x%32;
        // reduction 1: count ignore_cnt
        for(int k=0;k<numRows;k+=gridDim.x){
            // each block reduce add buf
            if(warpId == 0){
                // printf("idx:%d, laneId:%d -> smem[%d]:%f\n",idx,laneId,laneId,smem[laneId]);
                if (threadIdx.x == 0 && target_idx[blockIdx.x+k]==ignore_index) {
                    // add 1 to ignore_cnt
                    atomicAdd(&ignore_cnt[0], 1);
                }
            }
            __syncthreads();
        }

        for(int k=0;k*gridDim.x<numRows;k++){
            // each block deals with each Row
            float buf = 0.0f;
            // all reduce ignore_cnt
            for(int i=threadIdx.x;i<numColumns;i+=blockDim.x){
                buf += x[numColumns*blockIdx.x+i+k*numColumns*gridDim.x];
            }

            //warp level reduction in each block
            #pragma unroll
            for(int i=16;i>0;i/=2){
                buf+=__shfl_down_sync(0xffffffff,buf,i);
            }

            __shared__ float smem_buf[32];//,smem_ignore_cnt[32];
            // 0 clear
            if (threadIdx.x < 32) {
                smem_buf[threadIdx.x] = 0.0f;
            }
            __syncthreads();

            // copoy each warp's lane0 parameter to smem
            if(laneId == 0){
                smem_buf[warpId] = buf;
            }
            __syncthreads();


            // each block reduce add buf
            if(warpId == 0){
                buf = smem_buf[laneId];
                #pragma unroll
                for(int i=16;i>0;i/=2){
                    buf+=__shfl_down_sync(0xffffffff,buf,i);
                }
                smem_buf[laneId]=buf;   // smem_buf[0] is all reduce in block
                // printf("idx:%d, laneId:%d -> smem_buf[%d]:%f\n",idx,laneId,laneId,smem_buf[laneId]);
            }
            __syncthreads();

            if(threadIdx.x < numColumns){
                // avoid zero division
                //softmax(x) when target_idx is 0
                //softmax(x)-1 when target_idx is 1 
                for(int col=threadIdx.x;col<numColumns;col+=blockDim.x){
                    int tidx = numColumns*blockIdx.x+col+k*gridDim.x*numColumns;
                    float grad = (x[tidx])/(smem_buf[0]+1.0e-8f);
                    grad -= (col==target_idx[blockIdx.x+k*gridDim.x])? 1.0f: 0.0f;
                    // printf("idx:%d, tidx:%d, x[tidx]:%f, smem_buf[0]:%f ->  grad_input[tidx]:%f\n",idx,tidx,x[tidx],smem_buf[0],grad_input[tidx]);

                    int denominator = numRows-(int)ignore_cnt[0];
                    grad /= (denominator==0)? 1.0f: denominator;
                    grad *= (target_idx[blockIdx.x+k*gridDim.x]==ignore_index)? 0.0f: 1.0f;
                    grad_input[tidx] = grad;
                    // printf("idx:%d, numRows:%d, ignore_cnt:%d, denominator:%d ->  grad_input[tidx]:%f\n",idx,numRows,ignore_cnt,denominator,grad_input[tidx]);
                }
            }
            __syncthreads();
        }
    }
}


torch::Tensor CrossEntropyLossBackward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target,
    const int ignore_index
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_input, "input", __func__);
    check_tensor_on_cuda(_target, "target", __func__);

    int m = _input.size(-2);
    int n = _input.size(-1);

    // std::cout << "m: " << m << "n: "<< n << "numElememts:" << _input.numel() << std::endl;

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();
    // if(!torch::all(torch::logical_not(torch::isnan(input))).item().toBool() ) std::cout << "Assert input(before crossentropy backward): " << std::endl;
    // if(!torch::all(torch::logical_not(torch::isnan(target))).item().toBool() ) std::cout << "Assert target(before crossentropy backward): " << std::endl;
    // if(!torch::all(torch::logical_not(torch::isinf(input))).item().toBool())  std::cout << "Assert target(before crossentropy backward): Contains Inf" << std::endl;
    
    float* input_ptr = (float*)input.data_ptr();
    int* target_ptr = (int*)target.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    // all elements are overwritten by the kernel, so zero initialization is unnecessary
    torch::Tensor grad_input = torch::empty_like(input, options);

    float* grad_input_ptr = (float*)grad_input.data_ptr();

    torch::Tensor ignore_cnt = torch::zeros({1},options);
    ignore_cnt = ignore_cnt.contiguous();
    float* ignore_cnt_ptr = (float*)ignore_cnt.data_ptr();
    // std::cout << "ignore_cnt:" << ignore_cnt <<std::endl;
    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = 4096;
    // int blocksPerGrid = (input.numel()+ threadsPerBlock - 1) / threadsPerBlock;

    // std::cout << "cross_entropy x:" << std::endl << input << std::endl;
    // std::cout << "cross_entropy target:" << std::endl << target << std::endl;

    // printf("numColumns:%d\n",n);
    CrossEntropyLossBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        input_ptr,
        target_ptr,
        grad_input_ptr,
        m,
        n,
        input.numel(),
        ignore_index,
        ignore_cnt_ptr 
    );

    // if(!torch::all(torch::logical_not(torch::isnan(grad_input))).item().toBool() ) std::cout << "Assert nan grad_input(after crossentropy backward): " << std::endl;
    // if(!torch::all(torch::logical_not(torch::isinf(grad_input))).item().toBool() ) std::cout << "Assert inf grad_input(after crossentropy backward): " << std::endl;

    // std::cout << "cross_entropy dx:" << std::endl << grad_input << std::endl;
    return grad_input;
}

__global__ void DropoutForwardKernel(
	float* x,
	float* mask,
	int numElements,
	float dropout_ratio,
	bool train,
    uint32_t seed,
    uint64_t offset
)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
	
	if(train && i < numElements){
        // implement for train

        curandStatePhilox4_32_10_t state;
        curand_init(seed, i, offset, &state);

		// create random data
		float random = curand_uniform(&state);

		mask[i] = (random>dropout_ratio)?(1.0f):(0.0f); 
		x[i] = (dropout_ratio!=1) ? (x[i] * mask[i] / (1.0f - dropout_ratio)) : 0;
	}	

}


torch::Tensor DropoutForward(
    torch::Tensor &_x, 
    torch::Tensor &_mask,
    float dropout_ratio,
    bool train,
    uint32_t seed,
    uint64_t offset
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);
    check_tensor_on_cuda(_mask, "mask", __func__);

    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();

    torch::Tensor x = _x.contiguous();
    torch::Tensor mask = _mask.contiguous();

    float* x_ptr = (float*)x.data_ptr();
    float* mask_ptr = (float*)mask.data_ptr();

    //curandState *state;
    //cudaMalloc((void **)&state, numElements*sizeof(curandState));

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements+ threadsPerBlock - 1) / threadsPerBlock;
    //SetupRandomKernel<<<blocksPerGrid, threadsPerBlock>>>(state,seed,offset);
    DropoutForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,mask_ptr,numElements,dropout_ratio,train,seed,offset);

    //cudaFree(state);

    return x;
}

__global__ void DropoutBackwardKernel
(
	float* dout,
	float* mask, // same as the return of forward 
    float dropout_ratio,
	int numElements
)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;

	if(i < numElements){
		dout[i] = dout[i]*mask[i] / ((1.0f) - (dropout_ratio));
	}
	
}

torch::Tensor DropoutBackward(
    torch::Tensor &_dout, 
    torch::Tensor &_mask,
    float dropout_ratio
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_dout, "dout", __func__);
    check_tensor_on_cuda(_mask, "mask", __func__);

    int m = _dout.size(-2);
    int n = _dout.size(-1);
    int numElements = _dout.numel();

    torch::Tensor dout = _dout.contiguous();
    torch::Tensor mask = _mask.contiguous();

    float* dout_ptr = (float*)dout.data_ptr();
    float* mask_ptr = (float*)mask.data_ptr();

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements+ threadsPerBlock - 1) / threadsPerBlock;
    DropoutBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(dout_ptr,
                                                mask_ptr,
                                                dropout_ratio,
                                                numElements);


    return dout;
}

__global__ void DytForwardKernel(
    float *x, 
    float *out, 
    float *alpha, 
    float *weight, 
    float *bias, 
    int numRows,
    int numColumns,
    int numElements
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    //https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html
    if(i < numElements){
        // x = torch.tanh(self.alpha * x)
        out[i] = tanhf(x[i]*alpha[0]);

        // return x*self.weight + self.bias
        int column = i%numColumns;
        out[i] = out[i]*weight[column]+bias[column];
    }
}

torch::Tensor DytForward(
    torch::Tensor &_x, 
    torch::Tensor &_alpha,
    torch::Tensor &_weight,
    torch::Tensor &_bias
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);
    check_tensor_on_cuda(_alpha, "alpha", __func__);
    check_tensor_on_cuda(_weight, "weight", __func__);
    check_tensor_on_cuda(_bias, "bias", __func__);

    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();

    torch::Tensor x = _x.contiguous();
    torch::Tensor alpha = _alpha.contiguous();
    torch::Tensor weight = _weight.contiguous();
    torch::Tensor bias = _bias.contiguous();

    float* x_ptr = (float*)x.data_ptr();
    float* alpha_ptr = (float*)alpha.data_ptr();
    float* weight_ptr = (float*)weight.data_ptr();
    float* bias_ptr = (float*)bias.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor out = torch::empty_like(x, options);
    float* out_ptr = (float*)out.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    DytForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,out_ptr,alpha_ptr,weight_ptr,bias_ptr,m,n,numElements);

    return out;
}

__global__ void DytBackwardKernel(
    float *x, 
    float *alpha,
    float *gamma,
    float *grad_y, 
    float *grad_x, 
    float *grad_alpha, 
    float *grad_gamma, 
    float *grad_beta, 
    int numRows,
    int numColumns,
    int numElements
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    //https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html

    float grad_alpha_sum = 0.0f, grad_beta_sum = 0.0f, grad_gamma_sum = 0.0f;

    if(idx < numColumns*blockDim.x){
        // int warpsPerBlock = blockDim.x / 32;

        for(int k=0;k*(numElements/numColumns)*gridDim.x<numElements;k++){
            // block strid loop for numRows >  blockIdx.x 
            grad_alpha_sum=0;
            grad_beta_sum=0;
            grad_gamma_sum=0;

            for(int i=threadIdx.x;i<(numElements/numColumns);i+=blockDim.x){
                int sidx = k*gridDim.x+blockIdx.x+i*numColumns;
                float tanh_ax = tanhf(alpha[0]*x[sidx]);
                grad_beta_sum += grad_y[sidx];
                grad_gamma_sum += grad_y[sidx]*tanh_ax;

                // float tanh_ax = tanhf(alpha[0]*x[i]);
                float g_r = grad_y[sidx]*gamma[k*gridDim.x+blockIdx.x];  //tidx
                grad_alpha_sum += x[sidx]*((1.0f)-tanh_ax*tanh_ax)*g_r;
                grad_x[sidx] = alpha[0]*((1.0f)-tanh_ax*tanh_ax)*g_r;
                // printf("idx:%d, i:%d, sidx:%d \n",idx,i,sidx);
                // printf("idx:%d, i:%d, sidx:%d, grad_y[sidx]:%f -> grad_beta_sum:%f\n",idx,i,sidx,grad_y[sidx],grad_beta_sum);
                // printf("idx:%d, i:%d, sidx:%d, grad_y[sidx]*tanh_ax:%f -> grad_gamma_sum:%f\n",idx,i,sidx,grad_y[sidx]*tanh_ax,grad_gamma_sum);
            }

            // shufl down each warp (loop unroll) 
            #pragma unroll
            for (int i=16;i>0;i/=2){
                grad_alpha_sum += __shfl_down_sync(0xffffffff, grad_alpha_sum, i);
                grad_beta_sum += __shfl_down_sync(0xffffffff, grad_beta_sum, i);
                grad_gamma_sum += __shfl_down_sync(0xffffffff, grad_gamma_sum, i);
            }

            // smem[] is individually built each block.
            // For example, block0' s smem is difference from block1's smem.
            __shared__ float smem_alpha[32],smem_beta[32],smem_gamma[32];
            int laneID = threadIdx.x % 32;
            int warpID = threadIdx.x / 32;

            // 0 clear
            if (threadIdx.x < 32) {
                smem_alpha[threadIdx.x] = 0.0f;
                smem_beta[threadIdx.x] = 0.0f;
                smem_gamma[threadIdx.x] = 0.0f;
            }
            __syncthreads();

            // all lane0 of each warp copies local_sum to smem
            // In this case, thread size per block is less than 1024(32*32).
            // Because warp size is 32, and each warp's lane 0 write difference area of smem.
            // The area size max is 32, so thread size per block max is 32*32.
            if (laneID == 0){
                smem_alpha[warpID] = grad_alpha_sum;
                smem_beta[warpID] = grad_beta_sum;
                smem_gamma[warpID] = grad_gamma_sum;
            }
            // sync all threads in one blocks
            __syncthreads();

            // shufl down each block
            // Currently, the warp sum of each block is in smem. So, add these to gpu_sum.
            // if (threadIdx.x < warpsPerBlock) {
            if(warpID == 0){
                grad_alpha_sum = smem_alpha[threadIdx.x];
                grad_beta_sum = smem_beta[threadIdx.x];
                grad_gamma_sum = smem_gamma[threadIdx.x];

                #pragma unroll
                for (int i=16;i>0;i/=2){
                    grad_alpha_sum += __shfl_down_sync(0xffffffff, grad_alpha_sum, i);
                    grad_beta_sum += __shfl_down_sync(0xffffffff, grad_beta_sum, i);
                    grad_gamma_sum += __shfl_down_sync(0xffffffff, grad_gamma_sum, i);
                }

                // // all thread 0 of each blocks add `local_sum` to gpu_sum
                if (threadIdx.x == 0) {
                    atomicAdd(&grad_alpha[0], grad_alpha_sum);
                    atomicAdd(&grad_beta[k*gridDim.x+blockIdx.x], grad_beta_sum);
                    atomicAdd(&grad_gamma[k*gridDim.x+blockIdx.x], grad_gamma_sum);
                    // printf("idx:%d, k*gridDim+blockIdx.x:%d,grad_beta_sum:%f -> grad_beta[k*gridDim+blockIdx.x]:%f\n",idx,k*gridDim.x+blockIdx.x,grad_beta_sum,grad_beta[k*gridDim.x+blockIdx.x]);
                    // printf("idx:%d, k*gridDim+blockIdx.x:%d,grad_gamma_sum:%f -> grad_gamma[k*gridDim+blockIdx.x]:%f\n",idx,k*gridDim.x+blockIdx.x,grad_gamma_sum,grad_gamma[k*gridDim.x+blockIdx.x]);

                }
            }
            __syncthreads();

        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
DytBackward(
    torch::Tensor &_x, 
    torch::Tensor &_alpha,
    torch::Tensor &_gamma,
    torch::Tensor &_grad_out
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);
    check_tensor_on_cuda(_alpha, "alpha", __func__);
    check_tensor_on_cuda(_gamma, "weight", __func__);
    check_tensor_on_cuda(_grad_out, "grad_out", __func__);

    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();

    torch::Tensor x = _x.contiguous();
    torch::Tensor alpha = _alpha.contiguous();
    torch::Tensor gamma = _gamma.contiguous();
    torch::Tensor grad_out = _grad_out.contiguous();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor grad_x = torch::zeros_like(x, options);
    torch::Tensor grad_gamma = torch::zeros({n}, options);
    torch::Tensor grad_beta = torch::zeros({n}, options);

    auto options_alpha = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor grad_alpha = torch::zeros({1}, options_alpha);

    float* x_ptr = (float*)x.data_ptr();
    float* alpha_ptr = (float*)alpha.data_ptr();
    float* gamma_ptr = (float*)gamma.data_ptr();
    float* grad_out_ptr = (float*)grad_out.data_ptr();
    float* grad_x_ptr = (float*)grad_x.data_ptr();
    float* grad_alpha_ptr = (float*)grad_alpha.data_ptr();
    float* grad_gamma_ptr = (float*)grad_gamma.data_ptr();
    float* grad_beta_ptr = (float*)grad_beta.data_ptr();

    // Launch CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = 4096;
    // int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    // printf("numColumns:%d\n",n);
    // std::cout << "grad_out" << std::endl << grad_out << std::endl;
    // std::cout << "[DytBackward size] numColumns:" << n << ", numRows: "<< m << ", numElements/numColumns:" << numElements/n << std::endl;
    DytBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        x_ptr,
        alpha_ptr,
        gamma_ptr,
        grad_out_ptr,
        grad_x_ptr,
        grad_alpha_ptr,
        grad_gamma_ptr,
        grad_beta_ptr,
        m,
        n,
        numElements
    );

    return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>{
        grad_x, 
        grad_alpha,
        grad_gamma,
        grad_beta
    };
}


__global__ void SoftmaxForwardKernel(
    float *x,
    int numColumns,
    int numElements
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int numRows = numElements/numColumns;

    if(idx < numRows*blockDim.x){
        __shared__ float smem[32];
        float val = 0.0f;

        int warpId = threadIdx.x/32;
        int laneId = threadIdx.x%32;
        /////// exp(x - max_val) ///////
        // reduction 1 
        for(int k=0;k*gridDim.x<numRows;k++){
            // each block deals with each Row
            float max_val = -INFINITY;
            // all reduce ignore_cnt
            for(int i=threadIdx.x;i<numColumns;i+=blockDim.x){
                max_val = fmaxf(max_val, x[numColumns*blockIdx.x+i+k*numColumns*gridDim.x]);
            }

            //warp level reduction in each block
            #pragma unroll
            for(int i=16;i>0;i/=2){
                val =__shfl_down_sync(0xffffffff,max_val,i);
                max_val = fmaxf(max_val,val);
            }

            // initialization smem
            if (threadIdx.x < 32) {
                smem[threadIdx.x] = -INFINITY;
            }
            __syncthreads();

            // copoy each warp's lane0 parameter to smem
            if(laneId == 0){
                smem[warpId] = max_val;
            }
            __syncthreads();

            // each block reduce add buf
            if(warpId == 0){
                max_val = smem[laneId];
                #pragma unroll
                for(int i=16;i>0;i/=2){
                    val = __shfl_down_sync(0xffffffff,max_val,i);
                    max_val = fmaxf(max_val,val);
                }
                smem[laneId] = max_val;   // smem[0] is all reduce in block
                // printf("idx:%d, laneId:%d -> smem[%d]:%f\n",idx,laneId,laneId,smem[laneId]);
            }
            __syncthreads();

            if(threadIdx.x < numColumns){
                // avoid zero division
                for(int col=threadIdx.x;col<numColumns;col+=blockDim.x){
                    int tidx = numColumns*blockIdx.x+col+k*gridDim.x*numColumns;
                    max_val = smem[0];
                    x[tidx] = expf(x[tidx] - max_val);
                    // printf("idx:%d, tidx:%d, x[tidx]:%f, smem_buf[0]:%f ->  grad_input[tidx]:%f\n",idx,tidx,x[tidx],smem_buf[0],grad_input[tidx]);
                }
            }
            __syncthreads();
        }
        ///////for i in range(batch_size):
        ///////      probabilities[i] = log_probs[i, targets[i]]
        ///////loss = -probabilities.mean()

        // reduction 2 
        for(int k=0;k*gridDim.x<numRows;k++){
            // each block deals with each Row
            val = 0.0f;
            // all reduce ignore_cnt
            for(int i=threadIdx.x;i<numColumns;i+=blockDim.x){
                val += x[numColumns*blockIdx.x+i+k*numColumns*gridDim.x];
            }

            // warp level reduction in each block
            #pragma unroll
            for(int i=16;i>0;i/=2){
                val += __shfl_down_sync(0xffffffff,val,i);
            }

            // initialization smem by 0
            if (threadIdx.x < 32) {
                smem[threadIdx.x] = 0;
            }
            __syncthreads();

            // copoy each warp's lane0 parameter to smem
            if(laneId == 0){
                smem[warpId] = val;
            }
            __syncthreads();

            // each block reduction add val
            if(warpId == 0){
                val = smem[laneId];
                #pragma unroll
                for(int i=16;i>0;i/=2){
                    val += __shfl_down_sync(0xffffffff,val,i);
                }
                smem[laneId] = val;   // smem[0] is all reduce in block
                // printf("idx:%d, laneId:%d -> smem[%d]:%f\n",idx,laneId,laneId,smem[laneId]);
            }
            __syncthreads();

            if(threadIdx.x < numColumns){
            // if(threadIdx.x == 0){
                // avoid zero division
                for(int col=threadIdx.x;col<numColumns;col+=blockDim.x){
                    int tidx = numColumns*blockIdx.x+col+k*gridDim.x*numColumns;
                    x[tidx] /= (smem[0]+1.0e-8f);
                    // printf("idx:%d, tidx:%d, x[tidx]:%f, smem_buf[0]:%f ->  grad_input[tidx]:%f\n",idx,tidx,x[tidx],smem_buf[0],grad_input[tidx]);
                }
            }
            __syncthreads();
        }
    }
}


torch::Tensor SoftmaxForward(torch::Tensor &x)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);

    int m = x.size(-2);
    int n = x.size(-1);

    x = x.contiguous();
    float *x_ptr = (float*)x.data_ptr();

    // Launch CUDA Kernel
    int numElements = x.numel();
    // TODO: deal with x.dim()>=5, and x.dim()<=1;
    int threadsPerBlock = 256;
    int blocksPerGrid = 4096;
    // int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SoftmaxForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,n,numElements);

    return x;
}

__global__ void SoftmaxBackwardKernel(
    float *dx, 
    float *out, 
    float *dout,
    int numColumns,
    int numElements
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    
    // log_probs = torch.log(torch.softmax(predictions, dim=1))
    if(idx < numElements){
        int batch = idx/numColumns;
        float sum = 0.0f;
        for(int k=0;k<numColumns;k++){
            sum += dout[batch*numColumns + k];
            // printf("idx:%d, batch:%d, k:%d, batch*numColumns+k:%d, dout[batch*numColumns + k]:%f -> sum:%f\n",
            //     idx,batch,k,batch*numColumns+k,dout[batch*numColumns + k],sum);
        }
        dx[idx] = dout[idx] - out[idx]*sum;

        // printf("idx:%d, dout[idx]:%f, out[idx]%f, sum:%f -> dx[idx]:%f\n",
        // idx,dout[idx],out[idx],sum,dx[idx]);
    }
}

torch::Tensor SoftmaxBackward(const torch::Tensor &_out, const torch::Tensor &_dout)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_out, "out", __func__);
    check_tensor_on_cuda(_dout, "dout", __func__);

    torch::Tensor out = _out.contiguous();
    torch::Tensor dout = _dout.contiguous();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor dx = torch::empty_like(out, options);

    // CAUTION!! 
    dout = Mul(dout, out);

    // Launch CUDA Kernel
    int numElements = out.numel();
    // TODO: deal with x.dim()>=5, and x.dim()<=1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    // std::cout << "out" << out << std::endl;
    SoftmaxBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>((float*)dx.data_ptr(),
                                                             (float*)out.data_ptr(),
                                                             (float*)dout.data_ptr(),
                                                             out.size(-1),
                                                             numElements);

    return dx;
}


/**
 * @brief Fused kernel of "x/divisor -> masked_fill(mask==0, -inf) -> softmax" (in-place)
 * @details One warp deals with one row. max and sum of the row are reduced by __shfl_xor_sync,
 *          so that all lanes of the warp get the reduced value.
 * @param mask: 2D tensor (numRows, numColumns) or nullptr. It is broadcasted to all batches.
**/
__global__ void SoftmaxScaledMaskedForwardKernel(
    float *x,
    const float *mask,
    float divisor,
    int numRows,
    int numColumns,
    int totalRows
)
{
    int row = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    int laneId = threadIdx.x % 32;
    if(row >= totalRows) return;

    float *x_row = x + (long long int)row * numColumns;
    const float *mask_row = (mask == nullptr) ? nullptr : mask + (long long int)(row % numRows) * numColumns;

    float max_val = -INFINITY;
    for(int col=laneId;col<numColumns;col+=32){
        float val = x_row[col] / divisor;
        if(mask_row != nullptr && mask_row[col] == 0.0f) val = -INFINITY;
        x_row[col] = val;
        max_val = fmaxf(max_val, val);
    }
    #pragma unroll
    for(int i=16;i>0;i/=2){
        max_val = fmaxf(max_val, __shfl_xor_sync(0xffffffff, max_val, i));
    }

    float sum = 0.0f;
    for(int col=laneId;col<numColumns;col+=32){
        float val = expf(x_row[col] - max_val);
        x_row[col] = val;
        sum += val;
    }
    #pragma unroll
    for(int i=16;i>0;i/=2){
        sum += __shfl_xor_sync(0xffffffff, sum, i);
    }

    for(int col=laneId;col<numColumns;col+=32){
        x_row[col] /= (sum + 1.0e-8f);
    }
}


torch::Tensor SoftmaxScaledMaskedForward(
    torch::Tensor &x,
    const std::optional<torch::Tensor>& mask_opt,
    float divisor
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);

    x = x.contiguous();
    torch::Tensor mask;
    if(mask_opt.has_value()) mask = mask_opt->contiguous();

    int m = x.size(-2);
    int n = x.size(-1);
    int totalRows = x.numel() / n;

    // one warp per row
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalRows + threadsPerBlock/32 - 1) / (threadsPerBlock/32);
    SoftmaxScaledMaskedForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        (float*)x.data_ptr(),
        mask.defined() ? (const float*)mask.data_ptr() : nullptr,
        divisor, m, n, totalRows
    );

    return x;
}


/**
 * @brief Fused kernel of "softmax backward -> masked_fill(mask==0, 0) -> /divisor"
 * @details dx = (out*dout - out*sum(out*dout)) / divisor. One warp deals with one row.
**/
__global__ void SoftmaxScaledMaskedBackwardKernel(
    float *dx,
    const float *out,
    const float *dout,
    const float *mask,
    float divisor,
    int numRows,
    int numColumns,
    int totalRows
)
{
    int row = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    int laneId = threadIdx.x % 32;
    if(row >= totalRows) return;

    long long int offset = (long long int)row * numColumns;
    const float *mask_row = (mask == nullptr) ? nullptr : mask + (long long int)(row % numRows) * numColumns;

    float sum = 0.0f;
    for(int col=laneId;col<numColumns;col+=32){
        sum += out[offset+col] * dout[offset+col];
    }
    #pragma unroll
    for(int i=16;i>0;i/=2){
        sum += __shfl_xor_sync(0xffffffff, sum, i);
    }

    for(int col=laneId;col<numColumns;col+=32){
        float o = out[offset+col];
        float val = (o * dout[offset+col] - o * sum) / divisor;
        if(mask_row != nullptr && mask_row[col] == 0.0f) val = 0.0f;
        dx[offset+col] = val;
    }
}


torch::Tensor SoftmaxScaledMaskedBackward(
    const torch::Tensor &_out,
    const torch::Tensor &_dout,
    const std::optional<torch::Tensor>& mask_opt,
    float divisor
)
{
    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_out, "out", __func__);
    check_tensor_on_cuda(_dout, "dout", __func__);

    torch::Tensor out = _out.contiguous();
    torch::Tensor dout = _dout.contiguous();
    torch::Tensor mask;
    if(mask_opt.has_value()) mask = mask_opt->contiguous();
    torch::Tensor dx = torch::empty_like(out);

    int m = out.size(-2);
    int n = out.size(-1);
    int totalRows = out.numel() / n;

    // one warp per row
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalRows + threadsPerBlock/32 - 1) / (threadsPerBlock/32);
    SoftmaxScaledMaskedBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(
        (float*)dx.data_ptr(),
        (const float*)out.data_ptr(),
        (const float*)dout.data_ptr(),
        mask.defined() ? (const float*)mask.data_ptr() : nullptr,
        divisor, m, n, totalRows
    );

    return dx;
}

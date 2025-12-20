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
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, sum:%f\n",i,i+k,i/numColumns, tmp);
            #endif
            float diff = float(t[i+k]) - float(x[i+k]);
            tmp = (k==0) ? diff*diff/numElements : tmp+diff*diff/numElements;
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, sum:%f\n",i,i+k,i/numColumns, tmp);
            #endif
        }

        #ifdef DEBUG
            printf("k:%d,sum:%f\n",i/numColumns,tmp);
        #endif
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

    // Allocate the host input vector A, B, and C
    int m = _input.size(-2);
    int n = _input.size(-1);
    int numElements = _input.numel();
    // std::cout << m <<" "<< n << std::endl;

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();

    float* input_ptr = (float*)input.data_ptr();
    float* target_ptr = (float*)target.data_ptr();

    torch::Tensor loss = torch::zeros({1});
    loss = loss.contiguous();
    loss = loss.to(torch::kCUDA);
    loss = loss.to(torch::kFloat32);
    float* loss_ptr = (float*)loss.data_ptr();

    #ifdef DEBUG
        std::cout << "input: " << std::endl << input << std::endl;
        std::cout << "target: " << std::endl << target << std::endl;
    #endif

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

    #ifdef DEBUG
        std::cout << "output loss: " << loss << std::endl;
    #endif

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

    // Allocate the host input vector A, B, and C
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

    #ifdef DEBUG
        std::cout << "input: " << std::endl << input << std::endl;
        std::cout << "target: " << std::endl << target << std::endl;
        std::cout << "grad_output: " << std::endl << grad_output << std::endl;
        std::cout << "grad_input: " << std::endl << grad_input<< std::endl;
        std::cout << "grad_target: " << std::endl << grad_target<< std::endl;
    #endif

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
    int ignore_cnt
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // log_probs = torch.log(torch.softmax(predictions, dim=1))
    if(i < numElements && i%numColumns==0){
        // max
        float max_val = -INFINITY;
        for(int k=0; k<numColumns; k++){
            max_val = fmaxf(max_val, float(x[i+k]));
        }
        
        // exp(x - max) normalization
        for(int k=0; k<numColumns; k++){
            x[i+k] = (expf(float(x[i+k]) - max_val));
        }
    }

    if(i < numElements && i%numColumns==0 && target_idx[i/numColumns]!=ignore_index){
        float buf = 0;
        for(int k=0;k<numColumns;k++){
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, sum:%f, x[i+k]:%f\n",i,i+k,i/numColumns, buf, float(x[i+k]));
            #endif
            buf = (k==0) ? float(x[i+k]) : buf+float(x[i+k]);
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, sum:%f, x[i+k]:%f\n",i,i+k,i/numColumns, buf, float(x[i+k]));
            #endif
        }
        //for i in range(batch_size):
        //      probabilities[i] = log_probs[i, targets[i]]
        //loss = -probabilities.mean()
        float tmp = -1*logf(float(x[i+target_idx[i/numColumns]]) / (buf+1e-8)) / (float(numElements/numColumns-ignore_cnt)+1e-8);
        #ifdef DEBUG
            printf("k:%d,head:%f,sum:%f,ans:%f\n",i/numColumns,float(x[i+target_idx[i/numColumns]]),buf,tmp);
            printf("i=%d, target_idx[i/numColumns]=%d, the value is %f\n",i,target_idx[i/numColumns],float(x[i+target_idx[i/numColumns]]));
        #endif
        atomicAdd(&loss[0],tmp);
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

    // Allocate the host input vector A, B, and C
    int m = _input.size(-2);
    int n = _input.size(-1);
    //std::cout << m <<" "<< n << std::endl;

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();

    float* input_ptr = (float*)input.data_ptr();
    int* target_ptr = (int*)target.data_ptr();

    torch::Tensor loss = torch::zeros({1});
    loss = loss.contiguous();
    loss = loss.to(torch::kCUDA);
    loss = loss.to(torch::kFloat);
    float* loss_ptr = (float*)loss.data_ptr();

    int ignore_cnt = torch::sum(target==ignore_index).item().toUInt32();
    #ifdef INFO
        std::cout << "ignore_cnt: "  << ignore_cnt << std::endl;
    #endif

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (input.numel() + threadsPerBlock - 1) / threadsPerBlock;
    CrossEntropyLossForwardKernel<<<blocksPerGrid,threadsPerBlock>>>(
                                                                    input_ptr,
                                                                    target_ptr,
                                                                    loss_ptr,
                                                                    m,
                                                                    n,
                                                                    input.numel(),
                                                                    ignore_index,
                                                                    ignore_cnt
                                                                    );
    #ifdef DEBUG
        std::cout << "input[0][0]: " << std::endl << input[0][0] << std::endl;
        std::cout << "target: " << std::endl << target << std::endl;
        std::cout << "output loss: " << loss << std::endl;
    #endif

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
    int ignore_cnt
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
 
    /*** softmax function ***/
    // X has been already changed to exp(X) in cross_entropy_loss_forward_kernel, 
    // so next process is unneccesary. I comment out them.
    // if(i < numElements && i%numColumns==0){
    //     // max
    //     float max_val = -INFINITY;
    //     for(int k=0; k<numColumns; k++){
    //         max_val = fmaxf(max_val, float(x[i+k]));
    //     }
    //     // exp(x - max) normalization
    //     for(int k=0; k<numColumns; k++){
    //         x[i+k] = (expf(float(x[i+k]) - max_val));
    //     }
    // }

    if(i < numElements && i%numColumns==0 && target_idx[i/numColumns]!=ignore_index){
        float buf = 0;
        for(int k=0;k<numColumns;k++){
            buf = (k==0) ? float(x[i+k]) : buf+float(x[i+k]);
        }
        for(int k=0;k<numColumns;k++){
            x[i+k] /= (buf+1e-8);   // 1e-8 is epsilon
        }

        /*** backward ***/
        //softmax(x) when target_idx is 0
        for(int k=0;k<numColumns;k++){
            grad_input[i+k] = (x[i+k]);
        }
        //softmax(x)-1 when target_idx is 1 
        //printf("[before]i=%d, target_idx[i/numColumns]=%d, [grad_input[%d] value is %f, smem[%d]=%f\n",i,target_idx[i/numColumns],i+target_idx[i/numColumns],float(grad_input[i+target_idx[i/numColumns]]),i/numColumns,smem[i/numColumns]);
        grad_input[i+target_idx[i/numColumns]] -= (1);
        #ifdef INFO
            printf("i=%d, target_idx[i/numColumns]=%d, [grad_input[%d]-=1. the value is %f\n",i,target_idx[i/numColumns],i+target_idx[i/numColumns],float(grad_input[i+target_idx[i/numColumns]]));
        #endif

        //for(int k=0;k<numColumns;k++){
        //    grad_input[i+k] /= (numRows-ignore_cnt);
        //}
        int denominator = numRows-ignore_cnt;
        if(denominator > 0){
            float scale = (1.0/float(denominator));
            for(int k=0;k<numColumns;k++){
                grad_input[i+k] *= scale;
            }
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

    // Allocate the host input vector A, B, and C
    int m = _input.size(-2);
    int n = _input.size(-1);
    // std::cout <<"m:"<< m <<" "<< "n:"<<n << std::endl;
    // std::cout << "numElements:" << _input.numel() << std::endl;

    torch::Tensor input = _input.contiguous();
    torch::Tensor target = _target.contiguous();
    if(!torch::all(torch::logical_not(torch::isnan(input))).item().toBool() ) std::cout << "Assert input(before crossentropy backward): " << std::endl;
    if(!torch::all(torch::logical_not(torch::isnan(target))).item().toBool() ) std::cout << "Assert target(before crossentropy backward): " << std::endl;
    if(!torch::all(torch::logical_not(torch::isinf(input))).item().toBool())  std::cout << "Assert target(before crossentropy backward): Contains Inf" << std::endl;
    
    float* input_ptr = (float*)input.data_ptr();
    int* target_ptr = (int*)target.data_ptr();

    torch::Dtype dtype = torch::kFloat32;
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, 0);
    torch::Tensor grad_input = torch::zeros_like(input, options);

    float* grad_input_ptr = (float*)grad_input.data_ptr();

    int ignore_cnt = torch::sum(target==ignore_index).item().toUInt32();
    #ifdef INFO
        std::cout << "ignore_cnt: "  << ignore_cnt << std::endl;
    #endif

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (input.numel() + threadsPerBlock - 1) / threadsPerBlock;
    CrossEntropyLossBackwardKernel<<<blocksPerGrid,threadsPerBlock>>>(
        input_ptr,
        target_ptr,
        grad_input_ptr,
        m,
        n,
        input.numel(),
        ignore_index,
        ignore_cnt 
    );

    #ifdef INFO
        std::cout << "input: " << std::endl << input << std::endl;
        std::cout << "target: " << std::endl << target << std::endl;
        std::cout << "grad_input: " << std::endl << grad_input<< std::endl;
    #endif

    return grad_input;
}


__global__ void SetupRandomKernel(curandState *state, 
                                    uint32_t seed,
                                    uint64_t offset)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    /* Each thread gets same seed, a different sequence
       number, no offset */
    curand_init(seed, i, offset, &state[i]);
}

__global__ void DropoutForwardKernel(
	float* x,
	float* mask,
	curandState *state,
	int numElements,
	float dropout_ratio,
	bool train
)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
	
	if(train && i < numElements){
		// implement for train
		curandState localState = state[i];
		// create random data
        // TODO: to be curand_uniform4: https://docs.nvidia.com/cuda/curand/device-api-overview.html#pseudorandom-sequences
		float random = curand_uniform(&localState);

        #ifdef DEBUG
            printf("random[%d]: %f\n",i,random);
        #endif

		mask[i] = (random>dropout_ratio)?(1.0f):(0.0f); 
		x[i] = (dropout_ratio!=1) ? (x[i] * mask[i] / (1.0f - dropout_ratio)) : 0;

        #ifdef DEBUG
            printf("x[%d]: %f\n",i,x[i]);
        #endif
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

    // Allocate the host input vector A, B, and C
    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();
    //std::cout << m <<" "<< n << std::endl;

    torch::Tensor x = _x.contiguous();
    torch::Tensor mask = _mask.contiguous();

    float* x_ptr = (float*)x.data_ptr();
    float* mask_ptr = (float*)mask.data_ptr();

    curandState *state;
    cudaMalloc((void **)&state, numElements*sizeof(curandState));

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements+ threadsPerBlock - 1) / threadsPerBlock;
    SetupRandomKernel<<<blocksPerGrid, threadsPerBlock>>>(state,seed,offset);
    DropoutForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,mask_ptr,state,numElements,dropout_ratio,train);

    cudaFree(state);
    #ifdef DEBUG
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "mask: " << std::endl << mask << std::endl;
    #endif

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
		dout[i] = dout[i]*mask[i] / ((1) - (dropout_ratio));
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

    // Allocate the host input vector A, B, and C
    int m = _dout.size(-2);
    int n = _dout.size(-1);
    int numElements = _dout.numel();
    //std::cout << m <<" "<< n << std::endl;

    torch::Tensor dout = _dout.contiguous();
    torch::Tensor mask = _mask.contiguous();

    float* dout_ptr = (float*)dout.data_ptr();
    float* mask_ptr = (float*)mask.data_ptr();

    curandState *devStates;
    cudaMalloc((void **)&devStates, numElements*sizeof(curandState));

    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements+ threadsPerBlock - 1) / threadsPerBlock;
    DropoutBackwardKernel<<<blocksPerGrid, threadsPerBlock>>>(dout_ptr,
                                                mask_ptr,
                                                dropout_ratio,
                                                numElements);

    cudaFree(devStates);
    #ifdef DEBUG
        std::cout << "dout: " << std::endl << dout << std::endl;
        std::cout << "mask: " << std::endl << mask << std::endl;
    #endif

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
        #ifdef DEBUG
        printf("i:%d, x[i]:%f, alpha:%f\n",i,float(x[i]),float(alpha[0]));
        #endif
    }

    // return x * self.weight + self.bias
    if(i < numElements && i/numColumns==0){
        for(int k=0;k<numElements/numColumns;k++){
            #ifdef DEBUG
            printf("i:%d,i+k*numColumns:%d,i numColumns:%d ,out[i+k*numColumns]:%f, weight:%f, bias:%f\n",\
                   i,i+k*numColumns,i%numColumns,float(out[i+k*numColumns]),float(weight[i%numColumns]),float(bias[i%numColumns]));
            #endif
            out[i+k*numColumns] = out[i+k*numColumns]*weight[i%numColumns]+bias[i%numColumns];
            #ifdef DEBUG
            printf("i:%d,i+k*numColumns:%d, out[i+k*numColumns]:%f\n",\
                i,i+k*numColumns,float(out[i+k*numColumns]));
            #endif
        }
    }
}

torch::Tensor DytForward(
    torch::Tensor &_x, 
    torch::Tensor &_alpha,
    torch::Tensor &_weight,
    torch::Tensor &_bias
)
{
    //TODO: check dtype

    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_x, "x", __func__);
    check_tensor_on_cuda(_alpha, "alpha", __func__);
    check_tensor_on_cuda(_weight, "weight", __func__);
    check_tensor_on_cuda(_bias, "bias", __func__);

    // Allocate the host input vector A, B, and C
    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();
    //std::cout << m <<" "<< n << std::endl;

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

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    DytForwardKernel<<<blocksPerGrid, threadsPerBlock>>>(x_ptr,out_ptr,alpha_ptr,weight_ptr,bias_ptr,m,n,numElements);

    #ifdef DEBUG
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "alpha: " << std::endl << alpha << std::endl;
        std::cout << "weight: " << std::endl << weight << std::endl;
        std::cout << "bias: " << std::endl << bias << std::endl;
        std::cout << "out: " << std::endl << out << std::endl;
    #endif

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
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    //https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html
    // grad_beta
    if(i < numElements && i/numColumns==0){
        for(int k=0;k<numElements/numColumns;k++){
            grad_beta[i%numColumns] += grad_y[i+k*numColumns];
        }
    }

    // grad gamma
    if(i < numElements && i/numColumns==0){
        for(int k=0;k< numElements/numColumns;k++){
            float tanh_ax = tanhf(alpha[0]*x[i+k*numColumns]);
            grad_gamma[i%numColumns] += grad_y[i+k*numColumns]*tanh_ax;

            #ifdef DEBUG
                printf("i:%d, i+k*numColumns:%d, grad_y[i+k*numColumns]*tanh_ax=%f, grad_gamma[i numColumns]=%f\n",i,i+k*numColumns,float(grad_y[i+k*numColumns]*tanh_ax),float(grad_gamma[i%numColumns]));
                printf("alpha[0]:%f, x[x[i+k*numColumns]:%f,tanhf(alpha[0]*float(x[i+k*numColumns]):%f\n",float(alpha[0]),float(x[i+k*numColumns]),float(tanh_ax));
            #endif
        }
    }

    // grad_x, grad_alpha
    if(i < numElements && i/numColumns==0){
        for(int k=0;k<numElements/numColumns;k++){
            float g_r = grad_y[i+k*numColumns]*gamma[i%numColumns];
            float tanh_ax = tanhf(alpha[0]*x[i+k*numColumns]);

            //grad_x
            grad_x[i+k*numColumns] = alpha[0]*((1)-tanh_ax*tanh_ax)*g_r;
            //grad_alpha
            atomicAdd(&grad_alpha[0], x[i+k*numColumns]*((1)-tanh_ax*tanh_ax)*g_r);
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

    // Allocate the host input vector A, B, and C
    int m = _x.size(-2);
    int n = _x.size(-1);
    int numElements = _x.numel();
    //std::cout << m <<" "<< n << std::endl;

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

    // Launch the Vector Add CUDA Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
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

    #ifdef DEBUG
        std::cout << "x: " << std::endl << x << std::endl;
        std::cout << "alpha: " << std::endl << alpha << std::endl;
        std::cout << "gamma: " << std::endl << gamma << std::endl;
        std::cout << "grad_out: " << std::endl << grad_out << std::endl;
        std::cout << "grad_x: " << std::endl << grad_x << std::endl;
        std::cout << "grad_alpha: " << std::endl << grad_alpha << std::endl;
        std::cout << "grad_gamma: " << std::endl << grad_gamma << std::endl;
        std::cout << "grad_beta: " << std::endl << grad_beta << std::endl;
    #endif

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
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if(i < numElements && i%numColumns == 0){
        //float buf = 0;
        float max_val = -INFINITY;
        for(int k=0;k<numColumns;k++){
            max_val = fmaxf(max_val, float(x[i+k]));
        }

        // exp(x - max) normalization
        for(int k=0;k<numColumns;k++){
            x[i+k] = (expf(float(x[i+k])-max_val));
        }

        float buf = 0;
        for(int k=0;k<numColumns;k++){
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, mem[i/numColumns]:%f, x[i+k]:%f\n",i,i+k,i/numColumns, buf, float(x[i+k]));
            #endif
            buf = (k==0) ? float(x[i+k]) : buf+float(x[i+k]);
            #ifdef DEBUG
                printf("i:%d, i+k:%d, i/numColumns:%d, mem[i/numColumns]:%f, x[i+k]:%f\n",i,i+k,i/numColumns, buf, float(x[i+k]));
            #endif
        }
        for(int k=0;k<numColumns;k++){
            #ifdef DEBUG
                if(x[i+k]==(NAN)) printf("[before]i=%d,i+k=%d,nan\n",i,i+k);
                //if(x[i+k]==(INFINITY)) printf("[before]i=%d,i+k=%d,inf\n",i,i+k);
                //if(x[i+k]==(-1*INFINITY)) printf("[before]i=%d,i+k=%d,-inf\n",i,i+k);
            #endif
            x[i+k] /= (buf+1e-8);   // 1e-8 is epsilon
            #ifdef DEBUG
                if(x[i+k]==(NAN)) printf("i=%d,i+k=%d,nan\n",i,i+k);
                //if(x[i+k]==(INFINITY)) printf("i=%d,i+k=%d,inf\n",i,i+k);
                //if(x[i+k]==(-1*INFINITY)) printf("i=%d,i+k=%d,-inf\n",i,i+k);
            #endif

        }
    }
}


torch::Tensor SoftmaxForward(torch::Tensor &x)
{
    #ifdef DEBUG
        std::cout << "\033[36m>>>>>>>>> SOURCE_CODE_LOG >>>>>>>>>\033[m" << std::endl;
    #endif

    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(x, "x", __func__);

    // Allocate the host input vector A, B, and C
    int m = x.size(-2);
    int n = x.size(-1);
    //std::cout << m <<" "<< n << std::endl;

    x = x.contiguous();
    float *x_ptr = (float*)x.data_ptr();

    // Launch the Vector Add CUDA Kernel
    int numElements = x.numel();
    // TODO: deal with x.dim()>=5, and x.dim()<=1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SoftmaxForwardKernel<<<blocksPerGrid,threadsPerBlock>>>(x_ptr,n,numElements);

    #ifdef DEBUG
        std::cout << "x: " << std::endl << x << std::endl;
    #endif

    return x;
}


torch::Tensor SoftmaxBackward(const torch::Tensor &_out, const torch::Tensor &_dout)
{
    #ifdef INFO
        std::cout << "\033[36m>>>>>>>>> SOURCE_CODE_LOG >>>>>>>>>\033[m" << std::endl;
    #endif

    //TODO: check dtype

    //Check argument's tensors are on cuda.
    check_tensor_on_cuda(_out, "out", __func__);
    check_tensor_on_cuda(_dout, "dout", __func__);

    torch::Tensor out = _out.contiguous();
    torch::Tensor dout = _dout.contiguous();

    // create identity tensor
    torch::Tensor identity = torch::eye(out.size(-1));
    identity = identity.to(torch::kFloat32).to(torch::kCUDA);
    identity = identity.view({1,-1});
    identity = identity.expand({out.numel()/out.size(-1),-1});
    identity = identity.view({out.size(0),out.size(1),out.size(2),-1});
    #ifdef DEBUG
        std::cout << "identity: " << std::endl << identity << std::endl;
    #endif

    out = out.unsqueeze({-2});
    torch::Tensor out_ex = out.expand({-1,-1,-1,out.size(-1),-1});
    out_ex = out_ex.reshape({out.size(0),out.size(1),out.size(2),-1});
    #ifdef DEBUG
        std::cout << "out_ex: " << std::endl << out_ex << std::endl;
    #endif

    // d_sft = out_ex * identity - (sft.transpose(-1,-2) @ sft).view(sft.size(0),sft.size(1),sft.size(2),-1);
    out_ex = mul(out_ex, identity);
    torch::Tensor out_tmp = matmul(out.transpose(-1,-2), out);
    out_tmp = out_tmp.reshape({out.size(0),out.size(1),out.size(2),-1});
    out_ex = sub(out_ex, out_tmp);

    #ifdef DEBUG
        std::cout << "out_ex: " << std::endl << out_ex << std::endl;
    #endif

    // grad_out = grad_out @ d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)
    dout = dout.unsqueeze({-2});

    #ifdef DEBUG
    std::cout << "dout: " << std::endl << dout << std::endl;
    std::cout << "out_ex.view: " << std::endl << out_ex.view({out_ex.size(0),out_ex.size(1),out_ex.size(2),dout.size(-1),-1}) << std::endl;
    #endif

    dout = \
        matmul(dout, out_ex.view({out_ex.size(0),out_ex.size(1),out_ex.size(2),dout.size(-1),-1}));
    dout = dout.squeeze({-2});
    out = out.squeeze({-2});

    #ifdef DEBUG
        std::cout << "out: " << std::endl << out << std::endl;
        std::cout << "dout: " << std::endl << dout << std::endl;
    #endif

    return dout;
}

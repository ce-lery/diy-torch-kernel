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
    int ignore_cnt
)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // log_probs = torch.log(torch.softmax(predictions, dim=1))
    if(i < numElements && i % numColumns == 0){
        // max
        float max_val = -INFINITY;
        for(int k=0; k<numColumns; k++){
            max_val = fmaxf(max_val, x[i+k]);
        }
        
        // exp(x - max) normalization
        for(int k=0; k<numColumns; k++){
            x[i+k] = (expf(x[i+k] - max_val));
        }
    }

    if(i < numElements && i%numColumns==0 && target_idx[i/numColumns]!=ignore_index){
        float buf = 0.0f;
        for(int k=0;k<numColumns;k++){
            buf = (k==0) ? x[i+k] : buf+x[i+k];
        }
        //for i in range(batch_size):
        //      probabilities[i] = log_probs[i, targets[i]]
        //loss = -probabilities.mean()
        float tmp = -1.0f*logf(x[i+target_idx[i/numColumns]] / (buf+1.0e-8f)) / (numElements/numColumns-ignore_cnt+1.0e-8f);
        atomicAdd(&loss[0],tmp);    //TODO: fix here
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

    torch::Tensor loss = torch::zeros({1});
    loss = loss.contiguous();
    loss = loss.to(torch::kCUDA);
    loss = loss.to(torch::kFloat);
    float* loss_ptr = (float*)loss.data_ptr();

    int ignore_cnt = torch::sum(target==ignore_index).item().toUInt32();

    // Launch CUDA Kernel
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
    // so exp(X) is unneccesary. 

    if(i < numElements && i%numColumns==0 && target_idx[i/numColumns]!=ignore_index){
        float buf = 0.0f;
        for(int k=0;k<numColumns;k++){
            buf = (k==0) ? float(x[i+k]) : buf+float(x[i+k]);
        }
        for(int k=0;k<numColumns;k++){
            x[i+k] /= (buf+1.0e-8f);   // 1e-8 is epsilon
        }

        /*** backward ***/
        //softmax(x) when target_idx is 0
        for(int k=0;k<numColumns;k++){
            grad_input[i+k] = (x[i+k]);
        }

        //softmax(x)-1 when target_idx is 1 
        grad_input[i+target_idx[i/numColumns]] -= (1.0f);

        //for(int k=0;k<numColumns;k++){
        //    grad_input[i+k] /= (numRows-ignore_cnt);
        //}
        int denominator = numRows-ignore_cnt;
        if(denominator > 0){
            float scale = (1.0f/float(denominator));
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

    int m = _input.size(-2);
    int n = _input.size(-1);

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

    // Launch CUDA Kernel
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
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    //https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html
    if(i < numElements && i/numColumns==0){
        for(int k=0;k<numElements/numColumns;k++){
            int idx = i+k*numColumns;
            int tidx = i%numColumns;

            // grad_beta
            grad_beta[tidx] += grad_y[idx];

            // grad gamma
            float tanh_ax = tanhf(alpha[0]*x[idx]);
            grad_gamma[tidx] += grad_y[idx]*tanh_ax;

            // grad_x, grad_alpha
            float g_r = grad_y[idx]*gamma[tidx];

            //grad_x
            grad_x[idx] = alpha[0]*((1.0f)-tanh_ax*tanh_ax)*g_r;
            //grad_alpha
            atomicAdd(&grad_alpha[0], x[idx]*((1.0f)-tanh_ax*tanh_ax)*g_r);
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
            max_val = fmaxf(max_val, x[i+k]);
        }

        float buf = 0.0f;
        for(int k=0;k<numColumns;k++){
            // exp(x - max) normalization
            x[i+k] = (expf(x[i+k]-max_val));
            buf = (k==0) ? x[i+k] : buf+x[i+k];
        }
        for(int k=0;k<numColumns;k++){
            x[i+k] /= (buf+1.0e-8f);   // 1e-8 is epsilon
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
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    SoftmaxForwardKernel<<<blocksPerGrid,threadsPerBlock>>>(x_ptr,n,numElements);

    return x;
}

__global__ void SoftmaxBackwardKernel(
    float *dx, 
    float *out, 
    int numColumns,
    int numElements
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    
    // log_probs = torch.log(torch.softmax(predictions, dim=1))
    if(idx < numElements){
        int batch = idx/numColumns;
        int row_col = numColumns*numColumns;  
        for(int k=0;k<numColumns;k++){
            int tidx = batch*row_col+idx%numColumns+k*numColumns;

            dx[tidx] = -1.0f*out[idx]*out[batch*numColumns+k];
            dx[tidx] += (idx==batch*numColumns+k)? out[idx]: 0.0f;

            // printf("idx:%d, batch:%d, k:%d, tidx:%d, batch+k:%d, out[idx]:%f, out[batch+k]:%f -> dx[tidx]:%f\n",
            //     idx,batch,k,tidx,batch+k,out[idx],out[batch+k],dx[tidx]);
        }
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
    torch::Tensor out_ex = torch::empty({out.size(0),out.size(1),out.size(2),out.size(3),out.size(3)}, options);

    // Launch CUDA Kernel
    int numElements = out.numel();
    // TODO: deal with x.dim()>=5, and x.dim()<=1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    // std::cout << "out" << out << std::endl;
    SoftmaxBackwardKernel<<<blocksPerGrid,threadsPerBlock>>>((float*)out_ex.data_ptr(),
                                                             (float*)out.data_ptr(),
                                                             out.size(-1),
                                                             numElements);
    // std::cout << "out_ex" << out_ex << std::endl;

    out_ex = out_ex.view({out.size(0),out.size(1),out.size(2),-1});

    // grad_out = grad_out @ d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)
    dout = dout.unsqueeze({-2});

    dout = \
        Matmul(dout, out_ex.view({out_ex.size(0),out_ex.size(1),out_ex.size(2),dout.size(-1),-1}), std::nullopt, false,false,false,false);
    dout = dout.squeeze({-2});
    out = out.squeeze({-2});
    // std::cout << "dout" << dout << std::endl;

    return dout;
}

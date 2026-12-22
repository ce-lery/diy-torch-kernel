#include <iostream>
#include <optional>
#include <Python.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
namespace py = pybind11;
using namespace torch;

#include "matmul.h"
#include "add.h"
#include "fp32_math.h"

/**
 * @brief Linear function (forward)
 * @details 
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
 * @note 
 * linear: https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/Linear.cpp#L73
 * std::optinal: https://qiita.com/niina/items/6f3a4ea02d591b886148
**/
torch::Tensor
LinearForward(
    const torch::Tensor& x, 
    const torch::Tensor& weight, 
    const std::optional<torch::Tensor>& bias_opt
)
{
    // out = at::Matmul_out(out, x, weight.t());
    torch::Tensor out = Matmul(x, weight, bias_opt, false, true, false, true);

    return out;
}

/**
 * @brief Linear function (backward)
 * @details 
 * @return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
 * @note 
 * linear: https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/nested/NestedTensorBackward.cpp#L37
 * https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py#L152
**/
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
LinearBackward(    
    const torch::Tensor& x,
    const torch::Tensor& dout,
    const torch::Tensor& weight,
    std::array<bool, 3> output_mask
)
{
    torch::Tensor dx, dweight, dbias;

    if (!dout.defined()) {
        return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{
            torch::Tensor(), torch::Tensor(), torch::Tensor()
        };
    }

    if (output_mask[0]) {
        //dx([N, infeatures]) = dout([N, out_features]) @ weight([out_feature, in_features])
        dx = Matmul(dout, weight, std::nullopt, false, true, false, false);
    }
    if (output_mask[1]) {
        //dweight([out_feature, infeatures]) = dout.T([out_features, N]) @ x([N, infeatures])
        // flatten batch dims to 2D, so that the sum about batch size is done in one GEMM (SumBatchwise is not needed)
        dweight = Matmul(dout.reshape({-1, dout.size(-1)}), x.reshape({-1, x.size(-1)}), std::nullopt, false, false,true,false);
    }
    if (output_mask[2]) {
        // dbias = reshaped_grad.sum(0);
        //dbias([out_features,]) = dout.reshape([N, out_features]) -> .sum(0)([out_features])
        dbias = SumColumnwise(dout.view({-1, dout.size(-1)}));
    }

    return std::tuple<Tensor, Tensor, Tensor>{dx, dweight, dbias};
}

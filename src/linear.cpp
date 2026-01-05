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
    const torch::Tensor& _x, 
    const torch::Tensor& _weight, 
    const std::optional<torch::Tensor>& bias_opt
)
{
    torch::Tensor out;

    torch::Tensor x = _x.contiguous();
    torch::Tensor weight = _weight.contiguous();

    auto bias = bias_opt.has_value()
        ? c10::MaybeOwned<Tensor>::borrowed(*bias_opt)
        : c10::MaybeOwned<Tensor>::owned(std::in_place);

    // out = at::Matmul_out(out, x, weight.t());
    // weight broadcast to x.size
    // torch::Tensor weight_cast = torch::broadcast_to(weight, {x.size(0), weight.size(0), weight.size(1)});
    // int k = weight.size(-2);
    // int n = weight.size(-1);
    // weight = weight.transpose(-1,-2).reshape({1,-1});
    // weight = weight.expand({x.numel()/(x.size(-1)*x.size(-2)),-1});
    // //TODO: can exchange reshape to view? reshape creates copy tensor, is that correct?
    // if(x.dim()==2)         weight = weight.reshape({n,k});
    // else if(x.dim()==3)    weight = weight.reshape({x.size(0),n,k});
    // else if(x.dim()==4)    weight = weight.reshape({x.size(0),x.size(1),n,k});

    // torch::Tensor weight_t = weight.t().contiguous();
    out = Matmul(x, weight, false, true,false,true);

    if (bias->defined()) {
        // out.add_(*bias);
        torch::Tensor bias_cast = *bias;
        // extend bias aboud batch direction
        // TODO: remove here's broadcast, and broadcast in cuda ?
        if(x.dim()==2)         bias_cast = bias_cast.expand({x.size(0),bias_cast.size(-1)});
        else if(x.dim()==3)    bias_cast = bias_cast.expand({x.size(0),x.size(1),bias_cast.size(-1)});
        else if(x.dim()==4)    bias_cast = bias_cast.expand({x.size(0),x.size(1),x.size(2),bias_cast.size(0)});
        // TODO. fix here
        out = Add(out, bias_cast);
    }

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
    const torch::Tensor& _x,
    const torch::Tensor& _dout,
    const torch::Tensor& _weight,
    std::array<bool, 3> output_mask
)
{
    if (!_dout.defined()) {
        return std::tuple<Tensor, Tensor, Tensor>{Tensor(), Tensor(), Tensor()};
    }
    torch::Tensor dx, dweight, dbias;

    torch::Tensor x = _x.contiguous();
    torch::Tensor weight = _weight.contiguous();
    torch::Tensor dout = _dout.contiguous();

    if (output_mask[0]) {
        // int k = weight.size(-2);
        // int n = weight.size(-1);
        // weight = weight.reshape({1,-1});
        // weight = weight.expand({x.numel()/(x.size(-1)*x.size(-2)),-1});
        // //TODO: can exchange reshape to view? reshape creates copy tensor, is that correct?
        // if(x.dim()==2)         weight = weight.reshape({k,n});
        // else if(x.dim()==3)    weight = weight.reshape({x.size(0),k,n});
        // else if(x.dim()==4)    weight = weight.reshape({x.size(0),x.size(1),k,n});
        //dx([N, infeatures]) = dout([N, out_features]) @ weight([out_feature, in_features])
        dx = Matmul(dout, weight, false, true,false,false);
    }
    if (output_mask[1]) {
        //dweight([out_feature, infeatures]) = dout.T([out_features, N]) @ x([N, infeatures])
        dweight = Matmul(dout, x, false, false,true,false);
        // sum weight about batch size
        dweight = SumBatchwise(dweight);
    }
    if (output_mask[2]) {
        // dbias = reshaped_grad.sum(0);
        //dbias([out_features,]) = dout.reshape([N, out_features]) -> .sum(0)([out_features])
        dbias = SumColumnwise(dout.view({-1, dout.size(-1)}));
    }

    return std::tuple<Tensor, Tensor, Tensor>{dx, dweight, dbias};
}

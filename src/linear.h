#pragma once

#include <torch/extension.h>

torch::Tensor
LinearForward(
    const torch::Tensor& x, 
    const torch::Tensor& weight, 
    const std::optional<torch::Tensor>& bias_opt
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
LinearBackward(    
    const torch::Tensor& x,
    const torch::Tensor& dout,
    const torch::Tensor& weight,
    std::array<bool, 3> output_mask
);
#pragma once

#include <torch/extension.h>

torch::Tensor
LinearForward(
    const torch::Tensor& _x, 
    const torch::Tensor& _weight, 
    const std::optional<torch::Tensor>& bias_opt
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
LinearBackward(    
    const torch::Tensor& _x,
    const torch::Tensor& _dout,
    const torch::Tensor& _weight,
    std::array<bool, 3> output_mask
);
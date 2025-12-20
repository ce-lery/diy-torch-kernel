#pragma once

#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor> 
Sgd(
    torch::Tensor &_param,
    const torch::Tensor &_dparam,
    torch::Tensor &_state,
    const float _lr,
    const float _momentum
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> 
Adamw(
    torch::Tensor &_param, 
    const torch::Tensor &_dparam,
    torch::Tensor &_m, 
    torch::Tensor &_v, 
    const float lr,
    const float beta1,
    const float beta2,
    float beta1t,
    float beta2t,
    const float eps,
    const float weight_decay
);
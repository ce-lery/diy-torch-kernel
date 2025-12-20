#pragma once

#include <torch/extension.h>


torch::Tensor GeluForward(const torch::Tensor& _x);
torch::Tensor GeluBackward(const torch::Tensor& _grad, const torch::Tensor& _x);

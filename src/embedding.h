#pragma once

#include <torch/extension.h>

torch::Tensor
EmbeddingForward(
    const torch::Tensor& weight, 
    const torch::Tensor& indices
);

torch::Tensor 
EmbeddingBackward(
    torch::Tensor& _grad,
    torch::Tensor& _indices,
    int64_t num_weights,
    int64_t padding_idx //, 
    //bool scale_grad_by_freq
);
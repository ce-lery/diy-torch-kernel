#pragma once

torch::Tensor CutlassGemm(
    torch::Tensor &a, 
    torch::Tensor &b,
    const std::optional<torch::Tensor>& bias_opt,
    bool transpose_a,
    bool transpose_b
);
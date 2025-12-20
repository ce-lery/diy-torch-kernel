#pragma once

torch::Tensor MaskedFill(
    torch::Tensor &x, 
    torch::Tensor &mask,
    float value
);

torch::Tensor DivideSqrtKSize(
    torch::Tensor &x, 
    float ksize
);

std::tuple<torch::Tensor, torch::Tensor>
SdpaForward(
    torch::Tensor &q, 
    torch::Tensor &k,
    torch::Tensor &v,
    const std::optional<torch::Tensor>& mask_opt
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
SdpaBackward(
    const torch::Tensor &_dout,
    const torch::Tensor &_w, 
    const torch::Tensor &_q, 
    const torch::Tensor &_k,
    const torch::Tensor &_v,
    const std::optional<torch::Tensor>& mask_opt
);

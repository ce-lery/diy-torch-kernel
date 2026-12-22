#pragma once

torch::Tensor MseLossForward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target
);

std::tuple<torch::Tensor, torch::Tensor> 
MseLossBackward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target,
    const torch::Tensor &_grad_output
);

torch::Tensor CrossEntropyLossForward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target,
    const int ignore_index
);

torch::Tensor CrossEntropyLossBackward(
    const torch::Tensor &_input, 
    const torch::Tensor &_target,
    const int ignore_index
);

torch::Tensor DropoutForward(
    torch::Tensor &_x, 
    torch::Tensor &_mask,
    float dropout_ratio,
    bool train,
    uint32_t seed,
    uint64_t offset
);

torch::Tensor DropoutBackward(
    torch::Tensor &_dout, 
    torch::Tensor &_mask,
    float dropout_ratio
);

torch::Tensor DytForward(
    torch::Tensor &_x, 
    torch::Tensor &_alpha,
    torch::Tensor &_weight,
    torch::Tensor &_bias
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
DytBackward(
    torch::Tensor &_x, 
    torch::Tensor &_alpha,
    torch::Tensor &_gamma,
    torch::Tensor &_grad_out
);

torch::Tensor SoftmaxForward(torch::Tensor &x);
torch::Tensor SoftmaxBackward(const torch::Tensor &_out, const torch::Tensor &_dout);
torch::Tensor SoftmaxScaledMaskedForward(torch::Tensor &x, const std::optional<torch::Tensor>& mask_opt, float divisor);
torch::Tensor SoftmaxScaledMaskedBackward(const torch::Tensor &_out, const torch::Tensor &_dout, const std::optional<torch::Tensor>& mask_opt, float divisor);

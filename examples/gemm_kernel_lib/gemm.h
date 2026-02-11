#pragma once

torch::Tensor CutlassGemmKernel(
    torch::Tensor &a, 
    torch::Tensor &b,
    bool transpose_a,
    bool transpose_b
);
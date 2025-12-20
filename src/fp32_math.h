#pragma once

#include <cstdio>
#include <stdexcept>
#include <vector>
#include <functional>
#include <iostream>
#include <string>

#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <torch/extension.h>

torch::Tensor SumRowwise(const torch::Tensor &_A);
torch::Tensor SumColumnwise(const torch::Tensor &_A);
torch::Tensor SumForward(torch::Tensor &_x);
torch::Tensor SumBackward(torch::Tensor &_dout, torch::Tensor &_x);
torch::Tensor SumBatchwise(const torch::Tensor &_x);
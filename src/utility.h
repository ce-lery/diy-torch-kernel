#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string.h>
#include <torch/extension.h>

#define checkCudaErrors(status)                                   \
{                                                                 \
  if (status != 0)                                                \
  {                                                               \
    fprintf(stderr, "Cuda failure: %s at line %d in file %s error status: %d\n", \
            cudaGetErrorString(status), __LINE__, __FILE__, status); \
    abort();                                                      \
  }                                                               \
}


void check_tensor_on_cuda(const torch::Tensor &tensor, std::string tensor_name, std::string func_name);
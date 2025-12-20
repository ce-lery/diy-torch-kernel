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

// void random_init_matrix(__nv_fp8_e4m3* mat, int N) {
//   for (int i = 0; i < N; i++) {
//     int randomInt = rand();
//     __nv_fp8_e4m3 tmp = __nv_fp8_e4m3((float)randomInt /RAND_MAX);
//     mat[i] = tmp;
//   }
// }

// void print_matrix(const __nv_fp8_e4m3* mat, int row, int col) {
//   for (int i = 0; i < row; i++) {
//     printf("[");
//     for (int j = 0; j < col; j++) {
//       printf("%5.2f ", float(mat[i * col + j]));
//     }
//     printf("]\n");
//   }
// }

// template <typename InType>
// void PrintTensor(std::vector<InType> &A, std::string tensor_name,  int m, int n)
// {
//     std::cout << "Tensor " << tensor_name << std::endl;
//     for (int j=0;j<m;j++){
//         std::cout << "[";
//         for(int k=0;k<n;k++){
//             std::cout << float(A[j*n+k]) << " ";
//         }
//         std::cout << "]" << std::endl;
//     }

// }

// template void PrintTensor(std::vector<float> &A, std::string tensor_name, int m, int n);
// template void PrintTensor(std::vector<__nv_fp8_e5m2> &A, std::string tensor_name, int m, int n);
// template void PrintTensor(std::vector<__nv_bfloat16> &A, std::string tensor_name, int m, int n);

void check_tensor_on_cuda(const torch::Tensor &tensor, std::string tensor_name, std::string func_name);
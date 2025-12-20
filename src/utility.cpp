#include <utility.h>

void check_tensor_on_cuda(const torch::Tensor &tensor, std::string tensor_name, std::string func_name)
{
    if (!tensor.is_cuda()){
        throw std::runtime_error("ERROR("+func_name+"): "+tensor_name+" is not on CUDA device!");
    }
}
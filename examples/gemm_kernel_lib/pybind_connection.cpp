#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "gemm.h"

py::object CutlassGemmWrapper(
	py::handle a, 
	py::handle b, 
    py::object bias,
	bool transpose_a, 
	bool transpose_b)
{
	torch::Tensor a_tsr = a.cast<torch::Tensor>();
	torch::Tensor b_tsr = b.cast<torch::Tensor>();
	torch::Tensor out_tsr;

    if (bias.is_none()){
		out_tsr = CutlassGemm(
			a_tsr, 
			b_tsr, 
			std::nullopt,
			transpose_a, 
			transpose_b
		);	
    }
    else{
        torch::Tensor bias_tsr = bias.cast<torch::Tensor>();
		out_tsr = CutlassGemm(
			a_tsr, 
			b_tsr, 
			bias_tsr,
			transpose_a, 
			transpose_b
		);	
    }
	return py::cast(std::move(out_tsr));
}

PYBIND11_MODULE(gemm_kernel_lib, m)
{
	m.doc() = "self-made torch kernel library";
	m.def("cutlass_gemm",
		&CutlassGemmWrapper,
		py::arg("a"),
		py::arg("b"),
		py::arg("bias"),
		py::arg("transpose_a"),
		py::arg("transpose_b")
	);
}
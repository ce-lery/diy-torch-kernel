#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "gemm.h"

py::object CutlassGemmWrapper(py::handle a, py::handle b, bool transpose_a, bool transpose_b)
{
	torch::Tensor a_tsr = a.cast<torch::Tensor>();
	torch::Tensor b_tsr = b.cast<torch::Tensor>();
	torch::Tensor out_tsr;

	out_tsr = CutlassGemmKernel(a_tsr, b_tsr, transpose_a, transpose_b);	
	return py::cast(std::move(out_tsr));
}

PYBIND11_MODULE(gemm_kernel_lib, m)
{
	m.doc() = "self-made torch kernel library";
	m.def("cutlass_gemm",&CutlassGemmWrapper,py::arg("a"),py::arg("b"),py::arg("transpose_a"),py::arg("transpose_b"));
}
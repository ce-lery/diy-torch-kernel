#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "add.h"

py::object AddWrapper(py::handle a, py::handle b)
{
	torch::Tensor a_tsr = a.cast<torch::Tensor>();
	torch::Tensor b_tsr = b.cast<torch::Tensor>();
	torch::Tensor out_tsr;

	out_tsr = Add(a_tsr, b_tsr);	
	return py::cast(std::move(out_tsr));
}

PYBIND11_MODULE(add_kernel_lib, m)
{
	m.doc() = "self-made torch kernel library";
	m.def("add_kernel",&AddWrapper,py::arg("a"),py::arg("b"));
}
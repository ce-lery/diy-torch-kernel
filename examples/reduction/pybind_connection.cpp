#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "reduction.h"

py::object Rudction0Wrapper(py::handle a)
{
	torch::Tensor a_tsr = a.cast<torch::Tensor>();
	torch::Tensor out_tsr;

	out_tsr = Reduction0(a_tsr);	
	return py::cast(std::move(out_tsr));
}

// py::object Rudction1Wrapper(py::handle a)
// {
// 	torch::Tensor a_tsr = a.cast<torch::Tensor>();
// 	torch::Tensor out_tsr;

// 	out_tsr = Reduction1(a_tsr);	
// 	return py::cast(std::move(out_tsr));;
// }

// py::object Rudction2Wrapper(py::handle a)
// {
// 	torch::Tensor a_tsr = a.cast<torch::Tensor>();
// 	torch::Tensor out_tsr;

// 	out_tsr = Reduction2(a_tsr);	
// 	return py::cast(std::move(out_tsr));;
// }

py::object Rudction3Wrapper(py::handle a)
{
	torch::Tensor a_tsr = a.cast<torch::Tensor>();
	torch::Tensor out_tsr;

	out_tsr = Reduction3(a_tsr);	
	return py::cast(std::move(out_tsr));;
}

PYBIND11_MODULE(reduction_kernel_lib, m)
{
	m.doc() = "self-made torch kernel library";
	m.def("reduction0",&Rudction0Wrapper,py::arg("a"));
// 	m.def("reduction1",&Rudction1Wrapper,py::arg("a"));
// 	m.def("reduction2",&Rudction2Wrapper,py::arg("a"));
	m.def("reduction3",&Rudction3Wrapper,py::arg("a"));

}
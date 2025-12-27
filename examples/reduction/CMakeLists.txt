cmake_minimum_required(VERSION 3.12)
project(reduction_kernel_lib)
set(CMAKE_CXX_STANDARD 17)
find_package(CUDA REQUIRED)
find_package(PythonInterp 3.10 REQUIRED)

find_package(PythonLibs 3.10 REQUIRED)
include_directories(${PYTHON_INCLUDE_DIRS})
find_package(Torch REQUIRED)

find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

include_directories(
	${PYTHON_INCLUDE_DIRS}
	./pybind11/include
	${CMAKE_CURRENT_SOURCE_DIR}
	${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

link_directories(/usr/local/cuda/lib64)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS} -Wall -g")

# You only change in following ().
# You need to include add.cu &pybind_connection.cpp, and build by .so(SHARED) format.
cuda_add_library(reduction_kernel_lib SHARED
	reduction.cu
	pybind_connection.cpp
)

target_link_libraries(reduction_kernel_lib
	${PYTHON_LIBRARIES}
	cudart
	${TORCH_LIBRARIES}
	${TORCH_PYTHON_LIBRARY}
) 

# add_compile_definitions(INFO=1)
set_target_properties(reduction_kernel_lib PROPERTIES PREFIX "")
# set_property(TARGET gpu_library PROPERTY CXX_STANDARD 17)
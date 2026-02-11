cmake_minimum_required(VERSION 3.12)
project(gemm_kernel_lib)
set(CMAKE_CXX_STANDARD 17)
find_package(CUDA REQUIRED)
find_package(PythonInterp 3.10 REQUIRED)

find_package(PythonLibs 3.10 REQUIRED)
include_directories(${PYTHON_INCLUDE_DIRS})
find_package(Torch REQUIRED)

find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

if (CUTLASS_DIR)
  message(STATUS "Using CUTLASS specified at ${CUTLASS_DIR}.")
  list(APPEND CMAKE_PREFIX_PATH ${CUTLASS_DIR})
endif()

# find_package(NvidiaCutlass 2.0 REQUIRED)
set(CUTLASS_DIR "${CMAKE_SOURCE_DIR}/cutlass")

message(STATUS "CUTLASS: ${NvidiaCutlass_DIR}")

include_directories(
	${PYTHON_INCLUDE_DIRS}
	./pybind11/include
	${CMAKE_CURRENT_SOURCE_DIR}
	${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
	${CUTLASS_DIR}/include
  	#${CUTLASS_DIR}/tools/util/include
)

link_directories(/usr/local/cuda/lib64)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS} -Wall -g")

# You only change in following ().
# You need to include add.cu &pybind_connection.cpp, and build by .so(SHARED) format.
cuda_add_library(gemm_kernel_lib SHARED
	gemm.cu
	pybind_connection.cpp
)

target_link_libraries(gemm_kernel_lib
	${PYTHON_LIBRARIES}
	cudart
	${TORCH_LIBRARIES}
	${TORCH_PYTHON_LIBRARY}
) 

# add_compile_definitions(INFO=1)
set_target_properties(gemm_kernel_lib PROPERTIES PREFIX "")
# set_property(TARGET gpu_library PROPERTY CXX_STANDARD 17)
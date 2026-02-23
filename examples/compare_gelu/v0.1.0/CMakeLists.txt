# https://github.com/PWhiddy/pybind11-cuda/tree/master
# https://github.com/torstem/demo-cuda-pybind11/blob/master/CMakeLists.txt
# https://qiita.com/koba-jon/items/2b15865f5b4c0c9fbbf7
cmake_minimum_required(VERSION 3.12)

project(torch_custom_kernel)
set(CMAKE_CXX_STANDARD 17)
find_package(CUDA REQUIRED)
find_package(PythonInterp 3.10 REQUIRED)

# set(PYTHON_INCLUDE_DIRS /usr/include/.venv/bin/)
# refs:https://qiita.com/mitsu48/items/fc4e1779be0cfe14091d
find_package(PythonLibs 3.10 REQUIRED)
# find_package(Python COMPONENTS Interpreter Development)
include_directories(${PYTHON_INCLUDE_DIRS})
find_package(Torch REQUIRED)
# https://github.com/pytorch/pytorch/issues/108041#issuecomment-1753895665
find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

# if (CUTLASS_DIR)
#   message(STATUS "Using CUTLASS specified at ${CUTLASS_DIR}.")
#   list(APPEND CMAKE_PREFIX_PATH ${CUTLASS_DIR})
# endif()

# find_package(NvidiaCutlass 2.0 REQUIRED)
# set(CUTLASS_DIR "${CMAKE_SOURCE_DIR}/cutlass")

# message(STATUS "CUTLASS: ${NvidiaCutlass_DIR}")

message("TORCH_INSTALL_PREFIX value is: " "${TORCH_INSTALL_PREFIX}")
message("TORCH_LIBRARIES value is: " "${TORCH_INSTALL_PREFIX}")
message("TORCH_PYTHON_LIBRARY value is: " "${TORCH_PYTHON_LIBRARY}")
message("PYTHON_INCLUDE_DIRS value is: " "${PYTHON_INCLUDE_DIRS}")

include_directories(
    ${PYTHON_INCLUDE_DIRS}
    # ./pybind11/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    # ${CUTLASS_DIR}/include
  	#${CUTLASS_DIR}/tools/util/include
    )

link_directories(
    /usr/local/cuda/lib64
    )

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS} -Wall -g")

cuda_add_library(torch_custom_kernel SHARED
  activation.cu
  # add.cu 
  #matmul.cu
  #matmul_cublas.cu
  # matmul_cutlass.cu
  # linear.cpp/
  # fp32_math.cu
  # pybind_connection.cpp
  # optimizer.cu
  # nn.cu
  # embedding.cu
  # sdpa.cu
  # utility.cpp
  )

target_link_libraries(torch_custom_kernel
  ${PYTHON_LIBRARIES}
  cudart
  ${TORCH_LIBRARIES}
  ${TORCH_PYTHON_LIBRARY}
  )

# add_compile_definitions(DEBUG=1)
set_target_properties(torch_custom_kernel PROPERTIES PREFIX "")
# target_compile_options(torch_custom_kernel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-keep>)

# set_property(TARGET gpu_library  PROPERTY CXX_STANDARD 17)

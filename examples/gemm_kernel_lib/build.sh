#!/bin/bash

source ../../.venv/bin/activate

mkdir -p build
cd build

export _GLIBCXX_USE_CXX11_ABI=1
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake .. -DCMAKE_BUILD_TYPE=Release \
	-DCUTLASS_NVCC_ARCHS=89 \
	-DCMAKE_CUDA_ARCHITECTURES=89 \
	-DCMAKE_PREFIX_PATH=$PWD/../libtorch \
	-DCMAKE_CXX_FLAGS="-std=c++17"

make
cd ../../
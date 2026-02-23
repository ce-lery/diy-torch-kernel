#!/bin/bash

source ../../../.venv/bin/activate

mkdir -p build
cd build

export _GLIBCXX_USE_CXX11_ABI=1
export CMAKE_POLICY_VERSION_MINIMUM=3.5
cmake .. -DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_CUDA_ARCHITECTURES=89 \
	-DCMAKE_PREFIX_PATH=$PWD/../libtorch \
	-DCMAKE_CXX_FLAGS="-std=c++17" \
	-DCUDA_NVCC_FLAGS="-keep"
	# -DCMAKE_CUDA_FLAGS="-keep"

make
# make VERBOSE=1 2>&1 | tee tmp.log


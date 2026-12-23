#!/bin/bash

source ../../../.venv/bin/activate

mkdir -p build
cd build

export _GLIBCXX_USE_CXX11_ABI=1
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export CUDACXX=/usr/local/cuda/bin/nvcc
# RTX 5090 (sm_120). torch selects nvcc -gencode from this.
export TORCH_CUDA_ARCH_LIST="12.0"

# libtorch(2.6.0+cu124) cannot be used with CUDA 13, so torch in .venv is used (same as scripts/build.sh).
# -keep saves the intermediate files (.ptx) of nvcc.
cmake .. -DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_CUDA_ARCHITECTURES=120 \
	-DCMAKE_PREFIX_PATH=$(python -c "import torch;print(torch.utils.cmake_prefix_path)") \
	-DUSE_SYSTEM_NVTX=ON \
	-Dnvtx3_dir=/usr/local/cuda/include \
	-DPYTHON_EXECUTABLE=$(python -c "import sys;print(sys.executable)") \
	-DPYTHON_INCLUDE_DIR=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])") \
	-DPYTHON_LIBRARY=$(python -c "import sysconfig,os;print(os.path.join(sysconfig.get_config_var('LIBDIR'),sysconfig.get_config_var('LDLIBRARY')))") \
	-DCMAKE_CXX_FLAGS="-std=c++17" \
	-DCUDA_NVCC_FLAGS="-keep"

make

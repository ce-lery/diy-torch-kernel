#! /bin/bash

# set log
mkdir -p results/log/$(basename "$0" .sh)
log=results/log/$(basename "$0" .sh)/$(date +%Y%m%d_%H%M%S).log
exec &> >(tee -a $log)
set -x


if [ ! -d diy-torch-kernel ]; then
    git clone https://github.com/ce-lery/diy-torch-kernel.git
fi

cd diy-torch-kernel
git checkout -b v0.1.0 refs/tags/v0.1.0

# v0.1.0 requires torch 2.6.0 (scripts/install.sh, scripts/build.sh and `uv sync`), but it does not support
# RTX 5090 (sm_120), and libtorch 2.6.0 cannot be built with CUDA 13 (nvToolsExt was removed).
# So torch 2.7.1+cu128 is installed in .venv instead, and the source is built with it. The source of v0.1.0 is not changed.
# bash scripts/install.sh
# bash scripts/build.sh

# pybind11 (same as scripts/install.sh)
if [ ! -d src/pybind11 ]; then
    git clone https://github.com/pybind/pybind11.git src/pybind11
    git -C src/pybind11 checkout v2.13.6
fi

# python environment: dependencies of pyproject.toml, except that torch==2.6.0 is replaced with torch==2.7.1+cu128
uv venv -p 3.10 --allow-existing .venv
uv pip install -p .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -p .venv/bin/python matplotlib numpy pybind11 pytest scikit-learn scipy sentencepiece setuptools tiktoken tqdm
source .venv/bin/activate

# build (same as scripts/build.sh, except for CMAKE_PREFIX_PATH, USE_SYSTEM_NVTX and the python paths)
cd src
mkdir -p build
cd build
export _GLIBCXX_USE_CXX11_ABI=1
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake  .. -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_ARCHITECTURES=89 \
          -DCMAKE_PREFIX_PATH=$(python -c "import torch;print(torch.utils.cmake_prefix_path)") \
          -DUSE_SYSTEM_NVTX=ON \
          -DPYTHON_EXECUTABLE=$(python -c "import sys;print(sys.executable)") \
          -DPYTHON_INCLUDE_DIR=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])") \
          -DPYTHON_LIBRARY=$(python -c "import sysconfig,os;print(os.path.join(sysconfig.get_config_var('LIBDIR'),sysconfig.get_config_var('LDLIBRARY')))") \
          -DCMAKE_CXX_FLAGS="-std=c++17"
make
cd ../../

# check the build
python -m pytest tests/python -q

set +x

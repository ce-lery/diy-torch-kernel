# README

## Overview

Copy from [00_basic_gemm](https://github.com/NVIDIA/cutlass/tree/main/examples/00_basic_gemm).


## Getting Started

install 

```bash
cd examples/cutlass_basic_gemm

# wget https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.3.5.tar.gz
# tar -xzf v4.3.5.tar.gz
# mv cutlass-4.3.5/include/cutlass ./
# rm -rf cutlass-4.3.5 v4.3.5.tar.gz
git clone https://github.com/NVIDIA/cutlass.git
cd cutlass
git checkout -b v4.3.5 refs/tags/v4.3.5

# which nvcc
# https://docs.nvidia.com/cutlass/latest/media/docs/cpp/quickstart.html
export CUDACXX=/usr/local/cuda/bin/nvcc
mkdir build && cd build
cmake .. -DCUTLASS_NVCC_ARCHS=89 

# make cutlass_profiler -j12
cd ../../
```

run

```bash
cd basic_gemm
bash build.sh

./build/example
# Passed.
```
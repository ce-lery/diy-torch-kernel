#! /bin/bash
# Measure torch_custom v0.2.0 before the speed-up in the article (commit 13d361e, the parent of a577bb0) with nsys.
# The source is checked out to results/v0.2.0_before_src by git worktree, and built with the torch in ../../.venv.
# The result is saved as results/perf_speed_custom_v0.2.0_before.{nsys-rep,sqlite}.

set -ex

COMMIT=${1:-13d361e}
ROOT=$(cd ../.. && pwd)
SRC=$PWD/results/v0.2.0_before_src

# check out the source (cutlass and pybind11 are not tracked by git, so they are linked)
if [ ! -d "$SRC" ]; then
    git -C "$ROOT" worktree add --detach "$SRC" "$COMMIT"
    ln -s "$ROOT/src/cutlass" "$SRC/src/cutlass"
    ln -s "$ROOT/src/pybind11" "$SRC/src/pybind11"
fi

# build (same options as scripts/build.sh)
source "$ROOT/.venv/bin/activate"
export _GLIBCXX_USE_CXX11_ABI=1
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export CUDACXX=/usr/local/cuda/bin/nvcc
export TORCH_CUDA_ARCH_LIST="12.0"
mkdir -p "$SRC/src/build"
cd "$SRC/src/build"
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DCUTLASS_NVCC_ARCHS=120 \
         -DCMAKE_CUDA_ARCHITECTURES=120 \
         -DCMAKE_PREFIX_PATH=$(python -c "import torch;print(torch.utils.cmake_prefix_path)") \
         -DUSE_SYSTEM_NVTX=ON \
         -Dnvtx3_dir=/usr/local/cuda/include \
         -DPYTHON_EXECUTABLE=$(python -c "import sys;print(sys.executable)") \
         -DPYTHON_INCLUDE_DIR=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])") \
         -DPYTHON_LIBRARY=$(python -c "import sysconfig,os;print(os.path.join(sysconfig.get_config_var('LIBDIR'),sysconfig.get_config_var('LDLIBRARY')))") \
         -DCMAKE_CXX_FLAGS="-std=c++17"
make
cd -

# measure: perf_gpt2.py of this directory is run in the checked out directory,
# so that "../../src/build" and "../../torch_custom" point to the old source
export CUDA_LAUNCH_BLOCKING=1
OUT=$PWD/results/perf_speed_custom_v0.2.0_before
cd "$SRC/examples/perf_speedup"
nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o "$OUT" -f true -x true --export=sqlite \
python "$ROOT/examples/perf_speedup/perf_gpt2.py" --condition="custom"
cd -

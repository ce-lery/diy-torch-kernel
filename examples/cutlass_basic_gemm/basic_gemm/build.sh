
# Please run "bash scripts/build.sh"
#c++ -O3 -Wall -shared -std=c++11 -fPIC `uv run python3 -m pybind11 --includes` mylibs.cpp -o mylibs`uv run python3-config --extension-suffix`
#c++ -O3 -Wall -shared -std=c++11 -fPIC $(python3 -m pybind11 --includes) mylibs.cpp -o mylibs$(python3 -m pybind11 --extension-suffix)

# uv sync
# source .venv/bin/activate


# cd src

mkdir -p build
cd build

# https://pytorch.org/cppdocs/installing.html#:~:text=PyTorch%20%E3%81%8C%20conda%20%E3%81%BE%E3%81%9F%E3%81%AF%20pip%20%E7%B5%8C%E7%94%B1%E3%81%A7%E3%82%A4%E3%83%B3%E3%82%B9%E3%83%88%E3%83%BC%E3%83%AB%E3%81%95%E3%82%8C%E3%81%9F%E5%A0%B4%E5%90%88%E3%80%81CMAKE_PREFIX_PATH%E3%81%AFtorch.utils.cmake_prefix_path%E5%A4%89%E6%95%B0%E3%82%92%E4%BD%BF%E7%94%A8%E3%81%97%E3%81%A6%E7%85%A7%E4%BC%9A%E3%81%A7%E3%81%8D%E3%81%BE%E3%81%99
# export _GLIBCXX_USE_CXX11_ABI=1
# export CMAKE_POLICY_VERSION_MINIMUM=3.5

# cmake  .. -DCMAKE_BUILD_TYPE=Release \
#           -DCMAKE_CUDA_ARCHITECTURES=89 \
#           -DCMAKE_PREFIX_PATH=$PWD/../libtorch \
#           -DCMAKE_CXX_FLAGS="-std=c++17"  
#         #   -DCMAKE_PREFIX_PATH=$PWD/../pytorch/torch/share/cmake \
#           # -DCMAKE_PREFIX_PATH=$PWD/../../../.venv/lib/python3.11/site-packages/torch/share/cmake \
export CUDACXX=/usr/local/cuda/bin/nvcc
# export _GLIBCXX_USE_CXX11_ABI=1
# export CMAKE_POLICY_VERSION_MINIMUM=3.5
cmake .. -DCUTLASS_NVCC_ARCHS=89 \
         -DCUTLASS_ENABLE_TESTS=OFF \
         -DCUTLASS_UNITY_BUILD_ENABLED=ON \
         -DCMAKE_CXX_FLAGS="-std=c++17"         # compiles for NVIDIA Hopper GPU architecture

make
#cp mylibs.cpython-311-x86_64-linux-gnu.so ../
#export PYTHONPATH="$PWD:$PYTHONPATH"
cd ../../

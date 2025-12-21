#! /bin/bash

# Please run "bash scripts/install.sh"

cd src
git clone https://github.com/pybind/pybind11.git
cd pybind11
git checkout v2.13.6
cd ../

# uv add torch==2.6.0
# uv pip install torch==2.6.0
# bash scripts/install_torchvision.sh
# bash scripts/install_torch.sh
# bash scripts/install_spdlog.sh

#refer:https://pytorch.org/get-started/locally/
# wget https://download.pytorch.org/libtorch/cu124/libtorch-cxx11-abi-shared-with-deps-2.6.0%2Bcu124.zip
# unzip libtorch-cxx11-abi-shared-with-deps-2.6.0+cu124.zip
wget https://download.pytorch.org/libtorch/cu124/libtorch-shared-with-deps-2.6.0%2Bcu124.zip
unzip libtorch-shared-with-deps-2.6.0+cu124
cd ../

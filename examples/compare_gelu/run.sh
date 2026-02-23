#!/bin/bash

cd v0.1.0
bash install.sh
bash build.sh

cd ../

cd v0.2.0
bash install.sh
bash build.sh

cd ../

# Please refer following files.
# - v0.1.0/build/CMakeFiles/torch_custom_kernel.dir/activation.ptx
# - v0.2.0/build/CMakeFiles/torch_custom_kernel.dir/activation.ptx
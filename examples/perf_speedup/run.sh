#! /bin/bash

# set log
mkdir -p results/log/$(basename "$0" .sh)
log=results/log/$(basename "$0" .sh)/$(date +%Y%m%d_%H%M%S).log
exec &> >(tee -a $log)
set -x

export CUDA_LAUNCH_BLOCKING=1

# ref:https://dev-discuss.pytorch.org/t/using-nsight-systems-to-profile-gpu-workload/59
source ./diy-torch-kernel/.venv/bin/activate
# cd diy-torch-kernel/

# CAUTION: in this case, `./diy-torch-kernel/.venv` is used.
nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o results/perf_speed_custom_v0.1.0 -f true -x true --export=sqlite \
python perf_gpt2.py --condition="custom_v0.1.0"
deactivate

nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o results/perf_speed_custom -f true -x true --export=sqlite \
uv run python perf_gpt2.py --condition="custom"

nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o results/perf_speed_torch -f true -x true --export=sqlite \
uv run python perf_gpt2.py --condition="torch"

chmod 777 results
cd results
chmod 777 perf_speed_*
cd -

set +x
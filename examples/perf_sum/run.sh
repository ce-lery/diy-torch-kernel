#! /bin/bash

# set log
mkdir -p results/log/$(basename "$0" .sh)
log=results/log/$(basename "$0" .sh)/$(date +%Y%m%d_%H%M%S).log
exec &> >(tee -a $log)
set -x

# please run "cd example/fp8_linear; bash run.sh"
mkdir -p ./results/

export CUDA_LAUNCH_BLOCKING=1

# ref:https://dev-discuss.pytorch.org/t/using-nsight-systems-to-profile-gpu-workload/59

# warmup
uv run python perf_sum.py  --condition="sum_columnwise"


nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o results/nsight_sum_column -f true -x true --export=sqlite \
uv run python perf_sum.py  --condition="sum_columnwise"

nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o results/nsight_sum_row -f true -x true --export=sqlite \
uv run python perf_sum.py  --condition="sum_rowwise"

nsys profile -w true -t cuda,nvtx,osrt,cudnn,cublas -s cpu -o results/nsight_sum_column_transpose -f true -x true --export=sqlite \
uv run python perf_sum.py  --condition="sum_rowwise_transpose"

chmod 777 results
cd results
chmod 777 nsight_*
cd -

set -x
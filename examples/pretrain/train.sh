#! /bin/bash

# set log
mkdir -p results/log/$(basename "$0" .sh)
log=results/log/$(basename "$0" .sh)/$(date +%Y%m%d_%H%M%S).log
exec &> >(tee -a $log)
set -x

# set parameters
export TOKENIZERS_PARALLELISM=false
#refer: https://zenn.dev/bilzard/scraps/5b00b74984831f
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# NOTE: for debug. To perform up, please remove here.
# export CUDA_LAUNCH_BLOCKING=1


mkdir -p ./results/train/

# intialize process counter
SECONDS=0

# ------------------------------------------
#   train
# ------------------------------------------
cd ../../
uv run python train_custom.py \


time=$SECONDS
echo "process_time: $time sec"

# deactivate

set +x
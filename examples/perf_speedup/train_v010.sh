#! /bin/bash
# Measure the training speed and VRAM of torch_custom v0.1.0 (train_custom.py) for the table in the introduction of the article.
# Please run install_v010.sh before this script.
# usage: bash train_v010.sh [seconds to run train_custom.py (default: 600)]

# set log
mkdir -p results/log/$(basename "$0" .sh)
log=$PWD/results/log/$(basename "$0" .sh)/$(date +%Y%m%d_%H%M%S).log
exec &> >(tee -a $log)
set -x

DURATION=${1:-600}

# `uv run` in the scripts of v0.1.0 would sync .venv to torch 2.6.0 (pyproject.toml), which does not support RTX 5090.
export UV_NO_SYNC=1

cd diy-torch-kernel

# download the dataset and create the tokenizer by the scripts of v0.1.0
cd examples/pretrain
if [ ! -f results/dataset/wiki.jsonl ]; then
    bash dataset.sh
fi
if [ ! -f results/tokenizer/spm.model ]; then
    bash tokenizer.sh
fi
cd ../..

# train_custom.py of v0.1.0 reads examples/pretrain_gpt2_ja/results/tokenizer, but the scripts above create examples/pretrain/results
mkdir -p examples/pretrain_gpt2_ja
ln -sfn ../pretrain/results examples/pretrain_gpt2_ja/results


uv run python train_custom.py 

set +x

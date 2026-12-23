# diy-torch-kenel

## Overview

This repository is self-made torch cuda kernel library.  
If you interested in the details of this repository, please refer [here](https://zenn.dev/selllous/articles/diy_llm_kernel).

## Getting Started

### Creating diy-kernel's Shared Library

Create environment. 

```bash
git clone https://github.com/ce-lery/diy-torch-kernel.git
cd diy-torch-kernel
docker compose build
docker compose run kernel_diy
```

Install libtorch and other tools.

```bash
# uv python install 3.10
uv sync
bash scripts/install.sh
```

Build diy-kernel.

```bash
bash scripts/build.sh
```

### Run Training by Python

Please run as follows.

```bash
cd exampels/pretrain
bash dataset.sh
bash tokenizer.sh
bash train.sh
```


## Test

<!-- cuda+cpp

```bash
bash scripts/test.sh
``` -->

Please run as follows.

```bash
uv sync
uv run pytest tests/python -v
# If you want to output, you run "uv run pytest --log-cli-level=INFO tests/python -v"
# If you want to output with DEBUG level, you run "uv run pytest --log-cli-level=DEBUG tests/python -v"  
```


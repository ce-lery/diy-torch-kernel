# diy-torch-kenel

## Overview

**TBD**


## Getting Started

Create environment. 

```bash
git clone https://github.com/ce-lery/gpt-cuda-kernel-diy.git
cd gpt-cuda-kernel-diy
docker compose build
docker compose run kernel_diy
```

Installing.

```bash
uv python install 3.10
uv sync
bash scripts/install.sh
```

Build.
```bash
bash scripts/build.sh
```

## Test

<!-- cuda+cpp

```bash
bash scripts/test.sh
``` -->

python

```bash
uv sync
uv run pytest tests/python -v
# If you want to output, you run "uv run pytest --log-cli-level=INFO tests -v"
# If you want to output with DEBUG level, you run "uv run pytest --log-cli-level=DEBUG tests -v"  
```
S
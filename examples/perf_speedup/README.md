# README

## Overview

In this sample, comparing gpt training speed between torch, torch_custom(v0.1.0), and torch_custom(latest version).

Please run as follows.


## Usage

Please install nsight-system-cli.

```bash
# In this case, current directory is diy-torch-kernel.
cd scripts
bash install_nsys.sh
```

Please install & build torch_custom(v0.1.0).

```bash
cd examples/perf_speedup
bash install_v010.sh
```

Then, please run as follows for measuring performance.

```bash
bash run.sh
```

After running, the merasuring results is created in `perf_speedup/results`.

To summarize the results (GPU kernel time, GEMM time, per-kernel time, cudaMalloc/cudaFree calls), please run as follows.

```bash
python summarize_nsys.py
# show only the kernels whose name contains the given string
python summarize_nsys.py --kernel Softmax --kernel Embedding
```

To compare only `optimizer.step()` between `torch.optim.AdamW` (foreach / fused / for-loop) and torch_custom AdamW, please run as follows.

```bash
uv run python bench_adamw.py
```

To measure the GPU memory (`torch.cuda.memory_allocated()`) at each phase of a training step, please run as follows.
With `--release`, `y_pred` and `loss` are deleted at the end of each iteration (without it, they are kept until the next iteration like `perf_gpt2.py`).

```bash
uv run python bench_memory.py --condition=torch
uv run python bench_memory.py --condition=custom
uv run python bench_memory.py --condition=custom --release
```

To measure the training speed and VRAM of torch_custom v0.1.0 (`train_custom.py`) for the table in the introduction of the article, please run as follows after `install_v010.sh`.
The dataset and the tokenizer are created in `diy-torch-kernel` by the scripts of v0.1.0, and `train_custom.py` is run for 600 seconds after training starts.

```bash
bash train_v010.sh 600
```

To measure torch_custom v0.2.0 before the speed-up in the article (commit 13d361e, the parent of a577bb0), please run as follows.
The source is checked out to `results/v0.2.0_before_src`, and the result is saved as `results/perf_speed_custom_v0.2.0_before.sqlite`.

```bash
bash run_v020_before.sh
```

Please open the `*.nsys-rep` file by `NVIDIA Nsight Systems`. For example, `*.nsys-rep`is here.  

> [!tip]
> `NVIDIA Nsight Systems` is install from [hre]().
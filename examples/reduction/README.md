# add_kernel_lib

## Getting Started

```bash
# cd in this directory
cd examples/add_kernel_lib
# install pybind & libtorch
bash install.sh
# build .so format library
bash build.sh
```

```bash
uv run python add.py

# output example
# a: tensor([3., 4.], device='cuda:0')
# b: tensor([2., 3.], device='cuda:0')
# a+b = tensor([5., 7.], device='cuda:0')
```
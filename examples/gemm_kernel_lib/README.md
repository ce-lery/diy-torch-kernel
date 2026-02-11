# add_kernel_lib

## Getting Started

```bash
# cd in this directory
cd examples/gemm_kernel_lib
# install pybind & libtorch
bash install.sh
# build .so format library
bash build.sh
```

```bash
uv run python gemm.py

#a@b = tensor([[  2.8724,   7.0650,  -1.5469,  -2.7767,  -0.4018],
#        [ -5.7355,  -0.1615,   2.6819,  -1.6630,   8.2494],
#        [ -6.5255,  -2.4681,   3.9815,  -1.7272,   1.1582],
#        [  1.9466,  -3.2251, -12.8172,  -2.6076,  -3.7192]], device='cuda:0')
#(cutlass_gemm)a@b = tensor([[  2.8724,   7.0650,  -1.5469,  -2.7767,  -0.4018],
#        [ -5.7355,  -0.1615,   2.6819,  -1.6630,   8.2494],
#        [ -6.5255,  -2.4681,   3.9815,  -1.7272,   1.1582],
#        [  1.9466,  -3.2251, -12.8172,  -2.6076,  -3.7192]], device='cuda:0')
```
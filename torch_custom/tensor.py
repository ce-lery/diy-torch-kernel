import sys
sys.path.append('src/build')

import torch
import torch.nn as nn
from torch import Tensor
import math
from torch.nn import functional as F, init
import time
from typing import Any, Optional, Tuple
from torch_custom_kernel import add_forward,sum_batchwise

# from diy_torch_kernel import (fp8_add_forward, fp8_add_e5m2_cpp, fp8_sum_batchwise_e5m2)

# class _view(torch.autograd.Function):
#     """
#     Refs:
# 	https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py#L152
#     """
#     @staticmethod
#     def forward(
#         ctx,
#         x: torch.Tensor,
#         shape: torch.Size
#         #chain_weight: torch.Tensor
#     ):
#         print("fp8_view_forward")
#         assert  (torch.all(~(torch.isnan(x.data)))), "`nan` is included."

#         chain_weight = nn.Parameter(torch.randn(1))
#         ctx.save_for_backward( chain_weight)
#         ctx.shape = x.shape
#         # print("ctx.shape:",x.shape)

#         # NOTE: we have to .T before .to(input.dtype) for torch.compile() mixed matmul to work
#         x = x.contiguous()
#         x = x.view(shape)

#         return x

#     @staticmethod
#     def backward(ctx, dout):
#         print("fp8_view_backward")
#         assert  (torch.all(~(torch.isnan(dout.data)))), "`nan` is included."

#         chain_weight = ctx.saved_tensors

#         dout = dout.to(torch.float8_e5m2)

#         dout = dout.contiguous()
#         dx = dout.view(ctx.shape)
#         # print(dx.shape)

#         # the number of returns are same as forward argumnets number
#         return dx, None #, None

# view = _view.apply

# class _transpose(torch.autograd.Function):
#     """
#     Refs:
# 	https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py#L152
#     """
#     @staticmethod
#     def forward(
#         ctx,
#         x: torch.Tensor,
#         dim0: int,
#         dim1: int
#         #chain_weight: torch.Tensor
#     ):
#         print("transpose_forward")
#         assert  (torch.all(~(torch.isnan(x.data)))), "`nan` is included."

#         chain_weight = nn.Parameter(torch.randn(1))
#         ctx.save_for_backward(chain_weight)
#         ctx.dim0 = dim0
#         ctx.dim1 = dim1
#         # print("ctx.shape:",x.shape)

#         # NOTE: we have to .T before .to(input.dtype) for torch.compile() mixed matmul to work
#         x = x.transpose(dim0,dim1)
#         x = x.contiguous()

#         return x

#     @staticmethod
#     def backward(ctx, dout):
#         print("transpose_backward")
#         assert  (torch.all(~(torch.isnan(dout.data)))), "`nan` is included."

#         chain_weight = ctx.saved_tensors

#         dout = dout.to(torch.float8_e5m2)

#         dx = dout.transpose(ctx.dim0, ctx.dim1)
#         dx = dx.contiguous()
#         # print("dx.shape:",dx.shape)

#         # the number of returns are same as forward argumnets number
#         return dx, None, None #, None

# transpose = _transpose.apply

class _split(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        split_size_or_sections,
        dim: int
    ):
        ctx.origin_size = x.size(dim)
        ctx.dim = dim

        out = {}
        out = x.split(split_size_or_sections, dim)
        return out

    @staticmethod
    def backward(ctx, *dout):
        for dout_i in dout:
            dout_i = dout_i.to(torch.float32)

        dx = torch.cat(dout, ctx.dim)
        dx = dx.contiguous()
        # the number of returns are same as forward argumnets number
        return dx, None, None #, None

split = _split.apply

class _fork(torch.autograd.Function):
    """Create fork node """
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor
    ):
        return x, x

    @staticmethod
    def backward(ctx, dout1, dout2):
        dx = add(dout1, dout2)
        # the number of returns are same as forward argumnets number
        return dx

fork = _fork.apply

class _add(torch.autograd.Function):
    """add tensor """
    @staticmethod
    def forward(
        ctx,
        x1: torch.Tensor,
        x2: torch.Tensor
    ):
        out = add_forward(x1, x2)
        return out

    @staticmethod
    def backward(ctx, dout):
        dout = dout.to(torch.float32)
        return dout, dout

add = _add.apply

class _spy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dx: torch.Tensor
    ):
        ctx.dx = dx
        return x

    @staticmethod
    def backward(ctx, dout):
        ctx.dx.data = dout.data
        return dout,None

spy = _spy.apply

class _batch_expand(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dim0: int
    ):
        ctx.dim0 = dim0
        x = x.expand(dim0,-1,-1)
        return x

    @staticmethod
    def backward(ctx, dout):
        dout = dout.to(torch.float32)

        dx = sum_batchwise(dout)
        dx = dx.unsqueeze(0)

        # the number of returns are same as forward argumnets number
        return dx, None #, None

batch_expand = _batch_expand.apply
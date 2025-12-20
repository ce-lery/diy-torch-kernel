import sys
sys.path.append('src/build')

import torch
from torch_custom_kernel import (sum_forward, sum_backward)

import torch.nn as nn
from torch import Tensor
import math
from torch.nn import functional as F, init
import time 


class Sum(nn.Module):
    def __init__(self, debug=False):
        super(Sum, self).__init__()
        # set the weight for connecting calculate graph
        self.chain_weight = nn.Parameter(torch.randn(1))
        self.debug = debug
        self.dx=None
        if self.debug:
            self.dx = torch.Tensor()

    def to(self, device):
        return self

    def forward(self, x):
        if x.dtype != torch.float32:
            raise ValueError()

        sum = _Sum.apply
        return sum(x, self.chain_weight, self.dx, self.debug)

class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        chain_weight: torch.Tensor,
        dx:torch.Tensor,
        debug:bool = False,
    ):
        ctx.save_for_backward(chain_weight)
        ctx.dx = dx
        ctx.debug = debug
        ctx.x = x

        out = sum_forward(x)
        return out

    @staticmethod
    def backward(ctx, dout):
 
        chain_weight = ctx.saved_tensors
        dx = sum_backward(dout, ctx.x)

        if ctx.debug:
            ctx.dx.data = dx.to(torch.float32)

        # the number of returns are same as forward argumnets number
        return dx, None, None, None
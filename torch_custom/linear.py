import sys
sys.path.append('src/build')

import torch

from torch_custom_kernel import linear_forward,linear_backward

import torch.nn as nn
from typing import Any, Optional, Tuple
from torch import Tensor
import math
from torch.nn import functional as F, init
import time

class Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(Linear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(
            torch.empty((out_features, in_features))
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features,))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        linear = _Linear.apply
        return linear(input, self.weight, self.bias)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None
    ):
        # save_for_backward() releases the saved tensors after backward (ctx attributes are kept until the graph is freed)
        ctx.save_for_backward(input, weight)
        ctx.has_bias = bias is not None

        out = linear_forward(input, weight.data, bias.data if bias is not None else None)

        return out

    @staticmethod
    def backward(ctx, dout):
        x, weight = ctx.saved_tensors
        output_mask = [1, 1, 1 if ctx.has_bias else 0]
        dout = dout.to(torch.float32)
        dx, dweight, dbias = linear_backward(x.data, dout, weight.data, output_mask)
        # the gradients of the parameters are returned (not assigned to .grad),
        # so that autograd accumulates them (e.g. for the tied weight of lm_head and token embedding)
        # the number of returns are same as forward argumnets number
        return dx, dweight, (dbias if ctx.has_bias else None)


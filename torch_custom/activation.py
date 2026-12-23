import sys
sys.path.append('src/build')

import torch

from torch_custom_kernel import gelu_forward, gelu_backward

import torch.nn as nn
from typing import Any, Optional, Tuple
from torch import Tensor
import math
from torch.nn import functional as F, init
import time

class Gelu(nn.Module):
    """Self-made GELU function

    Refs:
        https://pytorch.org/docs/stable/generated/torch.nn.GELU.html
        https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/activation.py#L698
    """
    def __init__(self, approximate: str = "none") -> None:
        super(Gelu, self).__init__()
        self.approximate = None

    def forward(self, input: Tensor) -> Tensor:

        gelu = _gelu.apply
        return gelu(input)

    def extra_repr(self) -> str:
        return f"approximate={repr(self.approximate)}"


class _gelu(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
    ):
        ctx.save_for_backward(input)
        out = gelu_forward(input)
        return out

    @staticmethod
    def backward(ctx, dout):
        dout = dout.to(torch.float32)
        input, = ctx.saved_tensors
        grad_input = gelu_backward(dout, input)

        # The return value is adjusted to the number of arguments of forward.
        return grad_input, None
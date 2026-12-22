import sys
sys.path.append('src/build')

import torch
from torch_custom_kernel import (mse_loss_forward, mse_loss_backward, 
                              cross_entropy_loss_forward, cross_entropy_loss_backward,
                              dropout_forward, dropout_backward,
                              dyt_forward, dyt_backward, 
                              sdpa_forward, sdpa_backward
                              )

import torch.nn as nn
from torch import Tensor
import math
from torch.nn import functional as F, init
import time 
from typing import Any, Optional, Tuple


class MseLoss(nn.Module):
    def __init__(self):
        super(MseLoss, self).__init__()

    def forward(self, input, target):
        fp8_mse_loss = _MseLoss.apply
        return fp8_mse_loss(input, target)

class _MseLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        target: torch.Tensor,
    ):
        ctx.save_for_backward(input, target)
        out = mse_loss_forward(input.data, target)
        return out

    @staticmethod
    def backward(ctx, dout):
        input, target = ctx.saved_tensors

        dout = dout.to(torch.float32)
        dinput, dtarget = mse_loss_backward(input.data, target, dout)
        # the number of returns are same as forward argumnets number
        return dinput, None #, None


class _CrossEntropyLoss(torch.autograd.Function):
    """
    Refs:
	https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py#L152
    """
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        target: torch.Tensor,
        ignore_index:int = -100
    ):
        if input.dtype != torch.float32:
            raise ValueError()
        if target.dtype != torch.int32:
            raise ValueError()

        ctx.save_for_backward(input,target)
        ctx.ignore_index = ignore_index
        out = cross_entropy_loss_forward(input.data, target, ignore_index)
        return out

    @staticmethod
    def backward(ctx, dout):
        input,target = ctx.saved_tensors
        dx = cross_entropy_loss_backward(input.data, target, ctx.ignore_index)

        # the number of returns are same as forward argumnets number
        return dx, None, None

cross_entropy = _CrossEntropyLoss.apply


class Dropout(nn.Module):
    def __init__(self, p, seed, debug=False):
        super(Dropout, self).__init__()
        self.p = p
        self.seed = seed
        self.debug = debug
        self.offset = 0

        self.dx = None

        if self.debug:
            self.dx = torch.Tensor()

    def forward(self, x):
        if x.dtype != torch.float32:
            raise ValueError()

        mask = torch.zeros_like(x, dtype=torch.float32)
        dropout = _Dropout.apply
        self.offset += 1
        return dropout(x, mask, self.p, self.training, self.seed, self.debug, self.dx, self.offset)

class _Dropout(torch.autograd.Function):
    """
    Refs:
	https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py#L152
    """
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        mask: torch.Tensor,
        dropout_ratio:float,
        train:bool,
        seed:int,
        debug:bool = False,
        dx:torch.Tensor = None,
        offset:int = 0
    ):
        ctx.debug = debug
        ctx.mask = mask
        ctx.dx = dx
        ctx.dropout_ratio = dropout_ratio
        out = dropout_forward(x, mask, dropout_ratio, train, seed, offset)
        return out

    @staticmethod
    def backward(ctx, dout):
        dout = dout.to(torch.float32)
        dx = dropout_backward(dout, ctx.mask, ctx.dropout_ratio)
        if ctx.debug:
            ctx.dx.data = dx.data
        return dx, None, None, None, None, None, None, None

class Dyt(nn.Module):
    def __init__(self, num_features, alpha_init_value=0.5, debug=False):
        super(Dyt, self).__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value).to(torch.float32)
        self.weight = nn.Parameter(torch.ones(num_features)).to(torch.float32)
        self.bias = nn.Parameter(torch.zeros(num_features)).to(torch.float32)

        # for pytest
        self.debug = debug
        self.dx = None
        if self.debug:
            self.dx = torch.Tensor()


    def forward(self, x):
        if x.dtype != torch.float32:
            raise ValueError()

        dyt = _Dyt.apply
        return dyt(x, 
                   self.alpha, 
                   self.weight, 
                   self.bias, 
                   self.debug,
                   self.dx)
    
class _Dyt(torch.autograd.Function):
    """
    Refs:
	https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py#L152
    """
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        alpha: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        debug:bool = False,
        dx:torch.Tensor = None
    ):
        ctx.x = x
        ctx.alpha = alpha
        ctx.weight = weight
        ctx.bias = bias
        ctx.debug = debug
        ctx.dx = dx

        out = dyt_forward(x, alpha.data, weight.data, bias.data)
        return out

    @staticmethod
    def backward(ctx, dout):
        dout = dout.to(torch.float32)
        dx, ctx.alpha.grad, ctx.weight.grad, ctx.bias.grad = \
            dyt_backward(ctx.x, ctx.alpha.data, ctx.weight.data, dout)
        
        if ctx.debug:
            ctx.dx.data = dx.to(torch.float32)

        # the number of returns are same as forward argumnets number
        return dx, None, None, None, None, None, None
    
class ScaledDotProductAttention(nn.Module):
    def __init__(self,debug=False):
        super(ScaledDotProductAttention, self).__init__()
        self.debug=debug
        
        self.dq = None
        self.dv = None
        self.dk = None
        self.w = None

        if self.debug:
            self.w = torch.Tensor()
            self.dq = torch.Tensor()
            self.dv = torch.Tensor()
            self.dk = torch.Tensor()

    def forward(self, query, key, value, mask):
        if query.dtype != torch.float32:
            raise ValueError()

        spda = _ScaledDotProductAttention.apply
        return spda(query, 
                    key, 
                    value, 
                    self.w,
                    self.dq, 
                    self.dk, 
                    self.dv, 
                    mask, 
                    self.debug)

class _ScaledDotProductAttention(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        w: torch.Tensor,
        dq:torch.Tensor,
        dk:torch.Tensor,
        dv:torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        debug:bool = False
    ):
        ctx.query = query
        ctx.key = key
        ctx.value = value
        # ctx.w = w
        ctx.mask = mask if mask is not None else None
        ctx.debug = debug
        ctx.dq = dq
        ctx.dv = dv
        ctx.dk = dk

        out,w_ret = sdpa_forward(query.data, 
                                 key.data,
                                 value.data,
                                 mask.data if mask is not None else None)

        if w is not None:
            w.data = w_ret.data
        ctx.w = w_ret
        return out

    @staticmethod
    def backward(ctx, dout):
        dout = dout.to(torch.float32)
        dv, dq, dk = \
            sdpa_backward(dout, 
                          ctx.w.data, 
                          ctx.query.data,
                          ctx.key.data,
                          ctx.value.data,
                          ctx.mask.data if ctx.mask is not None else None)

        if ctx.debug:
            ctx.dq.data = dq.to(torch.float32)
            ctx.dv.data = dv.to(torch.float32)
            ctx.dk.data = dk.to(torch.float32)

        # the number of returns are same as forward argumnets number
        return dq, dk, dv, None, None, None, None, None, None, None

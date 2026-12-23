import sys
sys.path.append('src/build')

import torch

from torch_custom_kernel import adamw_forward,sgd_forward

import torch.nn as nn
from typing import Any, Optional, Tuple
from torch import Tensor
import math
from torch.nn import functional as F, init
import time
from torch.optim import Optimizer
from collections.abc import Iterable
from typing import Any


def unique_params(params):
    """Remove the duplicated parameters (same tensor object), keeping the order."""
    unique = []
    seen = set()
    for p in params:
        if id(p) not in seen:
            seen.add(id(p))
            unique.append(p)
    return unique


class AdamW:
    """AdamW Optimizer

    Refs:
        https://blog.amedama.jp/entry/pytorch-optimizer-adam
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay :float= 1e-2
    ):

        self.param_groups={}
        self.param_groups["lr"] = lr
        self.param_groups["beta1"] = beta1
        self.param_groups["beta2"] = beta2
        self.param_groups["eps"] = eps
        self.param_groups["weight_decay"] = weight_decay

        # A tied parameter (e.g. lm_head.weight and token_embeddings.weight) is updated only once
        params = unique_params(params)
        self.param_groups["params"]=[]
        self.param_groups["params"].extend(params)
        self.state={}
        for i in range(len(params)):
            self.state[i] = {}

    def step(self, closure=None):
        # for group in self.param_groups:
        group = self.param_groups

        beta1 = group["beta1"]
        beta2 = group["beta2"]
        eps = group["eps"]
        lr = group["lr"]
        weight_decay = group["weight_decay"]

        if "beta1_t" not in self.state:
            self.state["beta1_t"] = 1
        self.state["beta1_t"] *= beta1

        if "beta2_t" not in self.state:
            self.state["beta2_t"] = 1
        self.state["beta2_t"] *= beta2

        for i,param in enumerate(group["params"]):
            if param.grad is None:
                continue

            if "m" not in self.state[i]:
                self.state[i]["m"] = torch.zeros_like(param.data, dtype=torch.float32)
            if "v" not in self.state[i]:
                self.state[i]["v"] = torch.zeros_like(param.data, dtype=torch.float32)

            param.data, self.state[i]["m"], self.state[i]["v"] = \
                adamw_forward(
                    param.data,
                    param.grad,
                    self.state[i]["m"],
                    self.state[i]["v"],
                    lr,
                    beta1,
                    beta2,
                    self.state["beta1_t"],
                    self.state["beta2_t"],
                    eps,
                    weight_decay
                )

    def zero_grad(self):
        # the gradients are accumulated by autograd, so they are reset to None (same as torch.optim's default)
        group = self.param_groups

        for i,param in enumerate(group["params"]):
            param.grad = None


class Sgd:

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0,
    ):

        self.param_groups={}
        self.param_groups["lr"] = lr
        self.param_groups["momentum"] = momentum

        # A tied parameter (e.g. lm_head.weight and token_embeddings.weight) is updated only once
        params = unique_params(params)
        self.param_groups["params"]=[]
        self.param_groups["params"].extend(params)
        self.state={}
        for i in range(len(params)):
            self.state[i] = {}

    def step(self, closure=None):
        # for group in self.param_groups:
        group = self.param_groups

        lr = group["lr"]
        momentum = group["momentum"]

        for i,param in enumerate(group["params"]):
            if param.grad is None:
                continue

            if "state" not in self.state[i]:
                if momentum != 0:
                    self.state[i]["state"] = torch.zeros_like(param.data, dtype=torch.float32)
                else:
                    self.state[i]["state"] = torch.zeros(1, dtype=torch.float32).to("cuda")

            param.data, self.state[i]["state"] = \
                sgd_forward(
                    param.data,
                    param.grad,
                    self.state[i]["state"],
                    lr,
                    momentum
                )

    def zero_grad(self):
        # the gradients are accumulated by autograd, so they are reset to None (same as torch.optim's default)
        group = self.param_groups

        for i,param in enumerate(group["params"]):
            param.grad = None

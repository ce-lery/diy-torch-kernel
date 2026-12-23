import sys
sys.path.append('src/build')

import torch

from torch_custom_kernel import embedding_forward,embedding_backward

import torch.nn as nn
from typing import Any, Optional, Tuple
from torch import Tensor
import math
from torch.nn import functional as F, init
import time

class Embedding(nn.Module):
    def __init__(
            self, 
            num_embeddings: int,
            embedding_dim: int,
            padding_idx: Optional[int] = None,
            _weight: Optional[Tensor] = None,
        ) -> None:
        super(Embedding, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        if padding_idx is not None:
            if padding_idx > 0:
                assert (
                    padding_idx < self.num_embeddings
                ), "Padding_idx must be within num_embeddings"
            elif padding_idx < 0:
                assert (
                    padding_idx >= -self.num_embeddings
                ), "Padding_idx must be within num_embeddings"
                padding_idx = self.num_embeddings + padding_idx
        self.padding_idx = padding_idx
        if _weight is None:
            weight_data = torch.empty(num_embeddings, embedding_dim)
            weight_data = self.reset_parameters(weight_data)

            self.weight = nn.Parameter(weight_data.clone())
        else:
            assert list(_weight.shape) == [
                num_embeddings,
                embedding_dim,
            ], "Shape of weight does not match num_embeddings and embedding_dim"
            self.weight = nn.Parameter(_weight)

    def reset_parameters(self,weight) -> None:
        init.normal_(weight)
        weight = self._fill_padding_idx_with_zero(weight)
        return weight

    def _fill_padding_idx_with_zero(self,weight) -> None:
        if self.padding_idx is not None:
            with torch.no_grad():
                weight[self.padding_idx].fill_(0)
        return weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        embedding = _Embedding.apply
        return embedding(input, self.weight, self.padding_idx)


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        weight: torch.Tensor,
        padding_idx
    ):
        ctx.save_for_backward(input)
        ctx.num_weights = weight.size(0)
        if padding_idx == None:
            ctx.padding_idx = -1
        else:
            ctx.padding_idx = padding_idx

        out = embedding_forward(weight.data, input)

        return out

    @staticmethod
    def backward(ctx, dout):
        input, = ctx.saved_tensors
        dout = dout.to(torch.float32)
        dweight = embedding_backward(dout, input, ctx.num_weights, ctx.padding_idx)

        # The return value is adjusted to the number of arguments of forward.
        return None, dweight, None

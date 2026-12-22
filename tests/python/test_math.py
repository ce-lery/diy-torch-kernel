import unittest
import numpy as np
import torch
import logging
import random
import torch.nn as nn

import sys 
import os
from torch_custom.math import Sum

logger = logging.getLogger(__name__)

class TestSum(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        x = torch.Tensor([[1,2,3,4],[5,6,7,8]])
        x = x.to("cuda")

        sum_sm = Sum().to("cuda")
        out_sm = sum_sm(x.to(torch.float32)).to(torch.float32)
        out = torch.sum(x)

        logger.debug(f"\nx:\n{x}")
        logger.info(f"\nout_sm:{out_sm}")
        logger.info(f"\nout:{out}")

        assert torch.allclose(out_sm, out, atol=1e-03)

    def test_backward(self):
        x = torch.Tensor([[1,2,3,4],[5,6,7,8]])
        x = x.to("cuda").to(torch.float32)
        logger.debug(f"\nx:\n{x}")

        sum_sm = Sum(debug=True)
        out_sm = sum_sm(x)
        out_sm.backward()
        logger.info(f"\nsum_sm.dx:\n{sum_sm.dx}")

        x = torch.Tensor([[1,2,3,4],[5,6,7,8]])
        x = x.to("cuda").requires_grad_(True)

        out = torch.sum(x)
        out.backward()
        logger.info(f"\nx.grad:\n{x.grad}")

        assert torch.allclose(sum_sm.dx, x.grad, atol=1e-03)

    def tearDown(self) -> None:
        return super().tearDown()




def relative_error(actual, expected):
    """relative L2 error. fp32 results of different summation orders are compared with this."""
    return ((actual.double() - expected.double()).norm() / expected.double().norm()).item()


class TestMatmul(unittest.TestCase):
    """Matmul (cutlass) with all transpose combinations, split-k / large tile / batched paths, and odd sizes."""

    def check(self, m, n, k, transposeA, transposeB, batch=(), bias=False, broadcastB=False):
        from torch_custom_kernel import matmul_forward
        torch.manual_seed(0)
        a = torch.randn(*batch, *((k, m) if transposeA else (m, k)), device="cuda")
        b_batch = () if broadcastB else batch
        b = torch.randn(*b_batch, *((n, k) if transposeB else (k, n)), device="cuda")
        c = torch.randn(n, device="cuda") if bias else None

        out = matmul_forward(a, b, c, False, broadcastB, transposeA, transposeB)

        a_ref = a.transpose(-1, -2) if transposeA else a
        b_ref = b.transpose(-1, -2) if transposeB else b
        expected = a_ref.double() @ b_ref.double()
        if bias:
            expected = expected + c.double()
        self.assertEqual(tuple(out.shape), tuple(expected.shape))
        self.assertLess(relative_error(out, expected), 1e-5, f"m={m},n={n},k={k},tA={transposeA},tB={transposeB},batch={batch}")

    def test_transpose_combinations_split_k(self):
        # small m*n and large k -> 64x64 tile with split-k. Odd sizes check boundary handling.
        for transposeA in [False, True]:
            for transposeB in [False, True]:
                self.check(130, 65, 2049, transposeA, transposeB)

    def test_transpose_combinations_large_tile(self):
        # large m*n -> 256x128 tile
        for transposeA in [False, True]:
            for transposeB in [False, True]:
                self.check(2048, 2048, 512, transposeA, transposeB)

    def test_broadcast_b_with_bias(self):
        # linear forward: 3D activation @ 2D weight^T + bias (batch is folded into m)
        self.check(256, 1536, 512, False, True, batch=(8,), bias=True, broadcastB=True)
        self.check(5, 7, 3, False, True, batch=(2, 3), bias=True, broadcastB=True)
        # bias with split-k (FFN c_proj: k=2048)
        self.check(256, 512, 2048, False, True, batch=(8,), bias=True, broadcastB=True)

    def test_batched(self):
        # attention: 4D batched matmul
        self.check(256, 256, 64, False, True, batch=(2, 8))
        self.check(256, 64, 256, True, False, batch=(2, 8))
        self.check(256, 64, 256, False, False, batch=(2, 8))


class TestSumColumnwise(unittest.TestCase):
    def test_forward(self):
        from torch_custom_kernel import sum_columnwise
        torch.manual_seed(0)
        for m, n in [(2048, 512), (2049, 513), (5, 7), (1, 33)]:
            x = torch.randn(m, n, device="cuda")
            out = sum_columnwise(x)
            self.assertLess(relative_error(out, x.double().sum(0)), 1e-5, f"m={m},n={n}")


if __name__ == '__main__':
    unittest.main()

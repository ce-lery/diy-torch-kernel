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



if __name__ == '__main__':
    unittest.main()

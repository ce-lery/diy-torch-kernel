import unittest
import numpy as np
import torch
import logging
import random
import torch.nn as nn

from torch_custom.activation import Gelu
from torch_custom.math import Sum

logger = logging.getLogger(__name__)

class TestGelu(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        # _weight = torch.zeros((5,3))
        input = torch.Tensor([[[1,2,3,4],[5,6,7,8],[9,10,11,12]],
                              [[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]]])
        input = input.to("cuda").to(torch.float32)

        model_sm = Gelu()
        out_sm = model_sm(input)

        model = nn.GELU()
        out = model(input)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")

        assert torch.allclose(out_sm, out, atol=1e-02)

        input = torch.Tensor([[[1,2,3,4],[5,6,7,8],[9,10,11,12]],
                              [[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]]])
        input = input.to("cuda").to(torch.float32)

        model_sm = Gelu()
        out_sm = model_sm(input)

        model = nn.GELU()
        out = model(input)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")

        assert torch.allclose(out_sm, out, atol=1e-02)

    def test_backward(self):

        # _weight = torch.zeros((5,3))
        input = torch.Tensor([[[1,2,3,4],[5,6,7,8],[9,10,11,12]],
                              [[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]]])
        input = input.to("cuda").to(torch.float32)

        model_sm = Gelu()
        out_sm = model_sm(input)

        model = nn.GELU()
        out = model(input)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")

        assert torch.allclose(out_sm, out, atol=1e-02)

    def tearDown(self) -> None:
        return super().tearDown()

if __name__ == '__main__':
    unittest.main()

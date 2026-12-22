import unittest
import numpy as np
import torch
import logging
import random
import torch.nn as nn

import sys 
import os

from torch_custom.linear import Linear
from torch_custom.nn import MseLoss

logger = logging.getLogger(__name__)

def torch_fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Python random
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # Pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.use_deterministic_algorithms = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    #print(torch.initial_seed())# 

class TestLinear(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward_3d(self):
        #x = torch.Tensor([[[1,2],[3,4]],
        #                [[7,7],[7,7]],
        #                [[5,6],[7,8]]]).to(torch.float32).to("cuda")
        torch_fix_seed(42)
        x = torch.randn(3,2,2).to(torch.float32).to("cuda")
        logger.info(f"\nx ({x.shape}):\n{x}")

        torch_fix_seed(42)
        model_sm = Linear(2,3).to(torch.float32).to("cuda")
        out_sm = model_sm(x)
        logger.info(f"\nout_sm {out_sm.shape}):\n{out_sm}")
        logger.info(f"\nmodel_sm.weight.data:\n{model_sm.weight.data}")
        logger.info(f"\nmodel_sm.bias.data:\n{model_sm.bias.data}")

        torch_fix_seed(42)
        model = nn.Linear(2,3).to(torch.float32).to("cuda")
        out = model(x)
        logger.info(f"\nout {out.shape}:\n{out}")
        logger.info(f"\nmodel.weight.data:\n{model.weight.data}")
        logger.info(f"\nmodel.bias.data:\n{model.bias.data}")

        assert torch.allclose(out_sm, out, 1e-2)

    def test_backward_3d(self):
        #x = torch.Tensor([[[1,2],[3,4]],
        #                [[7,7],[7,7]],
        #                [[5,6],[7,8]]]).to(torch.float32).to("cuda")
        torch_fix_seed(42)
        x = torch.randn(3,2,2).to(torch.float32).to("cuda")
        logger.info(f"\nx ({x.shape}):\n{x}")

        torch_fix_seed(42)
        target = torch.randn((3,2,3))
        target_sm = target.to(torch.float32).to("cuda")
        logger.info(f"\ntarget_sm:\n{target_sm}")
        torch_fix_seed(42)
        model_sm = Linear(2,3).to(torch.float32).to("cuda")
        out_sm = model_sm(x)
        logger.info(f"\nout_sm (shape={out_sm.shape}):\n{out_sm}")
        criterion = MseLoss()
        loss = criterion(out_sm, target_sm)
        loss.backward()
        logger.debug(f"\nmodel_sm.weight.data\n{model_sm.weight.data}")
        logger.info(f"\nmodel_sm.weight.grad\n{model_sm.weight.grad}")
        logger.debug(f"\nmodel_sm.bias.data:\n{model_sm.bias.data}")
        logger.info(f"\nmodel_sm.bias.grad:\n{model_sm.bias.grad}")

        torch_fix_seed(42)
        target = torch.randn((3,2,3))
        target = target.to(torch.float32).to("cuda")
        logger.info(f"\ntarget:\n{target}")
        torch_fix_seed(42)
        model = nn.Linear(2,3).to(torch.float32).to("cuda")
        out = model(x)
        logger.info(f"\nout (shape={out.shape}):\n{out}")
        criterion = nn.MSELoss()
        loss = criterion(out, target)
        loss.backward()
        logger.debug(f"\nmodel.weight.data\n{model.weight.data}")
        logger.info(f"\nmodel.weight.grad\n{model.weight.grad}")
        logger.debug(f"\nmodel.bias.data:\n{model.bias.data}")
        logger.info(f"\nmodel.bias.grad:\n{model.bias.grad}")

        assert torch.allclose(model.weight.grad.to(torch.float32), 
                              model_sm.weight.grad, 
                              atol=1e-02)
        assert torch.allclose(model.bias.grad.to(torch.float32), 
                              model_sm.bias.grad, 
                              atol=1e-02)

    def test_forward_4d(self):
        #x = torch.Tensor([[[[1,2],[3,4]],
        #                [[7,7],[7,7]],
        #                [[5,6],[7,8]]],
        #                [[[1,2],[3,4]],
        #                [[7,7],[7,7]],
        #                [[5,6],[7,8]]]]).to(torch.float32).to("cuda")
        torch_fix_seed(42)
        x = torch.randn(2,3,2,2).to(torch.float32).to("cuda")
        logger.info(f"\nx ({x.shape}):\n{x}")

        torch_fix_seed(42)
        model_sm = Linear(2,3).to(torch.float32).to("cuda")
        out_sm = model_sm(x)
        logger.info(f"\nout_sm {out_sm.shape}):\n{out_sm}")
        logger.info(f"\nmodel_sm.weight.data:\n{model_sm.weight.data}")
        logger.info(f"\nmodel_sm.bias.data:\n{model_sm.bias.data}")

        torch_fix_seed(42)
        model = nn.Linear(2,3).to(torch.float32).to("cuda")
        out = model(x)
        logger.info(f"\nout {out.shape}):\n{out}")
        logger.info(f"\nmodel.weight.data:\n{model.weight.data}")
        logger.info(f"\nmodel.bias.data:\n{model.bias.data}")

        assert torch.allclose(out_sm, out, 1e-2)

    def test_backward_4d(self):
        #x = torch.Tensor([[[[1,2],[3,4]],
        #                [[7,7],[7,7]],
        #              [[5,6],[7,8]]],
        #                [[[1,2],[3,4]],
        #                [[7,7],[7,7]],
        #                [[5,6],[7,8]]]]).to(torch.float32).to("cuda")
        torch_fix_seed(42)
        x = torch.randn(12,3,2,2).to(torch.float32).to("cuda")
        logger.info(f"\nx ({x.shape}):\n{x}")

        torch_fix_seed(42)
        target = torch.randn((12,3,2,3))
        target_sm = target.to(torch.float32).to("cuda")
        logger.info(f"\ntarget_sm:\n{target_sm}")
        torch_fix_seed(42)
        model_sm = Linear(2,3).to(torch.float32).to("cuda")
        out_sm = model_sm(x)
        logger.info(f"\nout_sm (shape={out_sm.shape}):\n{out_sm}")
        criterion = MseLoss()
        loss = criterion(out_sm, target_sm)
        loss.backward()
        logger.debug(f"\nmodel_sm.weight.data\n{model_sm.weight.data}")
        logger.info(f"\nmodel_sm.weight.grad\n{model_sm.weight.grad}")
        logger.debug(f"\nmodel_sm.bias.data:\n{model_sm.bias.data}")
        logger.info(f"\nmodel_sm.bias.grad:\n{model_sm.bias.grad}")

        torch_fix_seed(42)
        target = torch.randn((12,3,2,3))
        target = target.to(torch.float32).to("cuda")
        logger.info(f"\ntarget:\n{target}")
        torch_fix_seed(42)
        model = nn.Linear(2,3).to(torch.float32).to("cuda")
        out = model(x)
        logger.info(f"\nout (shape={out.shape}):\n{out}")
        criterion = nn.MSELoss()
        loss = criterion(out, target)
        loss.backward()
        logger.debug(f"\nmodel.weight.data\n{model.weight.data}")
        logger.info(f"\nmodel.weight.grad\n{model.weight.grad}")
        logger.debug(f"\nmodel.bias.data:\n{model.bias.data}")
        logger.info(f"\nmodel.bias.grad:\n{model.bias.grad}")

        assert torch.allclose(model.weight.grad.to(torch.float32), 
                              model_sm.weight.grad, 
                              atol=1e-02)
        assert torch.allclose(model.bias.grad.to(torch.float32), 
                              model_sm.bias.grad, 
                              atol=1e-02)
        
    def test_backward_4d_without_bias(self):
            #x = torch.Tensor([[[[1,2],[3,4]],
            #                [[7,7],[7,7]],
            #              [[5,6],[7,8]]],
            #                [[[1,2],[3,4]],
            #                [[7,7],[7,7]],
            #                [[5,6],[7,8]]]]).to(torch.float32).to("cuda")
            torch_fix_seed(42)
            x = torch.randn(2,3,2,2).to(torch.float32).to("cuda")
            logger.info(f"\nx ({x.shape}):\n{x}")

            torch_fix_seed(42)
            target = torch.randn((2,3,2,3))
            target_sm = target.to(torch.float32).to("cuda")
            logger.info(f"\ntarget_sm:\n{target_sm}")
            torch_fix_seed(42)
            model_sm = Linear(2,3,bias=False).to(torch.float32).to("cuda")
            out_sm = model_sm(x)
            logger.info(f"\nout_sm (shape={out_sm.shape}):\n{out_sm}")
            criterion = MseLoss()
            loss = criterion(out_sm, target_sm)
            loss.backward()
            logger.debug(f"\nmodel_sm.weight.data\n{model_sm.weight.data}")
            logger.info(f"\nmodel_sm.weight.grad\n{model_sm.weight.grad}")
            #logger.debug(f"\nmodel_sm.bias.data:\n{model_sm.bias.data}")
            #logger.info(f"\nmodel_sm.bias.grad:\n{model_sm.bias.grad}")

            torch_fix_seed(42)
            target = torch.randn((2,3,2,3))
            target = target.to(torch.float32).to("cuda")
            logger.info(f"\ntarget:\n{target}")
            torch_fix_seed(42)
            model = nn.Linear(2,3,bias=False).to(torch.float32).to("cuda")
            out = model(x)
            logger.info(f"\nout (shape={out.shape}):\n{out}")
            criterion = nn.MSELoss()
            loss = criterion(out, target)
            loss.backward()
            logger.debug(f"\nmodel.weight.data\n{model.weight.data}")
            logger.info(f"\nmodel.weight.grad\n{model.weight.grad}")
            #logger.debug(f"\nmodel.bias.data:\n{model.bias.data}")
            #logger.info(f"\nmodel.bias.grad:\n{model.bias.grad}")

            assert torch.allclose(model.weight.grad.to(torch.float32), 
                                model_sm.weight.grad, 
                                atol=1e-02)
            #assert torch.allclose(model.bias.grad.to(torch.float32), 
            #                    model_sm.bias.grad, 
            #                    atol=1e-02)


def relative_error(actual, expected):
    """relative L2 error. fp32 results of different summation orders are compared with this."""
    return ((actual.double() - expected.double()).norm() / expected.double().norm()).item()


class TestLinearLarge(unittest.TestCase):
    """backward with the size of GPT2 in perf_speedup. dweight is computed by one GEMM about all tokens."""

    def run_backward(self, in_features, out_features, bias):
        torch_fix_seed(42)
        x = torch.randn(8, 256, in_features, device="cuda")
        target = torch.randn(8, 256, out_features, device="cuda")

        torch_fix_seed(42)
        model_sm = Linear(in_features, out_features, bias=bias).to("cuda")
        x_sm = x.clone().requires_grad_(True)
        MseLoss()(model_sm(x_sm), target).backward()

        torch_fix_seed(42)
        model = nn.Linear(in_features, out_features, bias=bias).to("cuda")
        x_ref = x.clone().requires_grad_(True)
        nn.MSELoss()(model(x_ref), target).backward()

        self.assertLess(relative_error(model_sm.weight.grad, model.weight.grad), 1e-4)
        self.assertLess(relative_error(x_sm.grad, x_ref.grad), 1e-4)
        if bias:
            self.assertLess(relative_error(model_sm.bias.grad, model.bias.grad), 1e-4)

    def test_backward_c_attn(self):
        self.run_backward(512, 1536, True)

    def test_backward_c_proj(self):
        self.run_backward(2048, 512, True)

    def test_backward_without_bias(self):
        self.run_backward(512, 1000, False)

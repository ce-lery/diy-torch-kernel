import unittest
import numpy as np
import torch
import torch.nn.functional as F
import logging
import random
import torch.nn as nn

import sys
import os
# sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
from torch_custom.nn import Dropout, Dyt, ScaledDotProductAttention, cross_entropy
from torch_custom.math import Sum
from torch_custom.tensor import spy 
logger = logging.getLogger(__name__)

from tests.python.util import DyTAnswer, scaled_dot_product_attention

import torch.nn.functional as F

class TestDyt(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        x = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8]])
        x = x.to("cuda").to(torch.float32)

        dyt_sm = Dyt(x.size(-1)).to("cuda")
        out_sm = dyt_sm(x)
        logger.debug(f"\nx:\n{x}")

        dyt = DyTAnswer(x.size(-1)).to("cuda")
        out = dyt(x).to(torch.float32)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")

        assert torch.allclose(out_sm, out, atol=1e-05)
    
    def test_forward_3d(self):
        x = torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8]],
                          [[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.2]]])
        x = x.to("cuda").to(torch.float32)

        dyt_sm = Dyt(x.size(-1)).to("cuda")
        out_sm = dyt_sm(x)
        logger.debug(f"\nx:\n{x}")

        dyt = DyTAnswer(x.size(-1)).to("cuda")
        out = dyt(x).to(torch.float32)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")

        assert torch.allclose(out_sm, out, atol=1e-05)

    def test_backward(self):

        x = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8]])
        x = x.to("cuda").to(torch.float32)
        logger.debug(f"\nx:\n{x}")

        dyt_sm = Dyt(num_features=x.size(-1),debug=True).to("cuda")
        out_sm = dyt_sm(x)
        logger.info(f"\nout_sm:{out_sm}")

        sum_sm = Sum(debug=True)
        out_sm = sum_sm(out_sm)
        with torch.no_grad():
            logger.info(f"\nout_sm:{out_sm}")
        out_sm.backward()
        logger.info(f"\nsum_sm.dx:{sum_sm.dx}")

        logger.info(f"\ndyt_sm.alpha.grad:\n{dyt_sm.alpha.grad}")
        logger.info(f"\ndyt_sm.weight.grad:\n{dyt_sm.weight.grad}")
        logger.info(f"\ndyt_sm.bias.grad:\n{dyt_sm.bias.grad}")
        logger.info(f"\ndyt_sm.x.grad:\n{dyt_sm.dx.data}")

        x = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8]])
        x = x.to("cuda").requires_grad_(True)

        dyt = DyTAnswer(x.size(-1)).to("cuda")
        out = dyt(x)
        # out = torch.sum(out).to(torch.float32)
        out = out.sum().to(torch.float32)
        with torch.no_grad():
            logger.info(f"\nout:{out}")
        out.backward()

        with torch.no_grad():
            logger.info(f"\ndyt.alpha.grad:\n{dyt.alpha.grad}")
            logger.info(f"\ndyt.weight.grad:\n{dyt.weight.grad}")
            logger.info(f"\ndyt.bias.grad:\n{dyt.bias.grad}")
            logger.info(f"\ndyt.x.grad:\n{x.grad.to(torch.float32)}")

        assert torch.allclose(dyt_sm.alpha.grad, dyt.alpha.grad, atol=1e-01)
        assert torch.allclose(dyt_sm.weight.grad, dyt.weight.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.bias.grad, dyt.bias.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.dx.data, x.grad.to(torch.float32), atol=1e-02)

    def test_backward_3d(self):

        x = torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8]],
                          [[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.2]]])
        x = x.to("cuda").to(torch.float32)
        logger.debug(f"\nx:\n{x}")

        dyt_sm = Dyt(num_features=x.size(-1),debug=True).to("cuda")
        out_sm = dyt_sm(x)
        sum_sm = Sum()
        out_sm = sum_sm(out_sm)
        with torch.no_grad():
            logger.debug(f"\nout_sm:{out_sm}")
        out_sm.backward()
        logger.info(f"\ndyt_sm.alpha.grad:\n{dyt_sm.alpha.grad}")
        logger.info(f"\ndyt_sm.weight.grad:\n{dyt_sm.weight.grad}")
        logger.info(f"\ndyt_sm.bias.grad:\n{dyt_sm.bias.grad}")
        logger.info(f"\ndyt_sm.x.grad:\n{dyt_sm.dx.data}")

        x = torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8]],
                          [[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.2]]])
        x = x.to("cuda").requires_grad_(True)

        dyt = DyTAnswer(x.size(-1)).to("cuda")
        out = dyt(x)
        #out = torch.sum(out)
        out = out.sum()
        with torch.no_grad():
            logger.debug(f"\nout:{out}")
        out.backward()

        with torch.no_grad():
            logger.info(f"\ndyt.alpha.grad:\n{dyt.alpha.grad}")
            logger.info(f"\ndyt.weight.grad:\n{dyt.weight.grad}")
            logger.info(f"\ndyt.bias.grad:\n{dyt.bias.grad}")
            logger.info(f"\ndyt.x.grad:\n{x.grad}")

        assert torch.allclose(dyt_sm.alpha.grad, dyt.alpha.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.weight.grad, dyt.weight.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.bias.grad, dyt.bias.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.dx.data, x.grad.to(torch.float32), atol=1e-02)

    def test_backward_3d2(self):

        torch.manual_seed(0)
        x = torch.randn((8,256,512))
        x = x.to("cuda").to(torch.float32)
        logger.debug(f"\nx:\n{x}")

        dyt_sm = Dyt(num_features=x.size(-1),debug=True).to("cuda")
        out_sm = dyt_sm(x)
        sum_sm = Sum()
        out_sm = sum_sm(out_sm)
        with torch.no_grad():
            logger.debug(f"\nout_sm:{out_sm}")
        out_sm.backward()
        logger.debug(f"\ndyt_sm.alpha.grad:\n{dyt_sm.alpha.grad}")
        logger.debug(f"\ndyt_sm.weight.grad:\n{dyt_sm.weight.grad}")
        logger.debug(f"\ndyt_sm.bias.grad:\n{dyt_sm.bias.grad}")
        logger.debug(f"\ndyt_sm.x.grad:\n{dyt_sm.dx.data}")

        torch.manual_seed(0)
        x = torch.randn((8,256,512))
        x = x.to("cuda").requires_grad_(True)

        dyt = DyTAnswer(x.size(-1)).to("cuda")
        out = dyt(x)
        #out = torch.sum(out)
        out = out.sum()
        with torch.no_grad():
            logger.debug(f"\nout:{out}")
        out.backward()

        with torch.no_grad():
            logger.debug(f"\ndyt.alpha.grad:\n{dyt.alpha.grad}")
            logger.debug(f"\ndyt.weight.grad:\n{dyt.weight.grad}")
            logger.debug(f"\ndyt.bias.grad:\n{dyt.bias.grad}")
            logger.debug(f"\ndyt.x.grad:\n{x.grad}")

        assert torch.allclose(dyt_sm.alpha.grad, dyt.alpha.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.weight.grad, dyt.weight.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.bias.grad, dyt.bias.grad, atol=1e-02)
        assert torch.allclose(dyt_sm.dx.data, x.grad.to(torch.float32), atol=1e-02)

    def tearDown(self) -> None:
        return super().tearDown()

class TestSdpa(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        q = torch.Tensor([[[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                        [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]],
                        [[[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]],
                        [[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]]]]).requires_grad_(True)
        k = torch.Tensor([[[[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.1,1.2,1.3,1.4]],
                            [[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.0],[1.1,1.2,1.3,1.4]]],
                            [[[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.0],[1.1,1.2,1.3,1.4]],
                            [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.1,1.2,1.3,1.4]]]]).requires_grad_(True)
        v = torch.Tensor([[[[0.05,0.1,0.15,0.2],[0.25,0.3,0.35,0.4],[0.45,0.5,0.55,0.6]],
                            [[0.1,0.15,0.2,0.25],[0.3,0.35,0.4,0.45],[0.5,0.55,0.6,0.65]]],
                            [[[0.1,0.15,0.2,0.25],[0.3,0.35,0.4,0.45],[0.5,0.55,0.6,0.65]],
                            [[0.05,0.1,0.15,0.2],[0.25,0.3,0.35,0.4],[0.45,0.5,0.55,0.6]]]]).requires_grad_(True)
        q = q.to("cuda")
        k = k.to("cuda")
        v = v.to("cuda")

        T = q.size(-2)
        mask = torch.tril(torch.ones(T,T))
        mask = mask.flatten()
        mask = mask.expand(q.size(0)*q.size(1),-1)
        mask = mask.reshape(q.size(0),q.size(1),T,T)
        mask = mask.to("cuda")

        sdpa_sm = ScaledDotProductAttention(debug=True)
        out_sm = sdpa_sm(q.to(torch.float32),
                           k.to(torch.float32),
                           v.to(torch.float32),
                           mask.to(torch.float32))
        logger.debug(f"\nq:\n{q}")
        logger.debug(f"\nk:\n{k}")
        logger.debug(f"\nv:\n{v}")
        logger.debug(f"\nmask:\n{mask}")

        out,w = scaled_dot_product_attention(q,k,v,mask)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")
        logger.info(f"\nw_sm:\n{sdpa_sm.w.data}")
        logger.info(f"\nw:\n{w}")

        assert torch.allclose(out_sm.to(torch.float32), out, atol=1e-02)
        assert torch.allclose(sdpa_sm.w.data.to(torch.float32), w, atol=1e-02)

    def test_backward(self):
        q = torch.Tensor([[[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                        [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]],
                        [[[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]],
                        [[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]]]]).requires_grad_(True)
        k = torch.Tensor([[[[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.1,1.2,1.3,1.4]],
                            [[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.0],[1.1,1.2,1.3,1.4]]],
                            [[[0.3,0.4,0.5,0.6],[0.7,0.8,0.9,1.0],[1.1,1.2,1.3,1.4]],
                            [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.1,1.2,1.3,1.4]]]]).requires_grad_(True)
        v = torch.Tensor([[[[0.05,0.1,0.15,0.2],[0.25,0.3,0.35,0.4],[0.45,0.5,0.55,0.6]],
                            [[0.1,0.15,0.2,0.25],[0.3,0.35,0.4,0.45],[0.5,0.55,0.6,0.65]]],
                            [[[0.1,0.15,0.2,0.25],[0.3,0.35,0.4,0.45],[0.5,0.55,0.6,0.65]],
                            [[0.05,0.1,0.15,0.2],[0.25,0.3,0.35,0.4],[0.45,0.5,0.55,0.6]]]]).requires_grad_(True)
        q = q.to("cuda")
        k = k.to("cuda")
        v = v.to("cuda")

        T = q.size(-2)
        mask = torch.tril(torch.ones(T,T))
        mask = mask.flatten()
        mask = mask.expand(q.size(0)*q.size(1),-1)
        mask = mask.reshape(q.size(0),q.size(1),T,T)
        mask = mask.to("cuda")

        sdpa_sm = ScaledDotProductAttention(debug=True)
        out_sm = sdpa_sm(q.to(torch.float32),
                         k.to(torch.float32),
                         v.to(torch.float32),
                         mask.to(torch.float32))
        sum_sm = Sum()
        out_sm = sum_sm(out_sm)
        with torch.no_grad():
            logger.debug(f"\nout_sm:{out_sm}")
        out_sm.backward()

        logger.info(f"\ndq:\n{sdpa_sm.dq.data}")
        logger.info(f"\ndv:\n{sdpa_sm.dv.data}")
        logger.info(f"\ndk:\n{sdpa_sm.dk.data}")

        torch.Tensor.retain_grad(q)
        torch.Tensor.retain_grad(k)
        torch.Tensor.retain_grad(v)
        out,w = scaled_dot_product_attention(q,k,v,mask)
        out = out.sum()
        with torch.no_grad():
            logger.debug(f"\nout:{out}")
        out.backward()

        logger.info(f"\nq.grad:\n{q.grad}")
        logger.info(f"\nk.grad:\n{k.grad}")
        logger.info(f"\nv.grad:\n{v.grad}")

        assert torch.allclose(sdpa_sm.dq.data.to(torch.float32), q.grad, atol=1e-02)
        assert torch.allclose(sdpa_sm.dk.data.to(torch.float32), k.grad, atol=1e-02)       #TODO: check here
        assert torch.allclose(sdpa_sm.dv.data.to(torch.float32), v.grad, atol=1e-02)

    def tearDown(self) -> None:
        return super().tearDown()

class TestDropout(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        x = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.5,0.6,0.7,0.8]])
        x = x.to("cuda")

        seed = 42
        # p = 0.1
        p = 0
        dropout_sm = Dropout(p, seed).to("cuda")
        out_sm = dropout_sm(x.to(torch.float32)).to(torch.float32)
        logger.debug(f"\nx:\n{x}")

        x = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.5,0.6,0.7,0.8]])
        x = x.to("cuda")
        torch.manual_seed(seed)
        dropout = nn.Dropout(p).to("cuda")
        out = dropout(x.to(torch.float32)).to(torch.float32)

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")

        # assert torch.allclose(out_sm, out, atol=1e-03)

    def test_backward(self):
        x = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.5,0.6,0.7,0.8]]).requires_grad_(True)
        x = x.to("cuda")
        torch.Tensor.retain_grad(x)
        logger.debug(f"\nx:\n{x}")

        seed = 123
        # p = 0.1
        p = 0

        x_fp32 = torch.Tensor([[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.5,0.6,0.7,0.8]]).requires_grad_(True)
        x_fp32 = x_fp32.to(torch.float32).to("cuda")

        dropout_sm = Dropout(p, seed, debug=True).to("cuda")
        out_sm = dropout_sm(x_fp32)
        # logger.info(f"\nout_sm:\n{out_sm}")
        sum_sm = Sum(debug=False)
        loss_sm = sum_sm(out_sm)
        loss_sm.backward()

        torch.manual_seed(seed)
        dropout = nn.Dropout(p).to("cuda")
        out = dropout(x)
        torch.Tensor.retain_grad(out)
        loss = torch.sum(out)
        loss.backward()

        logger.info(f"\nout_sm:\n{out_sm}")
        logger.info(f"\nout:\n{out}")
        logger.info(f"\nout.grad:\n{out.grad}")
        logger.debug(f"\nout_sm.grad:\n{dropout_sm.dx.data}")
        logger.debug(f"\nx.grad:\n{x.grad}")

        assert torch.allclose(x.grad, dropout_sm.dx.data.to(torch.float32), atol=1e-03)

    def tearDown(self) -> None:
        return super().tearDown()

class TestCrossEntropy(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        predictions = torch.Tensor([[0.3367, 0.1288, 0.2345],
                                    [0.2303, -1.1229, -0.1863],
                                    [2.2082, -0.6380, 0.4617],
                                    [0.2674,  0.5349,  0.8094]]).to("cuda")
        targets = torch.Tensor([2,1,2,0]).to(torch.long).to("cuda")

        loss = F.cross_entropy(predictions, targets)
        loss_sm = cross_entropy(predictions.to(torch.float32), targets.to(torch.int32))
        assert torch.allclose(loss_sm, loss, atol=1e-04)

    def test_forward_with_ignore(self):
        predictions = torch.Tensor([[0.3367, 0.1288, 0.2345],
                                    [0.2303, -1.1229, -0.1863],
                                    [2.2082, -0.6380, 0.4617],
                                    [0.2674,  0.5349,  0.8094]]).to("cuda")
        targets = torch.Tensor([2,1,2,-1]).to(torch.long).to("cuda")

        ignore_index=-1
        loss = F.cross_entropy(input=predictions, target=targets, ignore_index=ignore_index)
        loss_sm = cross_entropy(predictions.to(torch.float32), targets.to(torch.int32), ignore_index)
        assert torch.allclose(loss_sm, loss, atol=1e-04)

    def test_backward(self):
        x = torch.Tensor([[0.3367, 0.1288, 0.2345],
                          [0.2303, -1.1229, -0.1863],
                          [2.2082, -0.6380, 0.4617],
                          [0.2674,  0.5349,  0.8094]]).to(torch.float32).to("cuda").requires_grad_(True)
        targets = torch.Tensor([2,1,2,0]).to(torch.long).to("cuda")

        dx = torch.Tensor()
        x = spy(x,dx)
        logger.debug(f"\nx:\n{x.to(torch.float32)}")
        loss_sm = cross_entropy(x, targets.to(torch.int32))
        logger.debug(f"\nloss_sm:\n{loss_sm.to(torch.float32)}")
        logger.debug(f"\nx:\n{x.to(torch.float32)}")
        loss_sm.backward()

        x1 = torch.Tensor([[0.3367, 0.1288, 0.2345],
                           [0.2303, -1.1229, -0.1863],
                           [2.2082, -0.6380, 0.4617],
                           [0.2674,  0.5349,  0.8094]]).to("cuda").requires_grad_(True)
        torch.Tensor.retain_grad(x1)
        loss = F.cross_entropy(x1, targets)
        logger.debug(f"\nloss:\n{loss.to(torch.float32)}")
        loss.backward()

        logger.debug(f"\ndx:\n{dx.data.to(torch.float32)}")
        logger.debug(f"\nx1.grad:\n{x1.grad}")
        assert torch.allclose(dx.data.to(torch.float32), x1.grad, atol=1e-01)

    def test_backward_with_ignore(self):
        x = torch.Tensor([[0.3367, 0.1288, 0.2345],
                          [0.2303, -1.1229, -0.1863],
                          [2.2082, -0.6380, 0.4617],
                          [0.2674,  0.5349,  0.8094]]).to(torch.float32).to("cuda").requires_grad_(True)
        targets = torch.Tensor([2,1,2,-1]).to(torch.long).to("cuda")

        ignore_index=-1
        dx = torch.Tensor()
        x = spy(x,dx)
        logger.debug(f"\nx:\n{x.to(torch.float32)}")
        loss_sm = cross_entropy(x, targets.to(torch.int32), ignore_index)
        logger.debug(f"\nloss_sm:\n{loss_sm.to(torch.float32)}")
        logger.debug(f"\nx:\n{x.to(torch.float32)}")
        loss_sm.backward()

        x1 = torch.Tensor([[0.3367, 0.1288, 0.2345],
                           [0.2303, -1.1229, -0.1863],
                           [2.2082, -0.6380, 0.4617],
                           [0.2674,  0.5349,  0.8094]]).to("cuda").requires_grad_(True)
        torch.Tensor.retain_grad(x1)
        loss = F.cross_entropy(x1, targets, ignore_index=ignore_index)
        logger.debug(f"\nloss:\n{loss.to(torch.float32)}")
        loss.backward()

        logger.debug(f"\ndx:\n{dx.data.to(torch.float32)}")
        logger.debug(f"\nx1.grad:\n{x1.grad}")
        assert torch.allclose(dx.data.to(torch.float32), x1.grad, atol=1e-01)

    def test_backward_with_ignore2(self):
        torch.manual_seed(0)
        x = torch.randn(2048,32000).to(torch.float32).to("cuda").requires_grad_(True)
        targets = torch.randint(0,2048,(2048,)).to(torch.long).to("cuda")

        ignore_index=0
        dx = torch.Tensor()
        x = spy(x,dx)
        logger.debug(f"\nx:\n{x.to(torch.float32)}")
        loss_sm = cross_entropy(x, targets.to(torch.int32), ignore_index)
        logger.debug(f"\nloss_sm:\n{loss_sm.to(torch.float32)}")
        logger.debug(f"\nx:\n{x.to(torch.float32)}")
        loss_sm.backward()

        torch.manual_seed(0)
        x1 = torch.randn(2048,32000).to(torch.float32).to("cuda").requires_grad_(True)
        torch.Tensor.retain_grad(x1)
        loss = F.cross_entropy(x1, targets, ignore_index=ignore_index)
        logger.debug(f"\nloss:\n{loss.to(torch.float32)}")
        loss.backward()

        logger.debug(f"\ndx:\n{dx.data.to(torch.float32)}")
        logger.debug(f"\nx1.grad:\n{x1.grad}")

        assert torch.allclose(loss_sm, loss, atol=1e-02)
        assert torch.allclose(dx.data.to(torch.float32), x1.grad, atol=1e-02)


class TestSdpaLarge(unittest.TestCase):
    """fused softmax (scale, mask, softmax) in sdpa with rows longer than a warp (32 columns)."""

    def run_sdpa(self, B, H, T, D, use_mask):
        torch.manual_seed(0)
        q = torch.randn(B, H, T, D, device="cuda")
        k = torch.randn(B, H, T, D, device="cuda")
        v = torch.randn(B, H, T, D, device="cuda")
        dout = torch.randn(B, H, T, D, device="cuda")
        mask = torch.tril(torch.ones(T, T, device="cuda")).expand(B, H, T, T).contiguous() if use_mask else None

        sdpa_sm = ScaledDotProductAttention(debug=True)
        q_sm, k_sm, v_sm = [t.clone().requires_grad_(True) for t in (q, k, v)]
        out_sm = sdpa_sm(q_sm, k_sm, v_sm, mask)
        out_sm.backward(dout)

        q_ref, k_ref, v_ref = [t.clone().double().requires_grad_(True) for t in (q, k, v)]
        out_ref, w_ref = scaled_dot_product_attention(q_ref, k_ref, v_ref, mask)
        out_ref.backward(dout.double())

        def rel(a, b):
            return ((a.double() - b).norm() / b.norm()).item()
        self.assertLess(rel(out_sm, out_ref), 1e-4)
        self.assertLess(rel(sdpa_sm.dq.data, q_ref.grad), 1e-4)
        self.assertLess(rel(sdpa_sm.dk.data, k_ref.grad), 1e-4)
        self.assertLess(rel(sdpa_sm.dv.data, v_ref.grad), 1e-4)

    def test_with_mask(self):
        self.run_sdpa(2, 8, 256, 64, True)

    def test_odd_length_with_mask(self):
        self.run_sdpa(1, 3, 77, 16, True)

    def test_without_mask(self):
        self.run_sdpa(2, 4, 100, 32, False)


if __name__ == '__main__':
    unittest.main()

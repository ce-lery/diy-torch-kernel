import unittest
import numpy as np
import torch
import logging
import random
import torch.nn as nn

import sys 
import os
from torch_custom.embedding import Embedding
from torch_custom.nn import MseLoss

logger = logging.getLogger(__name__)

# refer:https://take-tech-engineer.com/pytorch-randam-seed-fix/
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

class TestEmbedding(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        # _weight = torch.zeros((5,3))
        _weight = torch.Tensor([[1,2,3,4],[5,6,7,8],[9,10,11,12]])    # row==3 is vector for padding.

        model_sm= Embedding(3,4, padding_idx=0,_weight=_weight)
        model_sm = model_sm.to("cuda")
        logging.debug(f"\nmodel_sm weight:\n{model_sm.weight.data}")

        model = nn.Embedding(3,4, padding_idx=0,_weight=_weight).to("cuda")
        logging.debug("\nmodel weight:\n{model.weight.data}")

        input = torch.Tensor([[[0],[1]],[[1],[2]]]).to(torch.int32).to("cuda")
        out_sm = model_sm(input)
        out = model(input)

        logging.info(f"\nout_sm:\n{out_sm}")
        logging.info(f"\nout:\n{out}")

        assert torch.allclose(out_sm, out, atol=1e-03)
    
    def test_forward2(self):
        torch.manual_seed(42)
        model_sm = Embedding(32000,512,padding_idx=0).to("cuda")
        x_sm = torch.randint(0,32000,(12,256)).to(torch.int32).to("cuda")
        out_sm = model_sm(x_sm)

        torch.manual_seed(42)
        model = nn.Embedding(32000,512,padding_idx=0).to("cuda")
        x = torch.randint(0,32000,(12,256)).to("cuda")
        out = model(x)

        logger.info(f"out.shape:{out.shape}")
        logging.info(f"\nmodel_sm.weight.data:\n{model_sm.weight.data}")
        logging.info(f"\nmodel.weight.data:\n{model.weight.data}")
        logging.info(f"\nout_sm:\n{out_sm}")
        logging.info(f"\nout:\n{out}")
        assert torch.allclose(model_sm.weight.data, model.weight.data, atol=1e-03)
        assert torch.allclose(out_sm, out, atol=1e-03)


    def test_backward(self):
        _weight = torch.zeros((5,3))

        input = torch.Tensor([[0,1],[2,3]]).to(torch.int32).to("cuda")
        # input = torch.Tensor([[[0],[1]],[[1],[2]]]).to(torch.int32).to("cuda")

        torch_fix_seed(42)
        target = torch.randn((2,2,3))
        target_sm = target.to(torch.float32).to("cuda")
        logger.debug(f"\ntarget_sm:\n{target_sm}")
        model_sm= Embedding(5,3, padding_idx=0,_weight=_weight)
        model_sm = model_sm.to("cuda")
        out_sm = model_sm(input)
        logger.debug(f"out_sm ({out_sm.shape}):\n{out_sm}")
        criterion = MseLoss()
        loss = criterion(out_sm, target_sm)
        loss.backward()
        logger.debug(f"\nmodel_sm.weight.data\n{model_sm.weight.data}")
        logger.info(f"\nmodel_sm.weight.grad\n{model_sm.weight.grad}")

        torch_fix_seed(42)
        target = torch.randn((2,2,3))
        target = target.to("cuda")
        logger.debug(f"\ntarget:\n{target}")
        model = nn.Embedding(5,3, padding_idx=0,_weight=_weight).to("cuda")
        out = model(input)
        criterion = nn.MSELoss()
        loss = criterion(out, target)
        loss.backward()
        logger.debug(f"\nmodel.weight.data\n{model.weight.data}")
        logger.info(f"\nmodel.weight.grad\n{model.weight.grad}")

        assert torch.allclose(model.weight.grad.to(torch.float32), 
                              model_sm.weight.grad, 
                              atol=1e-03)

    def test_backward2(self):
        for i in range(1):
            logger.debug(f"iter:{i}")
            torch.manual_seed(i)
            input = torch.randint(0,32000,(8,256)).to(torch.int32).to("cuda")
            # input = torch.Tensor([[[0],[1]],[[1],[2]]]).to(torch.int32).to("cuda")
            logger.debug(f"\ninput:\n{input}")
            
            torch.manual_seed(i)
            target_sm = torch.randn((8,256,512)).to(torch.float32).to("cuda")
            logger.debug(f"\ntarget_sm:\n{target_sm}")
            model_sm = Embedding(32000,512,padding_idx=0).to("cuda")
            out_sm = model_sm(input)
            logger.debug(f"out_sm ({out_sm.shape}):\n{out_sm}")
            #criterion = MseLoss()
            #loss = criterion(out_sm, target_sm)
            loss = torch.sum(out_sm)
            loss.backward()
            logger.debug(f"\nmodel_sm.weight.data({model_sm.weight.data.shape})\n{model_sm.weight.data}")
            logger.info(f"\nmodel_sm.weight.grad({model_sm.weight.grad.shape})\n{model_sm.weight.grad}")

            torch.manual_seed(i)
            target = torch.randn((8,256,512)).to("cuda")
            logger.debug(f"\ntarget:\n{target}")
            model = nn.Embedding(32000,512, padding_idx=0).to("cuda")
            out = model(input)
            logger.debug(f"out ({out.shape}):\n{out}")
            #criterion = nn.MSELoss()
            loss = torch.sum(out)
            loss.backward()
            logger.debug(f"\nmodel.weight.data({model.weight.data.shape})\n{model.weight.data}")
            logger.info(f"\nmodel.weight.grad({model.weight.grad.shape})\n{model.weight.grad}")

            assert torch.allclose(model.weight.grad, 
                                model_sm.weight.grad, 
                                atol=1e-08)

    def tearDown(self) -> None:
        return super().tearDown()

class TestEmbeddingLarge(unittest.TestCase):
    """many repeated indices are accumulated by atomicAdd in backward."""

    def test_forward_backward(self):
        torch_fix_seed(42)
        weight = torch.randn(1000, 512)
        input = torch.randint(0, 1000, (8, 256), dtype=torch.int32, device="cuda")
        target = torch.randn(8, 256, 512, device="cuda")

        model_sm = Embedding(1000, 512, padding_idx=0, _weight=weight.clone()).to("cuda")
        out_sm = model_sm(input)
        MseLoss()(out_sm, target).backward()

        model = nn.Embedding(1000, 512, padding_idx=0, _weight=weight.clone()).to("cuda")
        out = model(input)
        nn.MSELoss()(out, target).backward()

        assert torch.equal(out_sm, out)
        assert torch.allclose(model_sm.weight.grad, model.weight.grad, rtol=1e-4, atol=1e-8)


if __name__ == '__main__':
    unittest.main()

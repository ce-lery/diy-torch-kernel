import unittest
import numpy as np
import torch
import logging
import random
import torch.nn as nn

import sys 
import os
# sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
from torch_custom.optim import AdamW, Sgd
from torch_custom.linear import Linear
from torch_custom.nn import MseLoss

from torch import optim

logger = logging.getLogger(__name__)

def create_dataset():
    """create dummy dataset"""
    X = torch.rand(5,5) * 10  
    y = 2 * X + 3 + torch.randn(5, 5) * 2  # y = 2x + 3 + noise

    X = X
    y = y

    return X,y

class TestAdamW(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):

        torch.manual_seed(42)
        X,y = create_dataset()
        X = X.to(torch.float32).to("cuda")
        y = y.to(torch.float32).to("cuda")

        torch.manual_seed(42)
        X2,y2 = create_dataset()
        X2 = X2.to(torch.float32).to("cuda")
        y2 = y2.to(torch.float32).to("cuda")

        logger.debug(f"{torch.allclose(X,X2,atol=1e-5)}")
        logger.debug(f"{torch.allclose(y,y2,atol=1e-5)}")

        torch.manual_seed(42)
        model = nn.Linear(5,5).to(torch.float32).to("cuda")

        torch.manual_seed(42)
        model2 = Linear(5,5).to(torch.float32).to("cuda")

        logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)}")
        logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)}")

        params = [model.weight, model.bias]
        optimizer = optim.AdamW(params,lr=1e-2)

        params2 = [model2.weight, model2.bias]
        optimizer2 = AdamW(params2,lr=1e-2)

        criterion = nn.MSELoss()
        criterion2 = MseLoss()

        iters = 10
        for iter in range(iters):

            optimizer.zero_grad()
            optimizer2.zero_grad()

            logger.info(f">>> iter: {iter}")
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()

            y_pred2 = model2(X2)
            loss2 = criterion2(y_pred2, y2)
            loss2.backward()

            with torch.no_grad():
                logger.debug(">>> Similarity model's weight & bias before optimizer step")
                logger.info(f"loss:{loss}")
                logger.info(f"loss2:{loss2}")
                logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)}")
                logger.debug(f"{torch.allclose(model.weight.grad,model2.weight.grad,atol=1e-2)}")
                logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)}")
                logger.debug(f"{torch.allclose(model.bias.grad,model2.bias.grad,atol=1e-2)}")
                # print("model weight data:\n",model.weight.data)
                # print("model2 weight data:\n",model2.weight.data)
                # print("model weight grad:\n",model.weight.grad)
                # print("model2 weight grad:\n",model2.weight.grad)
                # print("model bias data:\n",model.bias.data)
                # print("model2 bias data:\n",model2.bias.data)
                # print("model bias grad:\n",model.bias.grad)
                # print("model2 bias grad:\n",model2.bias.grad)

            optimizer.step()
            optimizer2.step()

            with torch.no_grad():
                logger.debug("Similarity model's weight & bias after optimizer step")
                logger.debug(f"model weight data:\n{model.weight.data}")
                logger.debug(f"model2 weight data:\n{model2.weight.data}")
                assert torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)

                logger.debug(f"model weight data:\n{model.bias.data}")
                logger.debug(f"model2 weight data:\n{model2.bias.data}")
                assert torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)

    def tearDown(self) -> None:
        return super().tearDown()

class TestSGD(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):

        torch.manual_seed(42)
        X,y = create_dataset()
        X = X.to(torch.float32).to("cuda")
        y = y.to(torch.float32).to("cuda")

        torch.manual_seed(42)
        X2,y2 = create_dataset()
        X2 = X2.to(torch.float32).to("cuda")
        y2 = y2.to(torch.float32).to("cuda")

        logger.debug(f"{torch.allclose(X,X2,atol=1e-5)}")
        logger.debug(f"{torch.allclose(y,y,atol=1e-5)}")

        torch.manual_seed(42)
        model = nn.Linear(5,5).to(torch.float32).to("cuda")

        torch.manual_seed(42)
        model2 = Linear(5,5).to(torch.float32).to("cuda")

        logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)}")
        logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)}")

        params = [model.weight, model.bias]
        optimizer = optim.SGD(params,lr=1e-2)

        params2 = [model2.weight, model2.bias]
        optimizer2 = Sgd(params2,lr=1e-2)

        criterion = nn.MSELoss()
        criterion2 = MseLoss()

        iters = 10
        for iter in range(iters):

            optimizer.zero_grad()
            optimizer2.zero_grad()

            logger.info(f">>> iter: {iter}")
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()

            y_pred2 = model2(X2)
            loss2 = criterion2(y_pred2, y2)
            loss2.backward()

            with torch.no_grad():
                logger.debug(">>> Similarity model's weight & bias before optimizer step")
                logger.info(f"loss:{loss}")
                logger.info(f"loss2:{loss2}")
                logger.debug(f"{torch.allclose(loss.data,loss2.data.to(torch.float32),atol=1e-1)}")
                logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)}")
                logger.debug(f"{torch.allclose(model.weight.grad,model2.weight.grad,atol=1e-2)}")
                logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)}")
                logger.debug(f"{torch.allclose(model.bias.grad,model2.bias.grad,atol=1e-2)}")

                # print("model weight data:\n",model.weight.data)
                # print("model2 weight data:\n",model2.weight.data)
                # print("model weight grad:\n",model.weight.grad)
                # print("model2 weight grad:\n",model2.weight.grad)
                # print("model bias data:\n",model.bias.data)
                # print("model2 bias data:\n",model2.bias.data)
                # print("model bias grad:\n",model.bias.grad)
                # print("model2 bias grad:\n",model2.bias.grad)

            optimizer.step()
            optimizer2.step()

            with torch.no_grad():
                logger.debug("Similarity model's weight & bias after optimizer step")

                logger.debug(f"model weight data:\n{model.weight.data}")
                logger.debug(f"model2 weight data:\n{model2.weight.data}")
                assert torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)

                logger.debug(f"model bias data:\n{model.bias.data}")
                logger.debug(f"model2 bias data:\n{model2.bias.data}")
                assert torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)

    def test_forward_momentum(self):

        torch.manual_seed(42)
        X,y = create_dataset()
        X = X.to(torch.float32).to("cuda")
        y = y.to(torch.float32).to("cuda")

        torch.manual_seed(42)
        X2,y2 = create_dataset()
        X2 = X2.to(torch.float32).to("cuda")
        y2 = y2.to(torch.float32).to("cuda")

        logger.debug(f"{torch.allclose(X,X2,atol=1e-5)}")
        logger.debug(f"{torch.allclose(y,y2,atol=1e-5)}")

        torch.manual_seed(42)
        model = nn.Linear(5,5).to(torch.float32).to("cuda")

        torch.manual_seed(42)
        model2 = Linear(5,5).to(torch.float32).to("cuda")

        logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)}")
        logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)}")

        params = [model.weight, model.bias]
        optimizer = optim.SGD(params,lr=1e-2,momentum=0.7)

        params2 = [model2.weight, model2.bias]
        optimizer2 = Sgd(params2,lr=1e-2,momentum=0.7)

        criterion = nn.MSELoss()
        criterion2 = MseLoss()

        iters = 10
        for iter in range(iters):

            optimizer.zero_grad()
            optimizer2.zero_grad()

            logger.info(f">>> iter: {iter}")
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()

            y_pred2 = model2(X2)
            loss2 = criterion2(y_pred2, y2)
            loss2.backward()

            with torch.no_grad():
                logger.debug(">>> Similarity model's weight & bias before optimizer step")
                logger.info(f"loss:{loss}")
                logger.info(f"loss2:{loss2}")
                logger.debug(f"{torch.allclose(loss.data,loss2.data.to(torch.float32),atol=1)}")
                logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-1)}")
                logger.debug(f"{torch.allclose(model.weight.grad,model2.weight.grad,atol=1e-1)}")
                logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-1)}")
                logger.debug(f"{torch.allclose(model.bias.grad,model2.bias.grad,atol=1e-1)}")

                # print("model weight data:\n",model.weight.data)
                # print("model2 weight data:\n",model2.weight.data)
                # print("model weight grad:\n",model.weight.grad)
                # print("model2 weight grad:\n",model2.weight.grad)
                # print("model bias data:\n",model.bias.data)
                # print("model2 bias data:\n",model2.bias.data)
                # print("model bias grad:\n",model.bias.grad)
                # print("model2 bias grad:\n",model2.bias.grad)

            optimizer.step()
            optimizer2.step()

            with torch.no_grad():
                logger.debug("Similarity model's weight & bias after optimizer step")

                logger.debug(f"model weight data:\n{model.weight.data}")
                logger.debug(f"model2 weight data:\n{model2.weight.data}")
                assert torch.allclose(model.weight.data,model2.weight.data,atol=1e-1)

                logger.debug(f"model bias data:\n{model.bias.data}")
                logger.debug(f"model2 bias data:\n{model2.bias.data}")
                assert torch.allclose(model.bias.data,model2.bias.data,atol=1e-1)

    def tearDown(self) -> None:
        return super().tearDown()
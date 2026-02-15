import unittest
import numpy as np
import torch
import torch.nn.functional as F
import logging
import random
import torch.nn as nn

import sys 
import os
from torch_custom.nn import Dropout, Dyt 
from torch_custom.math import Sum
from torch_custom.gpt import FeedForward, AttentionHead, MultiheadAttention ,Block, Embeddings,GPT2Config,GPT2
from tests.python.util import (FeedForwardAnswer,ATConfig,
                                   AttentionHeadAnswer, MultiheadAttentionAnswer, BlockAnswer,
                                   EmbeddingsAnswer)
from tests.python.gpt2_fp32 import GPT2Answer, GPT2ConfigAnswer
from torch_custom.optim import AdamW, Sgd
from torch import optim

from torch_custom.nn import cross_entropy
import torch.nn.functional as F
import copy

logger = logging.getLogger(__name__)

#from gpt2_bf16 import AttentionHead, ATConfig, MultiheadAttention, MLP, Block,Embedding

class TestAttentionHead(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        config = ATConfig()

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda").to(torch.float32)

        torch.manual_seed(42)
        attn_sm = AttentionHead(config)
        out_sm = attn_sm(x)
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")

        torch.manual_seed(42)
        attn = AttentionHeadAnswer(config)
        out = attn(x)
        logger.info(f"out ({out.shape}):\n{out}")

        assert torch.allclose(out_sm.data, out.data, atol=1e-02)

    def test_backward(self):
        config = ATConfig()

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda").to(torch.float32)

        torch.manual_seed(42)
        attn_sm = AttentionHead(config)
        out_sm = attn_sm(x)
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")
        sum_sm = Sum(debug=True)
        out_sm = sum_sm(out_sm)
        with torch.no_grad():
            logger.info(f"\nsum out_sm:{out_sm}")
        out_sm.backward()

        logger.info(f"\nattn_sm.c_attn.weight.grad:\n{attn_sm.c_attn.weight.grad}")
        logger.info(f"\nattn_sm.c_attn.bias.grad:\n{attn_sm.c_attn.bias.grad}")

        torch.manual_seed(42)
        attn = AttentionHeadAnswer(config)
        out = attn(x)
        logger.info(f"out ({out.shape}):\n{out}")
        out = out.sum()
        with torch.no_grad():
            logger.debug(f"\nout:{out}")
        out.backward()

        logger.info(f"\nattn.c_attn.weight.grad:\n{attn.c_attn.weight.grad}")
        logger.info(f"\nattn.c_atnn.bias.grad:\n{attn.c_attn.bias.grad}")

        assert torch.allclose(attn_sm.c_attn.weight.grad, attn.c_attn.weight.grad, atol=1e-1)
        assert torch.allclose(attn_sm.c_attn.bias.grad, attn.c_attn.bias.grad, atol=1e-1)       #TODO: check here


    def tearDown(self) -> None:
        return super().tearDown()

class TestMultiheadAttention(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        config = ATConfig()
        config.attn_pdrop = 0

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda").to(torch.float32)

        torch.manual_seed(config.seed)
        attn_sm = MultiheadAttention(config)
        out_sm = attn_sm(x.to(torch.float32))
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        attn = MultiheadAttentionAnswer(config)
        out = attn(x)
        logger.info(f"out ({out.shape}):\n{out}")

        assert torch.allclose(out_sm.data, out.data, atol=1e-02)

    def test_backward(self):
        config = ATConfig()
        config.attn_pdrop = 0

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda").to(torch.float32)

        torch.manual_seed(config.seed)
        attn_sm = MultiheadAttention(config)
        out_sm = attn_sm(x.to(torch.float32))
        # logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")
        sum_sm = Sum(debug=False)
        loss_sm = sum_sm(out_sm)
        loss_sm.backward()

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        attn = MultiheadAttentionAnswer(config)
        out = attn(x)
        # logger.info(f"out ({out.shape}):\n{out}")
        torch.Tensor.retain_grad(out)
        loss = torch.sum(out)
        loss.backward()

        logger.info(f"attn_sm.attn.c_attn.weight.grad ({attn_sm.attn.c_attn.weight.grad.shape}):\n{attn_sm.attn.c_attn.weight.grad}")
        logger.info(f"attn.attn.c_attn.weight.grad ({attn.attn.c_attn.weight.grad.shape}):\n{attn.attn.c_attn.weight.grad}")

        assert torch.allclose(attn_sm.attn.c_attn.weight.grad, attn.attn.c_attn.weight.grad, atol=1e-1)
        logger.debug(f"attn.attn.c_attn.weight.grad isclose: \n{torch.isclose(attn_sm.attn.c_attn.weight.grad,attn.attn.c_attn.weight.grad,atol=1e-1)}")
        assert torch.allclose(attn_sm.attn.c_attn.bias.grad, attn.attn.c_attn.bias.grad, atol=1e-1)  
        assert torch.allclose(attn_sm.c_proj.weight.grad, attn.c_proj.weight.grad, atol=1e-1)
        assert torch.allclose(attn_sm.c_proj.bias.grad, attn.c_proj.bias.grad, atol=1e-1)  

class TestFeedForward(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        config = ATConfig()
        config.resid_pdrop = 0

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda").to(torch.float32)

        torch.manual_seed(config.seed)
        mlp_sm = FeedForward(config)
        out_sm = mlp_sm(x)
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        mlp = FeedForwardAnswer(config)
        out = mlp(x)
        logger.info(f"out ({out.shape}):\n{out}")

        assert torch.allclose(out_sm.data, out.data, atol=1e-02)

    def test_backward(self):
        config = ATConfig()
        config.attn_pdrop = 0

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda").to(torch.float32)

        torch.manual_seed(config.seed)
        mlp_sm = FeedForward(config)
        out_sm = mlp_sm(x)
        # logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")
        sum_sm = Sum(debug=False)
        loss_sm = sum_sm(out_sm)
        loss_sm.backward()

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        mlp = FeedForwardAnswer(config)
        out = mlp(x)
        # logger.info(f"out ({out.shape}):\n{out}")
        torch.Tensor.retain_grad(out)
        loss = torch.sum(out)
        loss.backward()

        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")
        logger.info(f"out ({out.shape}):\n{out}")

        logger.debug(f"mlp_sm.c_fc.weight.grad ({mlp_sm.c_fc.weight.grad.shape}):\n{mlp_sm.c_fc.weight.grad}")
        logger.debug(f"mlp.c_fc.weight.grad ({mlp.c_fc.weight.grad.shape}):\n{mlp.c_fc.weight.grad}")
        logger.debug(f"mlp_sm.c_proj.weight.grad ({mlp_sm.c_proj.weight.grad.shape}):\n{mlp_sm.c_proj.weight.grad}")
        logger.debug(f"mlp.c_proj.weight.grad ({mlp.c_proj.weight.grad.shape}):\n{mlp.c_proj.weight.grad}")
        logger.debug(f"mlp_sm.c_fc.bias.grad ({mlp_sm.c_fc.bias.grad.shape}):\n{mlp_sm.c_fc.bias.grad}")
        logger.debug(f"mlp.c_fc.bias.grad ({mlp.c_fc.bias.grad.shape}):\n{mlp.c_fc.bias.grad}")
        logger.debug(f"mlp_sm.c_proj.bias.grad ({mlp_sm.c_proj.bias.grad.shape}):\n{mlp_sm.c_proj.bias.grad}")
        logger.debug(f"mlp.c_proj.bias.grad ({mlp.c_proj.bias.grad.shape}):\n{mlp.c_proj.bias.grad}")

        assert torch.allclose(mlp_sm.c_fc.weight.grad, mlp.c_fc.weight.grad, atol=1e-01)
        assert torch.allclose(mlp_sm.c_fc.bias.grad, mlp.c_fc.bias.grad, atol=1e-01)
        assert torch.allclose(mlp_sm.c_proj.weight.grad, mlp.c_proj.weight.grad, atol=1e-01)
        logger.debug(f"mlp.c_proj.weight.grad isclose: \n{torch.isclose(mlp_sm.c_proj.weight.grad,mlp.c_proj.weight.grad,atol=1e-01)}")
        assert torch.allclose(mlp_sm.c_proj.bias.grad, mlp.c_proj.bias.grad, atol=1e-01)
        logger.debug(f"mlp.c_proj.bias.grad isclose: \n{torch.isclose(mlp_sm.c_proj.bias.grad,mlp.c_proj.bias.grad,atol=1e-01)}")

class TestBlock(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        config = ATConfig()
        config.resid_pdrop = 0
        config.attn_pdrop = 0

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to(torch.float32).to("cuda")

        torch.manual_seed(config.seed)
        # print("\nblock_sm")
        block = Block(config)
        out_sm = block(x)
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")

        x1 =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                                [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        x1 = x1.to(torch.float32).to("cuda")
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        # print("block")

        block = BlockAnswer(config)
        out = block(x1)
        logger.info(f"out ({out.shape}):\n{out}")

        assert torch.allclose(out_sm.data, out.data, atol=1e-02)

    def test_backward(self):
        config = ATConfig()
        config.attn_pdrop = 0

        x =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        logger.debug(f"x ({x.shape}):\n{x}")
        torch.Tensor.retain_grad(x)
        x = x.to(torch.float32).to("cuda")

        torch.manual_seed(config.seed)
        block_sm = Block(config,debug=True)
        out_sm = block_sm(x)
        # logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")
        sum_sm = Sum(debug=False)
        loss_sm = sum_sm(out_sm)
        loss_sm.backward()

        x1 =  torch.Tensor([[[0.1,0.2,0.3,0.4],[0.5,0.6,0.7,0.8],[0.9,1.0,1.1,1.2]],
                           [[0.2,0.3,0.4,0.5],[0.6,0.7,0.8,0.9],[1.0,1.1,1.2,1.3]]]).requires_grad_(True)
        x1 = x1.to(torch.float32).to("cuda")
        torch.Tensor.retain_grad(x1)
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        block = BlockAnswer(config)
        out = block(x1)
        # logger.info(f"out ({out.shape}):\n{out}")
        torch.Tensor.retain_grad(out)
        loss = torch.sum(out)
        loss.backward()

        # test for mlp
        logger.debug(f"block_sm.feed_forward.c_fc.weight.grad ({block_sm.feed_forward.c_fc.weight.grad.shape}):\n{block_sm.feed_forward.c_fc.weight.grad}")
        logger.debug(f"block.feed_forward.c_fc.weight.grad ({block.feed_forward.c_fc.weight.grad.shape}):\n{block.feed_forward.c_fc.weight.grad}")
        logger.debug(f"block_sm.feed_forward.c_proj.weight.grad ({block_sm.feed_forward.c_proj.weight.grad.shape}):\n{block_sm.feed_forward.c_proj.weight.grad}")
        logger.debug(f"block.feed_forward.c_proj.weight.grad ({block.feed_forward.c_proj.weight.grad.shape}):\n{block.feed_forward.c_proj.weight.grad}")
        logger.debug(f"block_sm.feed_forward.c_fc.bias.grad ({block_sm.feed_forward.c_fc.bias.grad.shape}):\n{block_sm.feed_forward.c_fc.bias.grad}")
        logger.debug(f"block.feed_forward.c_fc.bias.grad ({block.feed_forward.c_fc.bias.grad.shape}):\n{block.feed_forward.c_fc.bias.grad}")
        logger.debug(f"block_sm.feed_forward.c_proj.bias.grad ({block_sm.feed_forward.c_proj.bias.grad.shape}):\n{block_sm.feed_forward.c_proj.bias.grad}")
        logger.debug(f"block.feed_forward.c_proj.bias.grad ({block.feed_forward.c_proj.bias.grad.shape}):\n{block.feed_forward.c_proj.bias.grad}")

        assert torch.allclose(block_sm.feed_forward.c_fc.weight.grad, block.feed_forward.c_fc.weight.grad, atol=1e-01)
        assert torch.allclose(block_sm.feed_forward.c_fc.bias.grad, block.feed_forward.c_fc.bias.grad, atol=1e-01)
        assert torch.allclose(block_sm.feed_forward.c_proj.weight.grad, block.feed_forward.c_proj.weight.grad, atol=1e-01)
        logger.debug(f"block_sm.feed_forward.c_proj.weight.grad isclose: \n{torch.isclose(block_sm.feed_forward.c_proj.weight.grad,block.feed_forward.c_proj.weight.grad,atol=1e-01)}")
        assert torch.allclose(block_sm.feed_forward.c_proj.bias.grad, block.feed_forward.c_proj.bias.grad, atol=1e-01)
        logger.debug(f"mlp.c_proj.bias.grad isclose: \n{torch.isclose(block_sm.feed_forward.c_proj.bias.grad,block.feed_forward.c_proj.bias.grad,atol=1e-01)}")

        # test for attn
        assert torch.allclose(block_sm.attn.attn.c_attn.weight.grad, block.attn.attn.c_attn.weight.grad, atol=1e-01)
        logger.debug(f"block_sm.attn.attn.c_attn.weight.grad isclose: \n{torch.isclose(block_sm.attn.attn.c_attn.weight.grad,block.attn.attn.c_attn.weight.grad,atol=1e-01)}")
        assert torch.allclose(block_sm.attn.attn.c_attn.bias.grad, block.attn.attn.c_attn.bias.grad, atol=1e-01)  
        assert torch.allclose(block_sm.attn.c_proj.weight.grad, block.attn.c_proj.weight.grad, atol=1e-01)
        assert torch.allclose(block_sm.attn.c_proj.bias.grad, block.attn.c_proj.bias.grad, atol=1e-01)  

        # TODO: test dx
        with torch.no_grad():
            logger.debug(f"block_sm x.grad ({block_sm.dx.data.shape}):\n{block_sm.dx.data}")
            logger.debug(f"block x1.grad ({x1.grad.shape}):\n{x1.grad}")

            assert torch.allclose(block_sm.dx.data, x1.grad, atol=1)  

class TestEmbeddings(unittest.TestCase):
    def setUp(self) -> None:
        #logging.disable(logging.FATAL)
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_forward(self):
        config = ATConfig()
        config.resid_pdrop = 0
        config.attn_pdrop = 0
        config.embed_pdrop = 0

        x =  torch.Tensor([[0,1,2,3,4,0],
                           [0,1,2,3,4,0],
                           [1,0,2,0,3,4]]).to(torch.int32)
        logger.debug(f"x ({x.shape}):\n{x}")
        x = x.to("cuda")

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        embedding_sm = Embeddings(config).to("cuda")
        out_sm = embedding_sm(x)
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        embedding = EmbeddingsAnswer(config).to("cuda")
        out = embedding(x)
        logger.info(f"out ({out.shape}):\n{out}")

        logger.debug(f"out isclose: \n{torch.isclose(out_sm,out.to(torch.float32),atol=1e-02)}")
        assert torch.allclose(out_sm.data, out.data.to(torch.float32), atol=1e-02)
    
    def test_backward(self):
        config = ATConfig()
        config.resid_pdrop = 0
        config.attn_pdrop = 0
        config.embed_pdrop = 0

        # for self-made kernel
        x =  torch.Tensor([[0,1,2,3,4,0],
                           [0,1,2,3,4,0],
                           [1,0,2,0,3,4]]).to(torch.int32)
        logger.debug(f"x ({x.shape}):\n{x}")
        # torch.Tensor.retain_grad(x)
        x = x.to("cuda")

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        embedding_sm = Embeddings(config).to("cuda")
        out_sm = embedding_sm(x)
        logger.info(f"out_sm ({out_sm.shape}):\n{out_sm}")
        sum_sm = Sum(debug=False)
        loss_sm = sum_sm(out_sm)
        logger.info(f"loss_sm ({loss_sm.shape}):\n{loss_sm}")
        loss_sm.backward()

        # for pytorch
        x1 =  torch.Tensor([[0,1,2,3,4,0],
                           [0,1,2,3,4,0],
                           [1,0,2,0,3,4]]).to(torch.int32)
        logger.debug(f"x1 ({x1.shape}):\n{x1}")
        # torch.Tensor.retain_grad(x1)
        x1 = x1.to("cuda")

        torch.manual_seed(config.seed)
        random.seed(config.seed)
        embedding = EmbeddingsAnswer(config).to("cuda")
        out = embedding(x1)
        # logger.info(f"out ({out.shape}):\n{out}")
        # torch.Tensor.retain_grad(out)
        loss = torch.sum(out)
        loss.backward()

        # compare
        logger.debug(f"out isclose: \n{torch.isclose(out_sm.to(torch.float32),out,atol=1e-01)}")
        assert torch.allclose(out_sm.data.to(torch.float32), out.data, atol=1e-01)
        logger.debug(f"embedding_sm.token_embeddings.weight.grad: \n{embedding_sm.token_embeddings.weight.grad}")
        logger.debug(f"embedding.token_embeddings.weight.grad: \n{embedding.token_embeddings.weight.grad}")
        logger.debug(f"token_embeddings weight isclose: \n{torch.isclose(embedding_sm.token_embeddings.weight.grad.to(torch.float32),embedding.token_embeddings.weight.grad,atol=1e-01)}")
        assert torch.allclose(embedding_sm.token_embeddings.weight.grad.to(torch.float32), embedding.token_embeddings.weight.grad, atol=1e-01)
        logger.debug(f"position_embeddings weight isclose: \n{torch.isclose(embedding_sm.position_embeddings.weight.grad.to(torch.float32),embedding.position_embeddings.weight.grad,atol=1e-01)}")
        logger.debug(f"Self-made position_embeddings weight:\n{embedding_sm.position_embeddings.weight.grad.to(torch.float32)}")
        logger.debug(f"fp32 position_embeddings weight:\n{embedding.position_embeddings.weight.grad}")
        assert torch.allclose(embedding_sm.position_embeddings.weight.grad.to(torch.float32), embedding.position_embeddings.weight.grad, atol=1e-01)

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

def create_gpt2_dataset():
    """create dummy dataset"""
    X = torch.randint(0,32000,(12,256))
    y = torch.randint(0,32000,(12,256))

    X = X
    y = y

    return X,y

class TestDummyTrain(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.NOTSET)
        return super().setUp()

    def test_train_gpt2(self):

        torch.manual_seed(42)
        X,y = create_gpt2_dataset()
        X = X.to("cuda")
        y = y.to("cuda")

        torch.manual_seed(42)
        X2,y2 = create_gpt2_dataset()
        X2 = X2.to("cuda")
        y2 = y2.to("cuda")

        logger.debug(f"{torch.allclose(X,X2,atol=1e-5)}")
        logger.debug(f"{torch.allclose(y,y2,atol=1e-5)}")
        
        seed=42
        config = GPT2ConfigAnswer(max_len=256,
                            seed=seed,
                            vocab_size=32000,
                            num_blocks=6,
                            hidden_size=512,
                            attn_pdrop=0.1,
                            embed_pdrop=0.1,
                            resid_pdrop=0.1,
                            num_heads=8) #TODO remove num_Blocks
        torch_fix_seed(seed)
        model = GPT2Answer(config).to(torch.float32).to("cuda")

        config2 = GPT2Config(max_len=256,
                            seed=seed,
                            vocab_size=32000,
                            num_blocks=6,
                            hidden_size =512,
                            attn_pdrop=0.1,
                            embed_pdrop=0.1,
                            resid_pdrop=0.1,
                            num_heads=8) #TODO remove num_Blocks
        torch_fix_seed(seed)
        model2 = GPT2(config2).to(torch.float32).to("cuda")

        # logger.debug(f"{torch.allclose(model.weight.data,model2.weight.data,atol=1e-2)}")
        # logger.debug(f"{torch.allclose(model.bias.data,model2.bias.data,atol=1e-2)}")

        # params = [model.weight, model.bias]
        optimizer = optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.1)

        params2 = [model2.embedding.token_embeddings.weight,
                model2.embedding.position_embeddings.weight,
                model2.ln.weight, model2.ln.bias, model2.ln.alpha, 
                model2.lm_head.weight
                ]
        for i in range(config.num_blocks):
            params2.extend([
                        model2.decoder[i].ln1.weight, model2.decoder[i].ln1.bias, model2.decoder[i].ln1.alpha,
                        model2.decoder[i].attn.attn.c_attn.weight, model2.decoder[i].attn.attn.c_attn.bias,
                        model2.decoder[i].attn.c_proj.weight, model2.decoder[i].attn.c_proj.bias,
                        model2.decoder[i].ln2.weight, model2.decoder[i].ln2.bias,model2.decoder[i].ln2.alpha,
                        model2.decoder[i].feed_forward.c_fc.weight, model2.decoder[i].feed_forward.c_fc.bias, 
                        model2.decoder[i].feed_forward.c_proj.weight, model2.decoder[i].feed_forward.c_proj.bias, 
                        ])        
        optimizer2 = AdamW(params2,lr=1e-4,weight_decay=0.1)
        #optimizer2 = optim.AdamW(model2.parameters(),lr=1e-4,weight_decay=0.1)
        iters = 100
        for iter in range(iters):

            optimizer.zero_grad()
            optimizer2.zero_grad()

            logger.info(f">>> iter: {iter}")
            y_pred = model(X)
            #print("y_pred.shape",y_pred.shape)
            #print("y.shape",y.shape)
            #print("y_pred:",y_pred)
            #print("y:",y)
            loss = F.cross_entropy(y_pred.flatten(0, 1), y.flatten())
            loss.backward()

            y_pred2 = model2(X2.to(torch.int32))
            #print("y_pred2.shape",y_pred2.shape)
            #print("y2.shape",y2.shape)
            #print("y_pred2:",y_pred2)
            #print("y2:",y2)
            logger.debug(f"Previous loss.backward()")
            # logger.debug(f"model.embedding.token_embeddings.weight.data:\n{model.embedding.token_embeddings.weight.data}")
            # logger.debug(f"model2.embedding.token_embeddings.weight.data:\n{model2.embedding.token_embeddings.weight.data}")
             
            loss2 = cross_entropy(y_pred2.flatten(0, 1), y2.flatten().to(torch.int32))
            # loss2 = F.cross_entropy(y_pred2.flatten(0, 1), y2.flatten())
            loss2.backward()

            # print(f"self.embedding.token_embeddings.weight shape:{model2.embedding.token_embeddings.weight.shape}")
            # print(f"self.lm_head.weight shape:{model2.lm_head.weight.shape}")
            # print(model2.embedding.token_embeddings.weight)
            # print(model2.lm_head.weight)   
            # print(model2.embedding.token_embeddings.weight.data)
            # print(model2.lm_head.weight.data)   
            # print(model2.embedding.token_embeddings.weight.grad)
            # print(model2.lm_head.weight.grad)   
            # print(model2.embedding.token_embeddings.weight.data_ptr())
            # print(model2.lm_head.weight.data_ptr())   
            # print(model2.embedding.token_embeddings.weight.data.data_ptr())
            # print(model2.lm_head.weight.data.data_ptr())   
            # print(model2.embedding.token_embeddings.weight.grad.data_ptr())
            # print(model2.lm_head.weight.grad.data_ptr())   


            with torch.no_grad():
                logger.debug(">>> Similarity model's weight & bias before optimizer step")
                logger.info(f"loss:{loss}")
                logger.info(f"loss2:{loss2}")
                logger.debug(f">>> data")
                logger.debug(f"y.data:\n{y.data}")
                logger.debug(f"y2.data:\n{y2.data}")
                # count 0 in y2
                # logger.info(f"0 number of y2:{torch.sum(y2==0).item()}")
                logger.debug(f"model.embedding.token_embeddings.weight.data:\n{model.embedding.token_embeddings.weight.data}")
                logger.debug(f"model2.embedding.token_embeddings.weight.data:\n{model2.embedding.token_embeddings.weight.data}")
                logger.debug(f"model.embedding.position_embeddings.weight.data:\n{model.embedding.position_embeddings.weight.data}")
                logger.debug(f"model2.embedding.position_embeddings.weight.data:\n{model2.embedding.position_embeddings.weight.data}")
                # logger.debug(f"model.ln.weight.data:\n{model.ln.weight.data}")
                # logger.debug(f"model2.ln.weight.data:\n{model2.ln.weight.data}")
                # logger.debug(f"model.ln.bias.data:\n{model.ln.bias.data}")
                # logger.debug(f"model2.ln.bias.data:\n{model2.ln.bias.data}")
                # logger.debug(f"model.ln.alpha.data:\n{model.ln.alpha.data}")
                # logger.debug(f"model2.ln.alpha.data:\n{model2.ln.alpha.data}")
                # logger.debug(f"model.lm_head.weight.data:\n{model.lm_head.weight.data}")
                # logger.debug(f"model2.lm_head.weight.data:\n{model2.lm_head.weight.data}")

                logger.debug(f">>> grad")
                logger.debug(f"model.embedding.token_embeddings.weight.grad:\n{model.embedding.token_embeddings.weight.grad}")
                logger.debug(f"model2.embedding.token_embeddings.weight.grad:\n{model2.embedding.token_embeddings.weight.grad}")
                logger.debug(f"model.embedding.position_embeddings.weight.grad:\n{model.embedding.position_embeddings.weight.grad}")
                logger.debug(f"model2.embedding.position_embeddings.weight.grad:\n{model2.embedding.position_embeddings.weight.grad}")
                # logger.debug(f"model.ln.weight.grad:\n{model.ln.weight.grad}")
                # logger.debug(f"model2.ln.weight.grad:\n{model2.ln.weight.grad}")
                # logger.debug(f"model.ln.bias.grad:\n{model.ln.bias.grad}")
                # logger.debug(f"model2.ln.bias.grad:\n{model2.ln.bias.grad}")
                # logger.debug(f"model.ln.alpha.grad:\n{model.ln.alpha.grad}")
                # logger.debug(f"model2.ln.alpha.grad:\n{model2.ln.alpha.grad}")
                # logger.debug(f"model.lm_head.weight.grad:\n{model.lm_head.weight.grad}")
                # logger.debug(f"model2.lm_head.weight.grad:\n{model2.lm_head.weight.grad}")
                # # logger.debug(f"model.dlogits:\n{model.dlogits}")
                # logger.debug(f"model2.dlogits:\n{model2.dlogits}")
                # assert torch.allclose(model2.dlogits, model.dlogits.to(torch.float32), atol=1e-02)

                # assert  (torch.all(~(torch.isnan(model2.embedding.token_embeddings.weight.grad)))), "`nan` is included."
                # assert  (torch.all(~(torch.isnan(model2.embedding.position_embeddings.weight.grad)))), "`nan` is included."
                # assert  (torch.all(~(torch.isnan(model2.ln.weight.grad)))), "Linear Backward:`nan` is included."
                # assert  (torch.all(~(torch.isnan(model2.ln.bias.grad)))), "Linear Backward:`nan` is included."
                # assert  (torch.all(~(torch.isnan(model2.ln.alpha.grad)))), "Linear Backward:`nan` is included."
                # assert  (torch.all(~(torch.isnan(model2.lm_head.weight.grad)))), "Linear Backward:`nan` is included."
                # assert torch.allclose(model2.lm_head.weight.grad, model.lm_head.weight.grad.to(torch.float32), atol=1e-02)


            """
                for i in range(config.num_blocks):
                    logger.debug(f">>> data")
                    logger.debug(f"model.decoder[{i}].ln1.weight.data:\n{model.decoder[i].ln1.weight.data}")
                    logger.debug(f"model2.decoder[{i}].ln1.weight.data:\n{model2.decoder[i].ln1.weight.data}")
                    logger.debug(f"model.decoder[{i}].ln1.bias.data:\n{model.decoder[i].ln1.bias.data}")
                    logger.debug(f"model2.decoder[{i}].ln1.bias.data:\n{model2.decoder[i].ln1.bias.data}")
                    logger.debug(f"model.decoder[{i}].ln1.alpha.data:\n{model.decoder[i].ln1.alpha.data}")
                    logger.debug(f"model2.decoder[{i}].ln1.alpha.data:\n{model2.decoder[i].ln1.alpha.data}")
                    logger.debug(f"model.decoder[{i}].attn.attn.c_attn.weight.data:\n{model.decoder[i].attn.attn.c_attn.weight.data}")
                    logger.debug(f"model2.decoder[{i}].attn.attn.c_attn.weight.data:\n{model2.decoder[i].attn.attn.c_attn.weight.data}")
                    logger.debug(f"model.decoder[{i}].attn.attn.c_attn.bias.data:\n{model.decoder[i].attn.attn.c_attn.bias.data}")
                    logger.debug(f"model2.decoder[{i}].attn.attn.c_attn.bias.data:\n{model2.decoder[i].attn.attn.c_attn.bias.data}")
                    logger.debug(f"model.decoder[{i}].attn.c_proj.weight.data:\n{model.decoder[i].attn.c_proj.weight.data}")
                    logger.debug(f"model2.decoder[{i}].attn.c_proj.weight.data:\n{model2.decoder[i].attn.c_proj.weight.data}")
                    logger.debug(f"model.decoder[{i}].attn.c_proj.bias.data:\n{model.decoder[i].attn.c_proj.bias.data}")
                    logger.debug(f"model2.decoder[{i}].attn.c_proj.bias.data:\n{model2.decoder[i].attn.c_proj.bias.data}")
                    logger.debug(f"model.decoder[{i}].ln2.weight.data:\n{model.decoder[i].ln2.weight.data}")
                    logger.debug(f"model2.decoder[{i}].ln2.weight.data:\n{model2.decoder[i].ln2.weight.data}")
                    logger.debug(f"model.decoder[{i}].ln2.bias.data:\n{model.decoder[i].ln2.bias.data}")
                    logger.debug(f"model2.decoder[{i}].ln2.bias.data:\n{model2.decoder[i].ln2.bias.data}")
                    logger.debug(f"model.decoder[{i}].ln2.alpha.data:\n{model.decoder[i].ln2.alpha.data}")
                    logger.debug(f"model2.decoder[{i}].ln2.alpha.data:\n{model2.decoder[i].ln2.alpha.data}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_fc.weight.data:\n{model.decoder[i].feed_forward.c_fc.weight.data}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_fc.weight.data:\n{model2.decoder[i].feed_forward.c_fc.weight.data}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_fc.bias.data:\n{model.decoder[i].feed_forward.c_fc.bias.data}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_fc.bias.data:\n{model2.decoder[i].feed_forward.c_fc.bias.data}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_proj.weight.data:\n{model.decoder[i].feed_forward.c_proj.weight.data}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_proj.weight.data:\n{model2.decoder[i].feed_forward.c_proj.weight.data}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_proj.bias.data:\n{model.decoder[i].feed_forward.c_proj.bias.data}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_proj.bias.data:\n{model2.decoder[i].feed_forward.c_proj.bias.data}")

                    logger.debug(f">>> grad")
                    logger.debug(f"model.decoder[{i}].ln1.weight.grad:\n{model.decoder[i].ln1.weight.grad}")
                    logger.debug(f"model2.decoder[{i}].ln1.weight.grad:\n{model2.decoder[i].ln1.weight.grad}")
                    logger.debug(f"model.decoder[{i}].ln1.bias.grad:\n{model.decoder[i].ln1.bias.grad}")
                    logger.debug(f"model2.decoder[{i}].ln1.bias.grad:\n{model2.decoder[i].ln1.bias.grad}")
                    logger.debug(f"model.decoder[{i}].ln1.alpha.grad:\n{model.decoder[i].ln1.alpha.grad}")
                    logger.debug(f"model2.decoder[{i}].ln1.alpha.grad:\n{model2.decoder[i].ln1.alpha.grad}")
                    logger.debug(f"model.decoder[{i}].attn.attn.c_attn.weight.grad:\n{model.decoder[i].attn.attn.c_attn.weight.grad}")
                    logger.debug(f"model2.decoder[{i}].attn.attn.c_attn.weight.grad:\n{model2.decoder[i].attn.attn.c_attn.weight.grad}")
                    logger.debug(f"model.decoder[{i}].attn.attn.c_attn.bias.grad:\n{model.decoder[i].attn.attn.c_attn.bias.grad}")
                    logger.debug(f"model2.decoder[{i}].attn.attn.c_attn.bias.grad:\n{model2.decoder[i].attn.attn.c_attn.bias.grad}")
                    logger.debug(f"model.decoder[{i}].attn.c_proj.weight.grad:\n{model.decoder[i].attn.c_proj.weight.grad}")
                    logger.debug(f"model2.decoder[{i}].attn.c_proj.weight.grad:\n{model2.decoder[i].attn.c_proj.weight.grad}")
                    logger.debug(f"model.decoder[{i}].attn.c_proj.bias.grad:\n{model.decoder[i].attn.c_proj.bias.grad}")
                    logger.debug(f"model2.decoder[{i}].attn.c_proj.bias.grad:\n{model2.decoder[i].attn.c_proj.bias.grad}")
                    logger.debug(f"model.decoder[{i}].ln2.weight.grad:\n{model.decoder[i].ln2.weight.grad}")
                    logger.debug(f"model2.decoder[{i}].ln2.weight.grad:\n{model2.decoder[i].ln2.weight.grad}")
                    logger.debug(f"model.decoder[{i}].ln2.bias.grad:\n{model.decoder[i].ln2.bias.grad}")
                    logger.debug(f"model2.decoder[{i}].ln2.bias.grad:\n{model2.decoder[i].ln2.bias.grad}")
                    logger.debug(f"model.decoder[{i}].ln2.alpha.grad:\n{model.decoder[i].ln2.alpha.grad}")
                    logger.debug(f"model2.decoder[{i}].ln2.alpha.grad:\n{model2.decoder[i].ln2.alpha.grad}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_fc.weight.grad:\n{model.decoder[i].feed_forward.c_fc.weight.grad}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_fc.weight.grad:\n{model2.decoder[i].feed_forward.c_fc.weight.grad}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_fc.bias.grad:\n{model.decoder[i].feed_forward.c_fc.bias.grad}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_fc.bias.grad:\n{model2.decoder[i].feed_forward.c_fc.bias.grad}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_proj.weight.grad:\n{model.decoder[i].feed_forward.c_proj.weight.grad}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_proj.weight.grad:\n{model2.decoder[i].feed_forward.c_proj.weight.grad}")
                    logger.debug(f"model.decoder[{i}].feed_forward.c_proj.bias.grad:\n{model.decoder[i].feed_forward.c_proj.bias.grad}")
                    logger.debug(f"model2.decoder[{i}].feed_forward.c_proj.bias.grad:\n{model2.decoder[i].feed_forward.c_proj.bias.grad}")
                    # break

                # assert  (torch.all(~(torch.isnan(model2.dlogits)))), "`nan` is included in dlogits."
            """

            optimizer.step()
            optimizer2.step()

            with torch.no_grad():
                logger.debug("Similarity model's weight & bias after optimizer step")

    def tearDown(self) -> None:
        return super().tearDown()

if __name__ == '__main__':
    unittest.main()


import numpy as np
import torch
import torch.nn.functional as F
import logging
import random
import torch.nn as nn

import sys 
import os
import sys

import argparse
import time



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
    X = torch.randint(0,32000,(8,256))
    y = torch.randint(0,32000,(8,256))

    X = X
    y = y

    return X,y


def benchmark_gpt2(condition:str=None):

    torch.manual_seed(42)
    X,y = create_gpt2_dataset()
    X = X.to("cuda")
    y = y.to("cuda")

    seed = 42
    model = None
    optimizer = None
    loss = None

    if(condition=="custom" or condition=="custom_v0.1.0"):

        if condition=="custom":
            sys.path.append("../../src/build")
            sys.path.append("../../")

            from torch_custom.nn import Dropout, Dyt 
            from torch_custom.math import Sum
            from torch_custom.gpt import FeedForward, AttentionHead, MultiheadAttention ,Block, Embeddings,GPT2Config,GPT2
            from tests.python.util import (FeedForwardAnswer,ATConfig,
                                            AttentionHeadAnswer, MultiheadAttentionAnswer, BlockAnswer,
                                            EmbeddingsAnswer)
            from tests.python.gpt2_fp32 import GPT2Answer, GPT2ConfigAnswer
            from torch_custom.optim import AdamW, Sgd
            from torch_custom.nn import cross_entropy

        else: #condition=="custom_v0.1.0"
            sys.path.append("./diy-torch-kernel/src/build")
            sys.path.append("./diy-torch-kernel")
            # sys.path.append("./diy-torch-kernel")
            from torch_custom.nn import Dropout, Dyt 
            from torch_custom.math import Sum
            from torch_custom.gpt import FeedForward, AttentionHead, MultiheadAttention ,Block, Embeddings,GPT2Config,GPT2
            from tests.python.util import (FeedForwardAnswer,ATConfig,
                                            AttentionHeadAnswer, MultiheadAttentionAnswer, BlockAnswer,
                                            EmbeddingsAnswer)
            from tests.python.gpt2_fp32 import GPT2Answer, GPT2ConfigAnswer
            from torch_custom.optim import AdamW, Sgd
            from torch_custom.nn import cross_entropy


        config = GPT2Config(max_len=256,
                seed=seed,
                vocab_size=32000,
                num_blocks=6,
                hidden_size =512,
                attn_pdrop=0.1,
                embed_pdrop=0.1,
                resid_pdrop=0.1,
                num_heads=8) #TODO remove num_Blocks
        torch_fix_seed(seed)
        model = GPT2(config).to(torch.float32).to("cuda")

        params = [model.embedding.token_embeddings.weight,
                #model.embedding.position_embeddings.weight,
                model.ln.weight, model.ln.bias, model.ln.alpha, 
                model.lm_head.weight
                ]
        for i in range(config.num_blocks):
            params.extend([
                        model.decoder[i].ln1.weight, model.decoder[i].ln1.bias, model.decoder[i].ln1.alpha,
                        model.decoder[i].attn.attn.c_attn.weight, model.decoder[i].attn.attn.c_attn.bias,
                        model.decoder[i].attn.c_proj.weight, model.decoder[i].attn.c_proj.bias,
                        model.decoder[i].ln2.weight, model.decoder[i].ln2.bias,model.decoder[i].ln2.alpha,
                        model.decoder[i].feed_forward.c_fc.weight, model.decoder[i].feed_forward.c_fc.bias, 
                        model.decoder[i].feed_forward.c_proj.weight, model.decoder[i].feed_forward.c_proj.bias, 
                        ])        
        optimizer = AdamW(params,lr=1e-4,weight_decay=0.1)

    else:
        sys.path.append("../../")
        from tests.python.gpt2_fp32 import GPT2Answer, GPT2ConfigAnswer
        from torch import optim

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
        
        # params = [model.weight, model.bias]
        optimizer = optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.1)

    iters = 10
    elapsed = []
    for iter in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad()

        print(f">>> iter: {iter}")

        y_pred = model(X.to(torch.int32))
        if(condition=="custom"):
            loss = cross_entropy(y_pred.flatten(0, 1), y.flatten().to(torch.int32))
        else:
            loss = F.cross_entropy(y_pred.flatten(0, 1), y.flatten())

        loss.backward()

        with torch.no_grad():
            print(f"loss:{loss}")

        optimizer.step()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)

    # iter 0 is warm-up, so it is excluded from the average
    print(f"avg time per iter (iter 1-{iters-1}): {sum(elapsed[1:])/(iters-1)*1000:.2f} ms")
    print(f"peak memory allocated: {torch.cuda.max_memory_allocated()/1024**2:.1f} MiB")

if __name__ == "__main__": 

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--condition",help="",default="custom")

    args = parser.parse_args()
    benchmark_gpt2(args.condition)
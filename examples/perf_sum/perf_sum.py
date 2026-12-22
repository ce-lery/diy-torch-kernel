
import numpy as np
import torch
import torch.nn.functional as F
import logging
import random
import torch.nn as nn

import sys 
import os
import sys
sys.path.append("../../")
# sys.path.append('python/')
sys.path.append("../../src/build")
from torch_custom_kernel import sum_batchwise, sum_columnwise, sum_rowwise

import argparse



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

def benchmark_sum(condition:str=None):

    torch.manual_seed(42)
    x = torch.randn((8192,8192)).to(torch.float32).to("cuda")

    if condition == "sum_columnwise":
        out = sum_columnwise(x)
        print("out:\n",out)
    elif condition == "sum_rowwise":
        out = sum_rowwise(x)
        print("out:\n",out)
    elif condition == "sum_rowwise_transpose":
        out = sum_columnwise(x.transpose(0,1))
        print("out:\n",out)
    else:
        pass
  

if __name__ == "__main__": 

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--condition",help="",default="sum_column")

    args = parser.parse_args()
    benchmark_sum(args.condition)
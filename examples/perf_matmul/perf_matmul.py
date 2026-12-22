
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
from torch_custom_kernel import matmul_forward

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

def benchmark_matmul(condition:str=None):

    torch.manual_seed(42)
    a = torch.randn((2048,8192)).to(torch.float32).to("cuda")
    b = torch.randn((8192,2048)).to(torch.float32).to("cuda")

    if condition == "matmul_custom":
        print(f"a.T ({a.T.shape}):\n",a.T)
        print(f"b ({b.shape}):\n",b)

        out = matmul_forward(a.T,b,None,False,False,True,False)
        print(f"out ({out.shape}):\n",out)

        out2 = matmul_forward(a,b.T,None,False,False,False,True)
        print(f"out2 ({out2.shape}):\n",out2)

        out3 = torch.matmul(a,b)
        print(f"out3 ({out3.shape}):\n",out3)

        out4 = matmul_forward(a.T,b.T,None,False,False,True,True)
        print(f"out4 ({out4.shape}):\n",out4)

        out5 = matmul_forward(a,b,None,False,False,False,False)
        print(f"out5 ({out5.shape}):\n",out5)

        print(torch.allclose(out,out2,atol=1e-03))
        print(torch.allclose(out,out3,atol=1e-03))
        print(torch.allclose(out2,out3,atol=1e-03))
        print(torch.allclose(out3,out4,atol=1e-03))
        print(torch.allclose(out3,out5,atol=1e-03))

        bias = torch.ones((2048,)).to(torch.float32).to("cuda")
        out6 = matmul_forward(a.T,b,bias,False,False,True,False)
        print(f"out6 ({out6.shape}):\n",out6)


    elif condition == "matmul_torch":
        out = torch.matmul(a,b)
        print(f"out ({out.shape}):\n",out)
    else:
        pass
  

if __name__ == "__main__": 

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--condition",help="",default="sum_column")

    args = parser.parse_args()
    benchmark_matmul(args.condition)

import torch
import sys
sys.path.append("../../torch_custom")
# sys.path.append('python/')
sys.path.append("../../src/build")
from linear import Linear
# from nn import MSELoss
from activation import Gelu

# import torch_fp8_cpp
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import time
import os
import argparse
import random

random.seed(0)

class Net(nn.Module):
    def __init__(self, condition):
        super(Net, self).__init__()
        self.condition = condition
        if(condition=="custom"):
            self.linear = Linear(2048, 2048, bias=False).to(torch.float32).to("cuda")
            self.gelu = Gelu()
        else:
            self.linear = nn.Linear(2048, 2048, bias=False).to(torch.float32).to("cuda")
            self.gelu = nn.GELU()

    def forward(self, x):
        x = self.linear(x)
        x = self.gelu(x)
        return x

def create_dataset():
    X = torch.rand(4096, 2048) * 10  
    y = 2 * X + 3 + torch.randn(4096, 2048) * 2  
    # X = torch.rand(100, 1) * 10  
    # y = 2 * X + 3 + torch.randn(100, 1) * 2  

    X = X
    y = y

    return X,y

def benchmark_linear(output_dir:str, condition:str=None):
    """ prepare data """
    torch.cuda.memory._record_memory_history(max_entries=100000)

    os.makedirs(output_dir,exist_ok=True)

    torch.manual_seed(42)
    X,y = create_dataset()

    X = X.to(torch.float32).to("cuda")
    y = y.to(torch.float32).to("cuda")

    model = Net(condition=condition)

    """ configure loss func & optimizer"""
    criterion = nn.MSELoss()  
    optimizer = optim.SGD(model.parameters(), lr=0.001)

    """ training model """
    epochs = 100  
    losses = []

    start_time = time.time()

    for epoch in range(epochs):
        optimizer.zero_grad()
        y_pred = model(X)
        loss = criterion(y_pred, y)
        # print("loss:",loss)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 1 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    elapsed_time = time.time()- start_time
    print(f"train time: {elapsed_time:.3f}sec")

    """ check results """
    # acquire model learnable parameters
    [w, b] = model.linear.parameters()
    #print(f"(after)learnable parameters): w = {w.item():.4f}, b = {b.item():.4f}")

    # Dump memory snapshot history to a file and stop recording
    torch.cuda.memory._dump_snapshot(f"{output_dir}_{condition}.pkl")
    torch.cuda.memory._record_memory_history(enabled=None)

if __name__ == "__main__": 

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--output_dir",help="",default="./")
    parser.add_argument("--condition",help="",default="custom")

    args = parser.parse_args()
    benchmark_linear(args.output_dir, args.condition)


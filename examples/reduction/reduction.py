import torch
from build.reduction_kernel_lib import reduction0,reduction1 

# a = torch.Tensor([1,2,3,4,5,6,7,8]).to(torch.float32).to("cuda")
# b = torch.Tensor([2,3]).to(torch.float32).to("cuda")
torch.manual_seed(42)
a = torch.randn((2,16)).to(torch.float32).to("cuda")

print(a)
print(a.shape)

sum0 = reduction0(a)
print(f"sum0: {sum0[0].item():.2f}")

sum1 = reduction1(a)
print(f"sum1: {sum1[0].item():.2f}")

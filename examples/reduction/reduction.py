import torch
from build.reduction_kernel_lib import reduction0, reduction3
#,reduction1,reduction2 

# a = torch.Tensor([1,2,3,4,5,6,7,8]).to(torch.float32).to("cuda")
# b = torch.Tensor([2,3]).to(torch.float32).to("cuda")
torch.manual_seed(42)
a = torch.randn((4096,1024)).to(torch.float32).to("cuda")

# print(a)
print(a.shape)

sum0 = reduction0(a)
print(f"sum0: {sum0[0].item():.2f}")

# torch.manual_seed(42)
# a = torch.randn((2,1024)).to(torch.float32).to("cuda")
# sum1 = reduction1(a)
# print(f"sum1: {sum1[0].item():.2f}")

# torch.manual_seed(42)
# a = torch.randn((2,1024)).to(torch.float32).to("cuda")
# sum2 = reduction2(a)
# print(f"sum2: {sum2[0].item():.2f}")

torch.manual_seed(42)
a = torch.randn((4096,1024)).to(torch.float32).to("cuda")
sum3 = reduction3(a)
print(f"sum3: {sum3[0].item():.2f}")
print(sum3)

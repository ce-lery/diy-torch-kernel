import torch
from build.add_kernel_lib import add_kernel 

# a = torch.Tensor([3,4]).to(torch.float32).to("cuda")
# b = torch.Tensor([2,3]).to(torch.float32).to("cuda")

torch.manual_seed(42)
a = torch.randn((2,24)).to(torch.float32).to("cuda")
b = torch.randn((2,24)).to(torch.float32).to("cuda")


c = add_kernel(a,b)

print(f"a: {a}")
print(f"b: {b}")
print(f"a+b = {c}")

import torch
from build.gemm_kernel_lib import cutlass_gemm 

# a = torch.Tensor([3,4]).to(torch.float32).to("cuda")
# b = torch.Tensor([2,3]).to(torch.float32).to("cuda")

print(f"------------------------------------")
torch.manual_seed(42)
a = torch.randn((2,4,24)).to(torch.float32).to("cuda")
b = torch.randn((2,24,5)).to(torch.float32).to("cuda")

c_ans = a@b
c = cutlass_gemm(a,b)

print(f"a: {a}")
print(f"b: {b}")
print(f"a@b = {c_ans}")
print(f"(cutlass_gemm)a@b = {c}")

print(f"\n------------------------------------")
torch.manual_seed(42)
a = torch.randn((4,24)).to(torch.float32).to("cuda")
b = torch.randn((24,5)).to(torch.float32).to("cuda")

c_ans = a@b
c = cutlass_gemm(a,b)

print(f"a: {a}")
print(f"b: {b}")
print(f"a@b = {c_ans}")
print(f"(cutlass_gemm)a@b = {c}")

print(f"\n------------------------------------")
torch.manual_seed(42)
a = torch.randn((2,4,24)).to(torch.float32).to("cuda")
b = torch.randn((24,5)).to(torch.float32).to("cuda")

c_ans = a@b
c = cutlass_gemm(a,b)

print(f"a: {a}")
print(f"b: {b}")
print(f"a@b = {c_ans}")
print(f"(cutlass_gemm)a@b = {c}")

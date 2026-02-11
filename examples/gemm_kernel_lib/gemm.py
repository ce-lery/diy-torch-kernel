import torch
from build.gemm_kernel_lib import cutlass_gemm 

# a = torch.Tensor([3,4]).to(torch.float32).to("cuda")
# b = torch.Tensor([2,3]).to(torch.float32).to("cuda")

print(f">>> gemm")
torch.manual_seed(42)
a = torch.randn((2,4,24)).to(torch.float32).to("cuda")
b = torch.randn((2,24,5)).to(torch.float32).to("cuda")

c_ans = a@b
c = cutlass_gemm(a,b,None,False,False)

print(f"a: {a}")
print(f"b: {b}")
print(f"a@b = {c_ans}")
print(f"(cutlass_gemm)a@b = {c}")
print(torch.allclose(c_ans,c,atol=1e-5))

print(f">>> Batch gemm")
torch.manual_seed(42)
a = torch.randn((4,24)).to(torch.float32).to("cuda")
b = torch.randn((24,5)).to(torch.float32).to("cuda")

c_ans = a@b
c = cutlass_gemm(a,b,None,False,False)

print(torch.allclose(c_ans,c,atol=1e-5))

print(f">>> Broadcast gemm")
torch.manual_seed(42)
a = torch.randn((2,4,24)).to(torch.float32).to("cuda")
b = torch.randn((24,5)).to(torch.float32).to("cuda")

c_ans = a@b
c = cutlass_gemm(a,b,None,False,False)

print(torch.allclose(c_ans,c,atol=1e-5))

print(f">>> transpose 1")
torch.manual_seed(42)
a = torch.randn((2,4,24)).to(torch.float32).to("cuda")
b = torch.randn((5,24)).to(torch.float32).to("cuda")

c_ans = a@(b.T)
c = cutlass_gemm(a,b,None,False,True)

# print(c_ans.shape)
# print(c.shape)

print(torch.allclose(c_ans,c,atol=1e-5))

print(f">>> transpose 2")
torch.manual_seed(42)
a = torch.randn((2,24,4)).to(torch.float32).to("cuda")
b = torch.randn((24,5)).to(torch.float32).to("cuda")

c_ans = a.transpose(-1,-2)@b
c = cutlass_gemm(a,b,None,True,False)

# print(c_ans.shape)
# print(c.shape)

print(torch.allclose(c_ans,c,atol=1e-5))

print(f">>> transpose 3")
torch.manual_seed(42)
a = torch.randn((2,24,4)).to(torch.float32).to("cuda")
b = torch.randn((5,24)).to(torch.float32).to("cuda")

c_ans = a.transpose(-1,-2)@(b.T)
c = cutlass_gemm(a,b,None,True,True)

# print(c_ans.shape)
# print(c.shape)

print(torch.allclose(c_ans,c,atol=1e-5))

print(f">>> bias")

torch.manual_seed(42)
a = torch.randn((2,4,24)).to(torch.float32).to("cuda")
b = torch.randn((5,24)).to(torch.float32).to("cuda")
# c = torch.randn((5,)).to(torch.float32).to("cuda")
bias = torch.Tensor([1,2,3,4,5]).to(torch.float32).to("cuda")

c_ans_without_bias = a@(b.T)
c_ans = a@(b.T)+bias
c = cutlass_gemm(a,b,bias,False,True)

# print(c_ans.shape)
# print(c.shape)

# print("c_ans_without_bias:\n",c_ans_without_bias)
# print("c_ans:\n",c_ans)
# print("c:\n",c)

print(torch.allclose(c_ans,c,atol=1e-5))
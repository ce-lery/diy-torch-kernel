import torch.nn as nn
import torch.nn.functional as F

import torch


# https://community.deeplearning.ai/t/calculating-gradient-of-softmax-function/1897/3
# https://discuss.pytorch.org/t/how-can-i-calculate-correct-softmax-gradient/212975
# https://www.anarchive-beta.com/entry/2021/09/06/103353
# https://www.anarchive-beta.com/entry/2021/09/06/100413
class Softmax(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, dim=-1):

        # Compare x and mask. If the 0 value area of mask, inplace x to value.
        # x = torch.where(mask!=0,x,value)
        return x

    # def backward(self, dx, mask):
    #     # mask is same as the mask used forward function.
    #     # Compare x and mask. If the 0 value area of mask, inplace x to value.
    #     dx = torch.where(mask!=0,dx,0)
    #     return dx

def softmax_backward_1d(softmax, grad_output):
    shape = softmax.shape
    softmax = torch.reshape(softmax, (1, -1))
    grad_output = torch.reshape(grad_output, (1, -1))
    print("softmax:",softmax)
    print("grad_output:",grad_output)
    d_softmax = softmax * torch.eye(softmax.numel()) - softmax.T @ softmax
    print("softmax * torch.eye(softmax.numel()):\n",softmax * torch.eye(softmax.numel()))
    print("softmax.T @ softmax:\n",softmax.T @ softmax)
    print("d_softmax:\n",d_softmax)
    grad = (grad_output @ d_softmax).reshape(shape)
    print("grad:\n",grad)
    return grad

def softmax_backward_2d(sft, grad_out):
    identity = torch.eye(sft.size(-1)).view(-1,sft.size(-1)**2)
    identity = torch.cat([identity for i in range(sft.size(0))], dim=0)
    print(identity)

    sft_repeat = sft.repeat(1, sft.size(-1))

    print("sft:",sft)
    print("sft_repeat:",sft_repeat)
    print("sft.shape:",sft.shape)

    sft = sft.view(-1,1,sft.size(-1))
    print("softmax * torch.eye(softmax.numel()):\n",sft_repeat * identity)
    print("softmax.T @ softmax:\n",sft.transpose(-1,-2) @ sft)
    d_sft = sft_repeat * identity - (sft.transpose(-1,-2) @ sft).view(sft.size(0),-1)
    print("d_softmax:\n",d_sft)
 
    dx = grad_out.view(-1,1,grad_out.size(-1)) @ d_sft.view(d_sft.size(0),grad_output.size(-1),-1)
    return dx.squeeze(1)

def softmax_backward_3d(sft,grad_out):
    identity = torch.eye(sft.size(-1)).view(-1,sft.size(-1)**2)
    identity = torch.cat([identity for i in range(sft.size(0)*sft.size(1))], dim=0)
    identity = identity.view(sft.size(0),sft.size(1),-1)
    print(f"identity ({identity.shape}) : \n{identity}")

    sft_repeat = sft.repeat(1,1, sft.size(-1))

    print(f"sft ({sft.shape}):\n {sft}")
    print(f"sft_repeat ({sft_repeat.shape}):\n {sft_repeat}")

    print("softmax * torch.eye(softmax.numel()):\n",sft_repeat * identity)

    sft = sft.view(sft.size(0),sft.size(1),1,sft.size(2))
    print("softmax.T @ softmax:\n",sft.transpose(-1,-2) @ sft)
    d_sft = sft_repeat * identity - (sft.transpose(-1,-2) @ sft).view(sft.size(0),sft.size(1),-1)
    print("d_softmax:\n",d_sft)
 
    dx = grad_out.view(grad_out.size(0),grad_out.size(1),1,grad_out.size(2)) @ d_sft.view(d_sft.size(0),d_sft.size(1),grad_output.size(-1),-1)
    return dx.squeeze(2)


def softmax_backward_4d(sft,grad_out):
    print("softmax backward initial grad_out:\n",grad_out)
    print("softmax backward initial sft:\n",sft)

    identity = torch.eye(sft.size(-1)).view(-1,sft.size(-1)**2)
    print(f"identity ({identity.shape}) : \n{identity}")

    identity = torch.cat([identity for i in range(int(sft.numel()/sft.size(-1)))], dim=0)
    identity = identity.view(sft.size(0),sft.size(1),sft.size(2),-1)
    print(f"identity ({identity.shape}) : \n{identity}")

    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,3])

    # sft_repeat = sft.repeat(1,1,1, sft.size(-1))
    # sft_repeat2 = sft.view(sft.size(0),sft.size(1),1,-1)
    d_sft = sft.unsqueeze(-2)
    print(f"d_sft ({d_sft.shape}):\n {d_sft}")  # d_sft: torch.Size([4,1,2,1,3])

    # sft_repeat2 = sft_repeat2.expand(sft.size(0),sft.size(1),sft.size(2),sft.size(3),sft.size(3))
    d_sft = d_sft.expand(-1,-1,-1,sft.size(3),-1)
    print(f"d_sft2 ({d_sft.shape}):\n {d_sft}")  # d_sft: torch.Size([4,1,2,3,3])
    d_sft = d_sft.reshape(sft.size(0),sft.size(1),sft.size(2),-1)

    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,3])
    # print(f"sft_repeat ({sft_repeat.shape}):\n {sft_repeat}")
    print(f"d_sft ({d_sft.shape}):\n {d_sft}")  # d_sft: torch.Size([4,1,2,9])

    #print("softmax * torch.eye(softmax.numel()):\n",sft_repeat * identity)
    #sft = sft.view(sft.size(0),sft.size(1),sft.size(2),1,sft.size(3))
    sft = sft.unsqueeze(-2)
    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,1,3])
    #print("softmax.T @ softmax:\n",sft.transpose(-1,-2) @ sft)
    #print("sft_repeat * identity.shape",(sft_repeat * identity).shape)
    #print("softmax.T @ softmax shape",(sft.transpose(-1,-2) @ sft).shape)
    #print("changed shape",((sft.transpose(-1,-2) @ sft).view(sft.size(0),sft.size(1),sft.size(2),-1)).shape)
    d_sft = d_sft * identity - (sft.transpose(-1,-2) @ sft).view(sft.size(0),sft.size(1),sft.size(2),-1)   
    print(f"d_sft3 ({d_sft.shape}):\n {d_sft}")
 
    grad_out = grad_out.unsqueeze(-2)
    print(f"grad_out ({grad_out.shape}):\n {grad_out}")

    #print("grad_out.shape",grad_out.shape)
    #print("d_sft.shape",d_sft.shape)
    print("d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1) shape",(d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)).shape) # torch.Size([4,1,2,3,3])
    print("d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1) :\n",(d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)))

    grad_out = grad_out @ d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)
    print("grad_out:\n",grad_out.squeeze(-2))

    return grad_out.squeeze(-2)

def softmax_backward_4d2(sft,grad_out):
    #d_sft = d_sft * identity - (sft.transpose(-1,-2) @ sft).view(sft.size(0),sft.size(1),sft.size(2),-1)   
    #print(f"d_sft ({d_sft.shape}):\n {d_sft}")

    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,3])
    d_sft = torch.empty((sft.size(0),sft.size(1),sft.size(2),sft.size(3),sft.size(3)))
    for a in range(sft.size(0)):
        for b in range(sft.size(1)):
            for c in range(sft.size(2)): 
                for i in range(sft.size(3)):
                    for j in range(sft.size(3)):
                        d_sft[a][b][c][i][j] = -sft[a][b][c][i]*sft[a][b][c][j]
                        d_sft[a][b][c][i][j] += sft[a][b][c][i] if i==j else 0
    # x[i][j] = -sft[i]*sft[j]
    # x[i][j] + =if i==j ?  sft[i]: 0
    print(f"out_ex ({d_sft.shape}):\n {d_sft}")
    d_sft = d_sft.view(sft.size(0),sft.size(1),sft.size(2),-1)
    grad_out = grad_out.unsqueeze(-2)
    print(f"grad_out ({grad_out.shape}):\n {grad_out}")

    #print("d_sft.shape",d_sft.shape)
    print("d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1) shape",(d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)).shape) # torch.Size([4,1,2,3,3])
    print("d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1) :\n",(d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)))

    grad_out = grad_out @ d_sft.view(d_sft.size(0),d_sft.size(1),d_sft.size(2),grad_out.size(-1),-1)
    grad_out = grad_out.squeeze(-2)
    print(f"grad_out ({grad_out.shape}):\n {grad_out}")

    return grad_out

def softmax_backward_4d3(sft,dout):
    #d_sft = d_sft * identity - (sft.transpose(-1,-2) @ sft).view(sft.size(0),sft.size(1),sft.size(2),-1)   
    #print(f"d_sft ({d_sft.shape}):\n {d_sft}")

    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,3])
    print(f"dout ({dout.shape}):\n {dout}")

    dx = torch.empty((sft.size(0),sft.size(1),sft.size(2),sft.size(3)))
    for a in range(sft.size(0)):
        for b in range(sft.size(1)):
            for c in range(sft.size(2)): 
                for i in range(sft.size(3)):
                    """
                    dx[a][b][c][i] = dout[a][b][c][i]*sft[a][b][c][i] # This is same as `+sft[a][b][c][i]` in case of i==j
                    for j in range(sft.size(3)):
                        dx[a][b][c][i] += (-dout[a][b][c][j]*sft[a][b][c][i]*sft[a][b][c][j])
                    """
                    sum = 0
                    for j in range(sft.size(3)):
                        sum += (dout[a][b][c][j]*sft[a][b][c][j])
                    dx[a][b][c][i] = dout[a][b][c][i]*sft[a][b][c][i] - sft[a][b][c][i]*sum
                    
                    
    return dx

def softmax_backward_4d4(sft,dout):

    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,3])
    print(f"dout ({dout.shape}):\n {dout}") # sft: torch.Size([4,1,2,3])

    dx = torch.empty((sft.size(0),sft.size(1),sft.size(2),sft.size(3)))

    grad = sft*dout # Hadmard Product
    print(f"grad ({grad.shape}):\n {grad}") # sft: torch.Size([4,1,2,3])

    print(f"sft ({sft.shape}):\n {sft}")    # sft: torch.Size([4,1,2,3])

    for a in range(sft.size(0)):
        for b in range(sft.size(1)):
            for c in range(sft.size(2)): 
                for i in range(sft.size(3)):
                    """
                    dx[a][b][c][i] = dout[a][b][c][i]*sft[a][b][c][i] # This is same as `+sft[a][b][c][i]` in case of i==j
                    for j in range(sft.size(3)):
                        dx[a][b][c][i] += (-dout[a][b][c][j]*sft[a][b][c][i]*sft[a][b][c][j])
                    """
                    """
                    sum = 0
                    for j in range(sft.size(3)):
                        sum += (dout[a][b][c][j]*sft[a][b][c][j])
                    dx[a][b][c][i] = dout[a][b][c][i]*sft[a][b][c][i] - sft[a][b][c][i]*sum
                    """
                    # same as pytorch implementation
                    # https://github.com/pytorch/pytorch/blob/638603aafeb4d9309952250b93a447722e1be248/aten/src/ATen/native/cuda/PersistentSoftmax.cuh#L293
                    sum = 0
                    for j in range(sft.size(3)):
                        sum += (grad[a][b][c][j])
                    dx[a][b][c][i] = grad[a][b][c][i] - sft[a][b][c][i]*sum
                    print(f"i:{i}, dout:{grad[a][b][c][i]},out:{sft[a][b][c][i]},sum:{sum}->dx:{dx[a][b][c][i]}")
                    
    return dx


if __name__ == '__main__':

    print("\n>>>>>>>>>>>>>>>>>>>>>> self make masked_fill 4d backward")
    x = torch.Tensor([[[[1,0,0],[0,1,0]]],
                    [[[1,0,0],[0,1,0]]],
                    [[[1,0,0],[0,1,0]]],
                    [[[1,0,0],[0,1,0]]]]).requires_grad_(True)
    print(f"x ({x.shape}) :\n{x}")

    scores = F.softmax(x,dim=-1)
    torch.Tensor.retain_grad(scores)
    print(f"scores ({scores.shape}) :\n{scores}")

    y = scores

    print(y[0][0][0][0])
    y[1][0][0][1].backward()

    with torch.no_grad():
        print("scores.grad:",scores.grad)
        print("x.grad:",x.grad)

    grad_output = torch.Tensor([[[[0,0,0],[0,0,0]]],
                                [[[0,1,0],[0,0,0]]],
                                [[[0,0,0],[0,0,0]]],
                                [[[0,0,0],[0,0,0]]]])
    print(f"grad_output ({grad_output.shape}) :\n{grad_output}")
    print(f"softmax ({scores.shape}) :\n{scores}")
    softmax_sm_backward = softmax_backward_4d(scores.data,grad_output)
    print(softmax_sm_backward)

    print(torch.allclose(softmax_sm_backward, x.grad, atol=1e-03))

    grad_output = torch.Tensor([[[[0,0,0],[0,0,0]]],
                                [[[0,1,0],[0,0,0]]],
                                [[[0,0,0],[0,0,0]]],
                                [[[0,0,0],[0,0,0]]]])
    print(f"grad_output ({grad_output.shape}) :\n{grad_output}")
    print(f"softmax ({scores.shape}) :\n{scores}")
    softmax_sm_backward2 = softmax_backward_4d2(scores.data,grad_output)
    print(softmax_sm_backward2)
    print(torch.allclose(softmax_sm_backward2, softmax_sm_backward, atol=1e-03))

    scores = torch.Tensor([[[1.0000,0.0000,0.0000],[0.3729,0.6271,0.0000],[ 0.1006,0.2331,0.6662]],
                       [[1.0000,0.0000,0.0000],[0.3543,0.6457,0.0000],[0.1020,0.2559,0.6421]],
                       [[1.0000,0.0000,0.0000],[0.3729,0.6271,0.0000],[ 0.1006,0.2331,0.6662]],
                       [[1.0000,0.0000,0.0000],[0.3543,0.6457,0.0000],[0.1020,0.2559,0.6421]]])
    scores = scores.view(2,2,3,3)
    print(f"softmax ({scores.shape}) :\n{scores}")

    grad_output = torch.Tensor([[[0.5,1.3,2.1],[0.5,1.3,2.1],[0.5,1.3,2.1]],
                                [[0.7,1.5,2.3],[0.7,1.5,2.3],[0.7,1.5,2.3]],
                                [[0.7,1.5,2.3],[0.7,1.5,2.3],[0.7,1.5,2.3]],
                                [[0.5,1.3,2.1],[0.5,1.3,2.1],[0.5,1.3,2.1]]])
    grad_output = grad_output.view(2,2,3,3)
    print(f"grad_output ({grad_output.shape}) :\n{grad_output}")
    softmax_sm_backward2 = softmax_backward_4d2(scores,grad_output)
    print(softmax_sm_backward2)
    print(f"softmax_sm_backward2 ({softmax_sm_backward2.shape}) :\n{softmax_sm_backward2}")

    dout = torch.Tensor([[[0.5,1.3,2.1],[0.5,1.3,2.1],[0.5,1.3,2.1]],
                                [[0.7,1.5,2.3],[0.7,1.5,2.3],[0.7,1.5,2.3]],
                                [[0.7,1.5,2.3],[0.7,1.5,2.3],[0.7,1.5,2.3]],
                                [[0.5,1.3,2.1],[0.5,1.3,2.1],[0.5,1.3,2.1]]])
    dout = dout.view(2,2,3,3)
    print(f"grad_output ({dout.shape}) :\n{dout}")
    softmax_sm_backward3 = softmax_backward_4d3(scores,dout)
    print(softmax_sm_backward3)
    print(f"softmax_sm_backward3 ({softmax_sm_backward3.shape}) :\n{softmax_sm_backward3}")

    print(torch.allclose(softmax_sm_backward2, softmax_sm_backward3, atol=1e-03))

    dout = torch.Tensor([[[0.5,1.3,2.1],[0.5,1.3,2.1],[0.5,1.3,2.1]],
                                [[0.7,1.5,2.3],[0.7,1.5,2.3],[0.7,1.5,2.3]],
                                [[0.7,1.5,2.3],[0.7,1.5,2.3],[0.7,1.5,2.3]],
                                [[0.5,1.3,2.1],[0.5,1.3,2.1],[0.5,1.3,2.1]]])
    dout = dout.view(2,2,3,3)
    print(f"grad_output ({dout.shape}) :\n{dout}")
    softmax_sm_backward4 = softmax_backward_4d4(scores,dout)
    print(softmax_sm_backward4)
    print(f"softmax_sm_backward4 ({softmax_sm_backward4.shape}) :\n{softmax_sm_backward4}")

    print(torch.allclose(softmax_sm_backward2, softmax_sm_backward4, atol=1e-03))

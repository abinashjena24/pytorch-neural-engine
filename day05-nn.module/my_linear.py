import torch
import torch.nn as nn

class MyLinear(nn.Module):

    def __init__(self,in_feat,out_feat):
        super().__init__()
        
        self.weight = nn.Parameter(torch.randn(out_feat,in_feat))
        
        self.bias = nn.Parameter(torch.randn(out_feat))


    def forward(self, x):
        return x@self.weight.T + self.bias
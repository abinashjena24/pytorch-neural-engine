import torch


a=torch.arange(1,5).reshape(2,2)
b=torch.arange(1,5).reshape(2,2)

print(a*b)
print(torch.matmul(a,b))
print("a@b:",a@b)

t1 = torch.randn(5, 3, 4)
# 3d tensor (bathces/block,row,column)
t2 = torch.randn(5, 4, 2)
print(torch.bmm(t1,t2))
x=torch.bmm(t1,t2)
print(x.shape)

v = torch.tensor([1, 2, 3])

out = v + 10 #stay v out
print("out of place:",out)
print(v.add(10))
print(v)
print(v.add_(10))
print(v)
import torch

a=torch.ones(3,3)
print("one",a)
print(a.shape)
print(a.dtype)

b=torch.eye(4)
print(b)
print(b.dtype)

c=torch.rand(10)
print(c)

d=torch.randn(10)
print(d)

e=torch.arange(1,101)#as 101 is excluded
print(e)

f = torch.tensor([1, 2, 3, 4, 5])

print(f)
print(f.dtype)

g=f.float()
print(g)
print(g.dtype)
import torch

x=torch.arange(1,17).reshape(4,4)
print(x)
print(x[:,1])
print(x[0:2,:])
print(x[-1, :])
#last two row
print(x[(-1,-2),:])

print(x[2:4, 2:4])
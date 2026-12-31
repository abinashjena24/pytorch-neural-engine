import torch
x=torch.tensor(2.0,requires_grad=True)
print(x)

y=3*x+2
z=y**2
print("output:",z.item())
z.backward()
print("gradient:",x.grad)
z.backward()
print(z)
import torch

x=torch.tensor(3.0,requires_grad=True)
y=y = 2*x**3 + 4*x + 1
print(x.is_leaf,y.is_leaf,y.grad_fn)
y.backward()
print(x.grad)


y=x*2
y.retain_grad()
y.backward(retain_graph=True)
print(y.grad)
if x.grad is not None:
    x.grad.zero_()
y.backward()
print(y.grad)
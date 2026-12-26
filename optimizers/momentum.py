def loss(w):
    return (w - 5) ** 2

def gradient(w):
    return 2 * (w - 5)

def momentum(w,lr,beta,steps):
    velocity = 0
    weights = []
    for step in range(steps):
        grad = gradient(w)
        
        velocity = beta * velocity + grad
        w = w-lr*velocity
        weights.append(w)
        
    return weights


#Pytorch check
import torch
import pytest

ours = momentum(2.0, lr=0.1, beta=0.9, steps=20)

w = torch.tensor(2.0, requires_grad=True)

opt = torch.optim.SGD([w],lr=0.1,momentum=0.9)

theirs =[]

for _ in range(20):
    opt.zero_grad()
    loss = (w - 5) ** 2
    loss.backward()
    opt.step()
    theirs.append(w.item())

assert ours == pytest.approx(theirs, rel=1e-5)
print("Momentum matches torch.optim.SGD")

print("Final weight:", ours[-1])
print("Final loss:", loss(ours[-1]))
print("Momentum matches torch.optim.SGD")
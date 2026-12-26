
def loss(w):
    return (w - 5) ** 2


def gradient(w):
    return 2 * (w - 5)


def rmsprop(w, lr=0.01, beta=0.9, eps=1e-8, steps=20):
    square_avg = 0
    weights = []

    for step in range(steps):
        grad = gradient(w)

        square_avg = beta * square_avg + (1 - beta) * grad**2

        w = w - (lr / (square_avg**0.5 + eps)) * grad

        weights.append(w)

    return weights


ours = rmsprop(2.0)

print("Final weight:", ours[-1])
print("Final loss:", loss(ours[-1]))


#pytorch


import torch
import pytest

ours = rmsprop(2.0, lr=0.01, beta=0.9, steps=20)

w = torch.tensor(2.0, requires_grad=True)

opt = torch.optim.RMSprop(
    [w],
    lr=0.01,
    alpha=0.9,
    eps=1e-8,
    momentum=0,
    weight_decay=0
)

theirs = []

for _ in range(20):
    opt.zero_grad()

    loss = (w - 5) ** 2
    loss.backward()

    opt.step()
    theirs.append(w.item())

assert ours == pytest.approx(theirs, rel=1e-5)

print("RMSprop matches torch.optim.RMSprop")

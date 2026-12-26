
def loss(w):
    return (w - 5) ** 2


def gradient(w):
    return 2 * (w - 5)


def adamw(w, lr=0.001, beta1=0.9, beta2=0.999,
          eps=1e-8, weight_decay=0.01, steps=20):

    m = 0
    v = 0
    weights = []

    for t in range(1, steps + 1):
        grad = gradient(w)

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad**2

        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)

        # Adam update + decoupled weight decay
        w = w - lr * (
            m_hat / (v_hat**0.5 + eps)
            + weight_decay * w
        )

        weights.append(w)

    return weights


ours = adamw(2.0)

print("Final weight:", ours[-1])
print("Final loss:", loss(ours[-1]))



import torch
import pytest

ours = adamw(
    2.0,
    lr=0.001,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.01,
    steps=20
)

w = torch.tensor(2.0, requires_grad=True)

opt = torch.optim.AdamW(
    [w],
    lr=0.001,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)

theirs = []

for _ in range(20):
    opt.zero_grad()

    loss = (w - 5) ** 2
    loss.backward()

    opt.step()
    theirs.append(w.item())

assert ours == pytest.approx(theirs, rel=1e-5)

print("AdamW matches torch.optim.AdamW")

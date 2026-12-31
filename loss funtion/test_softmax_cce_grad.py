
import torch
import torch.nn as nn

from softmax_cce_grad import softmax_cce_gradient

# Manual calculation
logits = [2.0, 1.0, 0.1]
target = 0

manual_grad = softmax_cce_gradient(logits, target)

# PyTorch calculation
x = torch.tensor(
    [logits],
    requires_grad=True
)

y = torch.tensor([target])

loss_fn = nn.CrossEntropyLoss()

loss = loss_fn(x, y)

loss.backward()

torch_grad = x.grad[0].tolist()

print("Manual gradient:", manual_grad)
print("PyTorch gradient:", torch_grad)

assert all(
    abs(m - t) < 1e-6
    for m, t in zip(manual_grad, torch_grad)
)

print("Gradient comparison passed!")

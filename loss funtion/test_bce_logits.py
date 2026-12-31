import math
import torch
import torch.nn as nn

y_true = torch.tensor([1.0, 0.0, 1.0])

logits = torch.tensor(
    [2.0, -2.0, 1.0],
    requires_grad=True
)

loss_fn = nn.BCEWithLogitsLoss()

loss = loss_fn(logits,y_true)

loss.backward()

pytorch_grad = logits.grad.tolist()

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

manual_grad = [(sigmoid(z)-y)/len(y_true) for y,z in zip(y_true.tolist(),logits.detach().tolist())]



print("PyTorch BCE:", loss.item())
print("Manual gradients:", manual_grad)
print("PyTorch gradient:",pytorch_grad )

assert all(abs(m-t)<1e-6
           for m,t in zip(manual_grad,pytorch_grad))

print("Gradient comparison passed!")
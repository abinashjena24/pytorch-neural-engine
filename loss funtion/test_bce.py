
import torch
import torch.nn as nn

y_true = torch.tensor([1.0, 0.0, 1.0])
logits = torch.tensor([2.0, -2.0, 1.0], requires_grad=True)

loss_fn = nn.BCEWithLogitsLoss()

loss = loss_fn(logits, y_true)

loss.backward()

print("PyTorch BCE:", loss.item())
print("Gradient:", logits.grad)

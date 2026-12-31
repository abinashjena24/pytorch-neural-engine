import torch
import torch.nn as nn

logits = torch.tensor([
    [2.0, 1.0, 0.1],
    [0.1, 2.0, 0.1],
    [0.1, 0.2, 1.5]
])

targets = torch.tensor([0, 1, 2])

# Method 1: CrossEntropyLoss
ce_loss = nn.CrossEntropyLoss()(logits,targets)


# Method 2: LogSoftmax + NLLLoss
log_probs = nn.LogSoftmax(dim=1)(logits)

nll_loss = nn.NLLLoss()(log_probs, targets)

print("CrossEntropyLoss:", ce_loss.item())
print("LogSoftmax + NLLLoss:", nll_loss.item())

assert torch.allclose(ce_loss, nll_loss)

print("Both methods match!")

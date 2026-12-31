
import torch
import torch.nn as nn
from cce import stable_cce,batch_cce

x = torch.tensor([
    [2.0, 1.0, 0.1],
    [1000.0, 1001.0, 1002.0],
    [1.0, 3.0, 2.0]
])

y = torch.tensor([0, 2, 1])

loss_fn = nn.CrossEntropyLoss()

torch_loss = loss_fn(x, y).item()

manual_loss = batch_cce(
    x.tolist(),
    y.tolist()
)

print("Manual:", manual_loss)
print("PyTorch:", torch_loss)

assert abs(manual_loss - torch_loss) < 1e-5

print("CCE comparison passed!")

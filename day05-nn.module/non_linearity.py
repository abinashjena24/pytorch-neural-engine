import torch
import torch.nn as nn

x = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])

linear = nn.Linear(1, 1, bias=False)

with torch.no_grad():
    linear.weight.fill_(2.0)

print("Input:", x)
print("Linear:", linear(x.unsqueeze(1)).squeeze())

print("ReLU:", torch.relu(linear(x.unsqueeze(1))).squeeze())
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(3, 4),
    nn.ReLU(),
    nn.Linear(4, 2),
    nn.ReLU(),
    nn.Linear(2, 1)
)

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_params)

for name, param in model.named_parameters():
    print(name, param.shape, param.numel())
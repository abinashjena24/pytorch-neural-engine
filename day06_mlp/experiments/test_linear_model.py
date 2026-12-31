import torch
from day06_mlp.experiments.linear_model import LinearModel

model = LinearModel()

x = torch.randn(5, 2)
output = model(x)

print(model)
print("Output shape:", output.shape)
print("Parameters:", sum(p.numel() for p in model.parameters()))
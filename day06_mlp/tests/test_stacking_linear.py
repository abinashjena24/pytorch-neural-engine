import torch
import torch.nn as nn

torch.manual_seed(42)

layer1 = nn.Linear(3, 4)
layer2 = nn.Linear(4, 2)

x = torch.randn(5, 3)

# Two consecutive Linear layers
output1 = layer2(layer1(x))

# Combine their weights and biases
W = layer2.weight @ layer1.weight

b = layer2.weight @ layer1.bias + layer2.bias

# Single equivalent Linear transformation
output2 = x @ W.T + b

print("Two layers:")
print(output1)

print("\nCombined layer:")
print(output2)

print("\nAre they equal?")
print(torch.allclose(output1, output2))
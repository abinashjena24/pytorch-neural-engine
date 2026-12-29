import torch
import torch.nn as nn

input_dim = 10
hidden_dims = [32, 16]
output_dim = 3

dims = [input_dim, *hidden_dims, output_dim]
print(dims)

for i in range(len(dims) - 1):
    print(f"Linear: {dims[i]} -> {dims[i+1]}")
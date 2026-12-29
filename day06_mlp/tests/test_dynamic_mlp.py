import torch
import torch.nn as nn

input_dim = 5
hidden_dims = [10,32, 16,5]
output_dim = 3

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid
}
activation = 'relu'
dims = [input_dim, *hidden_dims, output_dim]

layers =[]
for i in range(len(dims) - 1):
    layers.append(nn.Linear(dims[i],dims[i+1]))
    
    if i<len(dims)-2:
        layers.append(ACTIVATIONS[activation]())
        
net = nn.Sequential(*layers)
print(net)
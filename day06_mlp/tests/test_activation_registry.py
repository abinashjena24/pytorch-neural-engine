import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid
}

for name, activation_class in ACTIVATIONS.items():
    layer = activation_class()
    print(name, ":", layer)
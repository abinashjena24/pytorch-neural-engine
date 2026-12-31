import torch
import torch.nn as nn

fan_in = 100
fan_out = 50

x = torch.randn(1000, fan_in)

initializations = {
    "Default": lambda w: None,
    "Zero": nn.init.zeros_,
    "Xavier": nn.init.xavier_normal_,
    "Kaiming": nn.init.kaiming_normal_
}

for name, initializer in initializations.items():

    layer = nn.Linear(fan_in, fan_out)

    if initializer is not None:
        initializer(layer.weight)

    output = torch.relu(layer(x))

    print(f"\n{name}")
    print("Weight std:", layer.weight.std().item())
    print("Output mean:", output.mean().item())
    print("Output std:", output.std().item())
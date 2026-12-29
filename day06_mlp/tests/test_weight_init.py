import torch
import torch.nn as nn

def init_weights(init, m):
    if not isinstance(m, nn.Linear):
        return

    if init == "kaiming":
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    elif init == "xavier":
        nn.init.xavier_normal_(m.weight)

    elif init != "default":
        raise ValueError(f"unknown init: {init}")

    nn.init.zeros_(m.bias)


for init in ["kaiming", "xavier", "default"]:

    print(f"\nTesting {init}")

    model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 3)
    )

    model.apply(lambda m: init_weights(init, m))

    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            print(name)
            print("Weight finite:", torch.isfinite(m.weight).all().item())
            print("Bias zero:", torch.all(m.bias == 0).item())
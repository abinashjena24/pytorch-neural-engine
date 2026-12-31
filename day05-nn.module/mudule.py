import torch
import torch.nn as nn

class MyModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(3, 2)

    def forward(self, x):
        return self.linear(x)


model = MyModel()

x = torch.tensor([1.0, 2.0, 3.0])

output = model(x)

print(output)
print(model)
print(model.parameters())

for name, param in model.named_parameters():
    print(name)
    print(param)
    print(param.shape)
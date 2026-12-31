import torch
import torch.nn as nn

torch.manual_seed(42)

model = nn.Sequential(    nn.Linear(3, 3),
    nn.ReLU(),
    nn.Linear(3, 1))

for layer in model.modules():
    if isinstance(layer,nn.Linear):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        
x = torch.randn(5, 3)
y = torch.randn(5, 1)

criterion = nn.MSELoss()

output = model(x)
loss = criterion(output, y)
loss.backward()

print("Hidden layer weights:")
print(model[0].weight)

print("\nHidden layer gradients:")
print(model[0].weight.grad)
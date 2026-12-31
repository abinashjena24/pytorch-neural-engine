import torch
import torch.nn as nn

from my_linear import MyLinear

x = torch.randn(4,3)

torch_model = nn.Linear(3,2)

my_model = MyLinear(3,2)

#copy identical parameters

with torch.no_grad():
    torch_model.weight.copy_(my_model.weight)
    torch_model.bias.copy_(my_model.bias)

#forward pass
my_output = my_model(x)
torch_out = torch_model(x)

print("My Linear:")
print(my_output)

print("\nPyTorch Linear:")
print(torch_out)

print("\nOutputs match:", torch.allclose(my_output, torch_out))

assert torch.allclose(my_output, torch_out, atol=1e-6)

print("My weight:", my_model.weight.shape)
print("Torch weight:", torch_model.weight.shape)

print("My bias:", my_model.bias.shape)
print("Torch bias:", torch_model.bias.shape)
print("TEST PASSED")
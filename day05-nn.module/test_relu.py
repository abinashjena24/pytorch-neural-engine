import torch
import torch.nn.functional as F

from activations import my_relu

x = torch.tensor(
    [-3., -2., -1., 0., 1., 2., 3.]
)

x1 = x.clone().requires_grad_(True)
x2 = x.clone().requires_grad_(True)

my_y = my_relu(x1)
torch_y = F.relu(x2)

print("My ReLU:", my_y)
print("Torch ReLU:", torch_y)

my_y.sum().backward()
torch_y.sum().backward()

print("\nMy gradients:", x1.grad)
print("Torch gradients:", x2.grad)

assert torch.allclose(my_y, torch_y)
assert torch.allclose(x1.grad, x2.grad)

print("\nRELU TEST PASSED")
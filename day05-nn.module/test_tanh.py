import torch

from activations import my_tanh, my_tanh_gradient

x = torch.tensor([-3., -2., -1., 0., 1., 2., 3.])

# Forward comparison
my_output = my_tanh(x)
torch_output = torch.tanh(x)

print("My Tanh:", my_output)
print("Torch Tanh:", torch_output)

assert torch.allclose(my_output, torch_output, atol=1e-6)

# Gradient comparison
x1 = x.clone().requires_grad_(True)
x2 = x.clone().requires_grad_(True)

my_y = my_tanh(x1)
torch_y = torch.tanh(x2)

my_y.sum().backward()
torch_y.sum().backward()

print("\nMy gradients:", x1.grad)
print("Torch gradients:", x2.grad)

assert torch.allclose(x1.grad, x2.grad, atol=1e-6)

print("\nTANH TEST PASSED")
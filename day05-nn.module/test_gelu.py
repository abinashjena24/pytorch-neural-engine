import torch
import torch.nn.functional as F

from activations import my_gelu, my_gelu_gradient

x = torch.tensor([-3., -2., -1., 0., 1., 2., 3.])

# Forward comparison
my_output = my_gelu(x)
torch_output = F.gelu(x, approximate="none")

print("My GELU:", my_output)
print("Torch GELU:", torch_output)

assert torch.allclose(
    my_output, torch_output, atol=1e-6
)

# Gradient comparison
x1 = x.clone().requires_grad_(True)
x2 = x.clone().requires_grad_(True)

my_y = my_gelu(x1)
torch_y = F.gelu(x2, approximate="none")

my_y.sum().backward()
torch_y.sum().backward()

print("\nMy gradients:", x1.grad)
print("Torch gradients:", x2.grad)

assert torch.allclose(
    x1.grad, x2.grad, atol=1e-6
)

print("\nGELU TEST PASSED")
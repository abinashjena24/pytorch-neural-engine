
import torch

x = torch.tensor([10.0, 20.0, 30.0], requires_grad=True)



y = x * 3

print("Normal computation:")
print("y:", y)
print("requires_grad:", y.requires_grad)
print("grad_fn:", y.grad_fn)


with torch.no_grad():
    z = x * 3

print("\nNo Grad:")
print("z:", z)
print("requires_grad:", z.requires_grad)
print("grad_fn:", z.grad_fn)



detached = y.detach()

print("\nDetached tensor:")
print("detached:", detached)
print("requires_grad:", detached.requires_grad)
print("grad_fn:", detached.grad_fn)



detached[0] = 100.0

print("\nAfter modifying detached tensor:")
print("Original x:", x)
print("Detached:", detached)
print("Original y:", y)




a = torch.tensor(3.0, requires_grad=True)

b = a**2

try:
    with torch.no_grad():
        a.add_(1)

    b.backward()

except RuntimeError as e:
    print("\nAutograd In-place Error:")
    print(e)

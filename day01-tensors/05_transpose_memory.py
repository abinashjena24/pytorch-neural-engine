import torch

x=torch.arange(6).reshape(2,3)

print(x.is_contiguous())
print(x.stride())

y=x.transpose(0,1)
print(y.is_contiguous())
print(y.stride())


try:
    bad_view = y.view(6)
except RuntimeError as e:
    print("3) y.view(6) failed with RuntimeError:")
    print("  ", e, "\n")
    
z1=y.contiguous().view(6)
print("4a) y.contiguous().view(6):", z1)
print("    z1.is_contiguous():", z1.is_contiguous())

z2 = y.reshape(6)
print("4b) y.reshape(6):          ", z2)
print("    z2.is_contiguous():", z2.is_contiguous())

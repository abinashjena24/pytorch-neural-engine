import torch

a = torch.arange(12)
print(a)
x=a.reshape(3,4)
y=a.view(3,4)
print("reshape")
print(x)
print("view")
print(y)

x2 = torch.arange(12).reshape(2, 6)
valid = x2.reshape(3, 4)
print("2x6 -> 3x4:\n", valid)

try:
    invalid=x2.reshape(3,5)
except RuntimeError as RE:
    print("2x6 -> 3x5 error:", RE)
    

print("view shares memory with the actual value. ")    
y[0,0]=100

print(y)
print(a)
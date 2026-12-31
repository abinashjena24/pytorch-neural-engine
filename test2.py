import torch

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

scalar = 10

result = x + scalar

print("Original:\n", x)
print("Result:\n", result)
print("Shape:", result.shape)

y = torch.tensor([10, 20, 30])

result = x + y

print(result)
print("Shape:", result.shape)


z = torch.tensor([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

w = torch.tensor([10, 20, 30])

print("Before:", w.shape)

w = w.unsqueeze(1)

print("After:", w.shape)

resu = z + w

print("Result:\n", resu)
print("Result shape:", resu.shape)


#element wise multiplication ]
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

y = torch.tensor([10, 20, 30])

result = x * y

print(result)
print("Shape:", result.shape)

x = torch.randn(3, 4)
y = torch.randn(3)
y=y.unsqueeze(1)


result_ = x + y
print("X:", x.shape)
print("Y:", y.shape)
print("Result:", result_.shape)

x_ = torch.tensor([
    [1],
    [2],
    [3]
])

a = x_.expand(3, 4)
b = x_.repeat(1, 4)

print("Original:\n", x_)

print("Expand:\n", a)
print("Repeat:\n", b)

print("Expand stride:", a.stride())
print("Repeat stride:", b.stride())

print("Expand same storage:", a.data_ptr() == x_.data_ptr())
print("Repeat same storage:", b.data_ptr() == x_.data_ptr())



scores = torch.randn(2, 8, 128, 128)

print(scores.shape)
mask = torch.ones(2,128)
print(mask.shape)
mask=mask[:,None,None,:]
print(mask.shape)

result_sc = scores + mask

print("Scores:", scores.shape)
print("Mask:", mask.shape)
print("Result:", result_sc.shape)
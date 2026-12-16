import torch


a = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])     
b = torch.tensor([10, 20, 30])

res1=a+b
print("1) (2, 3) + (3,) ->", res1.shape)
print(res1, "\n")

m = torch.arange(1, 10).reshape(3, 3)
res2=m*5
print("2) (3, 3) * scalar ->", res2.shape)
print(res2, "\n")

x = torch.ones(3, 1)
y = torch.arange(4).reshape(1, 4)    # [[0, 1, 2, 3]]
res3 = x + y
print("3) (3, 1) + (1, 4) ->", res3.shape)
print(res3, "\n")

# 4. (2, 3, 4) + (3, 4) -> (2, 3, 4)
# (3, 4) is padded on the left to (1, 3, 4), then stretched along dim 0 to 2
p = torch.zeros(2, 3, 4)
q = torch.ones(3, 4)
res4 = p + q
print("4) (2, 3, 4) + (3, 4) ->", res4.shape, "\n")

u = torch.ones(2, 3)
v = torch.ones(3, 2)
try:
    res5 = u + v
except RuntimeError as e:
    print("5) (2, 3) + (3, 2) raised RuntimeError:")
    print("  ", e)
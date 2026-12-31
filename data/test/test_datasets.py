import torch
from data.datasets import TensorPairDataset

X = [[1, 2], [3, 4], [5, 6]]
y = [0, 1, 0]

dataset = TensorPairDataset(X, y)

x, y = dataset[0]

assert x.shape == (2,)
assert y.shape == torch.Size([])

assert x.dtype == torch.float32
assert y.dtype == torch.long

try:
    dataset = TensorPairDataset(
        [[1, 2], [3, 4]],
        [0]
    )
except ValueError as e:
    print("Expected error:", e)

print("Shape and dtype tests passed!")

assert len(dataset) == 3

print(len(dataset))
print(dataset[0])
print(dataset[1])
print(dataset[2])




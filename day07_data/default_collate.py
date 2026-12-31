import torch
from torch.utils.data import DataLoader, TensorDataset

X = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0],
    [7.0, 8.0]
])

y = torch.tensor([0, 1, 0, 1])

dataset = TensorDataset(X,y)

loader = DataLoader(dataset,batch_size=2,shuffle=False)

for X_batch, y_batch in loader:
    print("X:", X_batch)
    print("y:", y_batch)
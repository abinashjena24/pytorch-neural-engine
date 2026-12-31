import torch
from data.datasets import make_loaders

X = torch.randn(1000, 2)
y = torch.randint(0, 2, (1000,))

train_loader, val_loader = make_loaders(
    X,
    y,
    batch_size=64,
    val_frac=0.2,
    seed=42
)

print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))

X_batch, y_batch = next(iter(train_loader))

print("Batch X:", X_batch.shape)
print("Batch y:", y_batch.shape)
import torch
from torch.utils.data import Dataset, DataLoader, random_split
class TensorPairDataset(Dataset):
    def __init__(self,X,y):
        
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        
        self.X = torch.as_tensor(X,dtype=torch.float32)
        self.y = torch.as_tensor(y,dtype=torch.long)
        
    def __len__(self)->int:
        return len(self.X)
    
    def __getitem__(self, idx)  -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx],self.y[idx]
    


def make_loaders(
    X,
    y,
    batch_size,
    seed,
    val_frac=0.2,
    X_val=None,
    y_val=None
):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if (X_val is None) != (y_val is None):
        raise ValueError("X_val and y_val must be provided together")

    dataset = TensorPairDataset(X, y)
    if len(dataset) == 0:
        raise ValueError("Dataset cannot be empty")

    if X_val is None:
        if not 0 < val_frac < 1:
            raise ValueError("val_frac must be between 0 and 1")

        total_size = len(dataset)
        val_size = int(total_size * val_frac)
        train_size = total_size - val_size

        if train_size == 0 or val_size == 0:
            raise ValueError("Train and validation sets must be non-empty")

        split_generator = torch.Generator().manual_seed(seed)

        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=split_generator
        )

        train_x = dataset.X[train_dataset.indices]
        train_y = dataset.y[train_dataset.indices]

        val_x = dataset.X[val_dataset.indices]
        val_y = dataset.y[val_dataset.indices]

    else:
        train_x = dataset.X
        train_y = dataset.y

        val_dataset = TensorPairDataset(X_val, y_val)

        val_x = val_dataset.X
        val_y = val_dataset.y

    if len(train_x) == 0 or len(val_x) == 0:
        raise ValueError("Train and validation sets must be non-empty")

    # Calculate statistics using training data only
    mean = train_x.mean(dim=0)

    std = train_x.std(dim=0, unbiased=False)
    std = torch.where(std == 0, 1.0, std)

    # Normalize both datasets using training statistics
    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std

    train_data = TensorPairDataset(train_x, train_y)
    val_data = TensorPairDataset(val_x, val_y)

    train_generator = torch.Generator().manual_seed(seed + 1)

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, mean, std

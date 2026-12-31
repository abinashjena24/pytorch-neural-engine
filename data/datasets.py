import torch
from torch.utils.data import Dataset, DataLoader, random_split
class TensorPairDataset(Dataset):
    def __init__(self,X,y):
        
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        
        self.X = torch.as_tensor(X,dtype=torch.float32)
        self.y = torch.as_tensor(y,dtype=torch.long)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx) :
        return self.X[idx],self.y[idx]
    

def make_loaders(X,y,batch_size,val_frac,seed):
    dataset = TensorPairDataset(X,y)
    
    total_size = len(dataset)
    
    val_size = int(total_size*val_frac)
    train_size = total_size-val_size
    
    split_generator = torch.Generator().manual_seed(seed)
    
    train_dataset,val_dataset = random_split(dataset,[train_size,val_size],generator=split_generator)
    
    train_x = dataset.X[train_dataset.indices]
    val_x = dataset.X[val_dataset.indices]

    train_y = dataset.y[train_dataset.indices]
    val_y = dataset.y[val_dataset.indices]
    
    mean = torch.mean(train_x, dim=0)
    std = torch.std(
    train_x,
    dim=0,
    unbiased=False
    )
    
    std = torch.where(std==0,1.0,std)

    train_x = (train_x - mean) / std

    val_x = (val_x - mean) / std

    
    train_data = TensorPairDataset(train_x,train_y)
    val_data = TensorPairDataset(val_x, val_y)
    
    train_generator = torch.Generator().manual_seed(seed+1)
    train_loader = DataLoader(train_data,batch_size,shuffle=True,generator=train_generator)
    val_loader = DataLoader(val_data,batch_size,shuffle=False)
    
    return train_loader, val_loader
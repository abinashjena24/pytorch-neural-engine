import torch
import pytest
from torch.utils.data import random_split
from data.datasets import TensorPairDataset, make_loaders
from torch.utils.data import DataLoader

def test_dataset_length():
    X = [[1, 2], [3, 4], [5, 6]]
    y = [0, 1, 0]

    dataset = TensorPairDataset(X, y)

    assert len(dataset) == 3
    
def test_getitem():
    X = [[1, 2], [3, 4]]
    y = [0, 1]

    dataset = TensorPairDataset(X, y)
    
    x_sample, y_sample = dataset[0]
    
    assert x_sample.shape == (2,)
    assert y_sample.shape == torch.Size([])

    assert x_sample.dtype == torch.float32
    assert y_sample.dtype == torch.long

    assert torch.equal(x_sample, torch.tensor([1., 2.]))
    assert y_sample.item() == 0
    
def test_mismatched_lengths():
    X = [[1, 2], [3, 4]]
    y = [0]

    with pytest.raises(ValueError):
        TensorPairDataset(X, y)
        
def test_batch_shapes():
    X = torch.randn(1000, 2)
    y = torch.randint(0, 2, (1000,))
    
    train_loader, val_loader = make_loaders(
        X, y,
        batch_size=64,
        val_frac=0.2,
        seed=42
    )
    assert len(train_loader) == 13
    assert len(val_loader) == 4

    X_batch, y_batch = next(iter(train_loader))

    assert X_batch.shape == (64, 2)
    assert y_batch.shape == (64,)

def test_samples_epoch():
    X = torch.randn(1000, 2)
    y = torch.randint(0, 2, (1000,))
    
    train_loader, val_loader = make_loaders(
        X, y,
        batch_size=64,
        val_frac=0.2,
        seed=42
    )
    total_samples = 0
    for x_batch,y_batch in train_loader:
        total_samples +=len(y_batch)
        
    assert total_samples == 800

def test_no_overlap():

    X = torch.arange(2000).reshape(1000, 2).float()
    y = torch.randint(0, 2, (1000,))

    dataset = TensorPairDataset(X, y)

    generator = torch.Generator().manual_seed(42)

    train_dataset, val_dataset = random_split(
        dataset,
        [800, 200],
        generator=generator
    )

    train_indices = set(train_dataset.indices)
    val_indices = set(val_dataset.indices)

    assert len(train_indices.intersection(val_indices)) == 0

    assert len(train_indices) == 800
    assert len(val_indices) == 200

def test_no_data_leakage():

    X = torch.tensor([
        [10.0, 20.0],
        [20.0, 30.0],
        [30.0, 40.0],
        [40.0, 50.0],
        [1000.0, 2000.0]
    ])

    y = torch.tensor([0, 1, 0, 1, 0])

    train_loader, val_loader = make_loaders(
        X,
        y,
        batch_size=2,
        val_frac=0.2,
        seed=42
    )

    train_x = torch.cat([batch_x for batch_x, _ in train_loader])

    val_x = torch.cat([batch_x for batch_x, _ in val_loader])

    assert torch.allclose(
        train_x.mean(dim=0),
        torch.zeros(2),
        atol=1e-6
    )

    assert torch.allclose(
        train_x.std(dim=0, unbiased=False),
        torch.ones(2),
        atol=1e-6
    )
    
    
def test_reproducible_split():

    X = torch.arange(200).reshape(100, 2).float()
    y = torch.randint(0, 2, (100,))

    dataset = TensorPairDataset(X, y)

    generator1 = torch.Generator().manual_seed(42)
    generator2 = torch.Generator().manual_seed(42)

    train1, val1 = random_split(
        dataset,
        [80, 20],
        generator=generator1
    )

    train2, val2 = random_split(
        dataset,
        [80, 20],
        generator=generator2
    )

    assert train1.indices == train2.indices
    assert val1.indices == val2.indices
    
def get_order(seed):

    X = torch.arange(100).reshape(50, 2).float()
    y = torch.arange(50)

    dataset = TensorPairDataset(X, y)

    generator = torch.Generator().manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=10,
        shuffle=True,
        generator=generator
    )

    order = []

    for _, labels in loader:
        order.extend(labels.tolist())

    return order


def test_reproducible_shuffling():

    order1 = get_order(42)
    order2 = get_order(42)
    order3 = get_order(100)

    assert order1 == order2
    assert order1 != order3

    assert sorted(order1) == list(range(50))
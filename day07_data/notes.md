# Day 7 — PyTorch Dataset and DataLoader

## 1. Dataset

A Dataset stores samples and provides access to individual samples.

Main methods:

- `__len__()` — returns the number of samples.
- `__getitem__(idx)` — returns the sample at the given index.

Our implementation: `TensorPairDataset`

- Converts features to `torch.float32`.
- Converts labels to `torch.long`.
- Checks that features and labels have matching lengths.

## 2. DataLoader

DataLoader wraps a Dataset and provides batching and shuffling.

Important arguments:

- `batch_size`: number of samples per batch.
- `shuffle`: randomly changes sample order.
- `drop_last`: discards an incomplete final batch.
- `num_workers`: number of worker processes.
- `generator`: controls random sampling for reproducibility.
- `collate_fn`: custom function for combining samples into batches.

## 3. Gradient Descent and Batching

- Full-batch gradient descent: one update using the entire training dataset.
- Stochastic gradient descent: one update per sample.
- Mini-batch gradient descent: one update per batch.

For 800 samples:

| Batch size | Batches per epoch |
|---|---:|
| 32 | 25 |
| 128 | 7 |

## 4. Training and Validation

- Shuffle training data.
- Do not shuffle validation data.
- Use `model.train()` during training.
- Use `model.eval()` during validation.
- Use `torch.no_grad()` during evaluation.

## 5. Data Leakage

Standardization:

`X_scaled = (X - mean) / std`

Important rules:

1. Calculate mean and standard deviation using training data only.
2. Standardize training data using those statistics.
3. Standardize validation data using the same training statistics.

Never calculate validation scaling statistics independently.

## 6. Reproducibility

Use `torch.Generator().manual_seed(seed)` to control random splitting and shuffling.

Separate generators can be used for the split and training DataLoader.

## 7. Custom Collate Function

A custom `collate_fn` controls how individual samples are combined into batches.

Variable-length sequences cannot be stacked directly.

Padding makes sequences equal in length by adding values (commonly zero).

Example:

```python
[
    [1, 2, 3],
    [4, 5],
    [6, 7, 8, 9]
]
```

After padding:

```python
[
    [1, 2, 3, 0],
    [4, 5, 0, 0],
    [6, 7, 8, 9]
]
```

Original sequence lengths should also be retained.

## 8. Mini-Batch MLP Experiment

Dataset: Make Moons

- Samples: 1000
- Training samples: 800
- Validation samples: 200
- Hidden dimensions: [32, 16]
- Activation: ReLU
- Optimizer: Adam
- Learning rate: 0.01
- Epochs: 300

Results:

| Batch size | Training loss | Validation loss | Accuracy |
|---|---:|---:|---:|
| 32 | 0.0550 | 0.0409 | 98.5% |
| 128 | 0.0589 | 0.0348 | 98.5% |

Both configurations achieved 98.5% validation accuracy.

## 9. Testing

Full test suite:

- Dataset and DataLoader: 9 tests passed.
- MLP: 8 tests passed.
- Total: 17 tests passed.

Command:

```powershell
py -m pytest -v
```

## 10. Key Takeaways

- Dataset defines how individual samples are accessed.
- DataLoader handles batching and shuffling.
- Mini-batch training performs multiple parameter updates per epoch.
- Validation data must not influence preprocessing statistics.
- Random generators help make experiments reproducible.
- Custom collate functions support variable-length data.
- Always test both forward outputs and gradients when implementing operations.

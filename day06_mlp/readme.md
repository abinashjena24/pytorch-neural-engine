# Day 6 — Modular MLP in PyTorch

## Objective

Build a configurable Multi-Layer Perceptron (MLP) using PyTorch's `nn.Module` and evaluate its ability to learn nonlinear patterns.

## 1. Architecture

Implemented a modular MLP supporting:

- Configurable input, hidden, and output dimensions.
- Dynamic hidden-layer construction.
- Activation registry: ReLU, GELU, Tanh, Sigmoid.
- Weight initialization: Kaiming, Xavier, PyTorch default.
- Pydantic-based configuration validation.
- Parameter registration through `nn.Sequential`.

Example architecture:

```text
Input (10)
    |
Linear (10 → 32)
    |
ReLU
    |
Linear (32 → 16)
    |
ReLU
    |
Linear (16 → 3)
    |
Output (3)
```

Total trainable parameters: **931**

## 2. Testing

Verified:

- Output shape.
- Parameter count.
- Parameter registration.
- Gradient propagation.
- Deterministic initialization.
- Invalid configuration handling.
- Empty hidden dimensions.
- Overfitting a single batch.

All eight MLP tests passed.

## 3. Nonlinear Dataset Experiment

Dataset: `make_moons`

- Samples: 1000
- Training samples: 800
- Validation samples: 200
- Features: 2
- Classes: 2
- Noise: 0.2

## 4. Model Comparison

| Metric | Linear | Custom MLP |
|---|---:|---:|
| Architecture | 2 → 2 | 2 → 32 → 16 → 2 |
| Parameters | 6 | 658 |
| Training loss | 0.3176 | 0.0546 |
| Validation loss | 0.2476 | 0.0322 |
| Validation accuracy | 90% | 99% |

## 5. Key Learnings

1. Multiple Linear layers without activations can be combined into one Linear transformation.
2. Activation functions introduce nonlinearity.
3. `nn.Sequential` automatically executes registered layers.
4. `nn.ModuleList` registers modules but requires a manual forward pass.
5. Weight initialization affects training.
6. CrossEntropyLoss expects raw logits and integer class labels.
7. Nonlinear MLPs can learn complex decision boundaries.

## 6. Experiment Outputs

- `training_loss.png`
- `validation_loss.png`
- `decision_boundaries.png`

## 7. Technologies

- Python
- PyTorch
- Scikit-learn
- Matplotlib
- Pydantic
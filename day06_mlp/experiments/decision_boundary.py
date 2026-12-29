import torch
import numpy as np
import matplotlib.pyplot as plt

from day06_mlp.experiments.moons_dataset import (
    X_train, X_val, y_train, y_val
)
from day06_mlp.experiments.linear_model import LinearModel
from day06_mlp.models import MLP

# Recreate models
linear_model = LinearModel()

mlp_model = MLP(
    input_dim=2,
    hidden_dims=[32, 16],
    output_dim=2,
    activation="relu",
    init="kaiming"
)

# Load saved weights
# Save model.state_dict() in each training script before running this.
linear_model.load_state_dict(
    torch.load("day06_mlp/experiments/linear_model.pth", weights_only=True)
)

mlp_model.load_state_dict(
    torch.load("day06_mlp/experiments/mlp_model.pth", weights_only=True)
)

linear_model.eval()
mlp_model.eval()

# Create mesh grid
X = torch.cat([X_train, X_val])

x_min, x_max = X[:, 0].min().item() - 0.5, X[:, 0].max().item() + 0.5
y_min, y_max = X[:, 1].min().item() - 0.5, X[:, 1].max().item() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = torch.tensor(
    np.c_[xx.ravel(), yy.ravel()],
    dtype=torch.float32
)

# Predict grid
with torch.no_grad():
    linear_preds = linear_model(grid).argmax(dim=1).numpy()
    mlp_preds = mlp_model(grid).argmax(dim=1).numpy()

linear_preds = linear_preds.reshape(xx.shape)
mlp_preds = mlp_preds.reshape(xx.shape)

# Plot boundaries
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].contourf(xx, yy, linear_preds, alpha=0.3, cmap="coolwarm")
axes[0].scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", s=12)
axes[0].set_title("Linear Decision Boundary")

axes[1].contourf(xx, yy, mlp_preds, alpha=0.3, cmap="coolwarm")
axes[1].scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", s=12)
axes[1].set_title("MLP Decision Boundary")

plt.tight_layout()
plt.savefig("day06_mlp/experiments/decision_boundaries.png")
plt.show()
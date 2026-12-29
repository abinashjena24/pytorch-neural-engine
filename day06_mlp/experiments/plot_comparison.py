import torch
import matplotlib.pyplot as plt

linear_history = torch.load(
    "day06_mlp/experiments/linear_history.pt",
    weights_only=True
)

mlp_history = torch.load(
    "day06_mlp/experiments/mlp_history.pt",
    weights_only=True
)

linear_train = linear_history["train_losses"]
linear_val = linear_history["val_losses"]

mlp_train = mlp_history["train_losses"]
mlp_val = mlp_history["val_losses"]

epochs = range(1, len(linear_train) + 1)

# Plot training loss
plt.figure(figsize=(9, 5))
plt.plot(epochs, linear_train, label="Linear Train")
plt.plot(epochs, mlp_train, label="MLP Train")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("day06_mlp/experiments/training_loss.png")
plt.show()

# Plot validation loss
plt.figure(figsize=(9, 5))
plt.plot(epochs, linear_val, label="Linear Validation")
plt.plot(epochs, mlp_val, label="MLP Validation")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Validation Loss Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("day06_mlp/experiments/validation_loss.png")
plt.show()
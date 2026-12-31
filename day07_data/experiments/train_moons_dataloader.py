import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from day06_mlp.experiments.moons_dataset import (
    X_train, X_val, y_train, y_val
)
from day06_mlp.models import MLP

from data.datasets import TensorPairDataset


def train_model(batch_size, epochs=300):
    # Reproducible model initialization
    torch.manual_seed(42)

    # Create datasets
    train_dataset = TensorPairDataset(X_train, y_train)
    val_dataset = TensorPairDataset(X_val, y_val)

    # Separate generator for reproducible shuffling
    generator = torch.Generator().manual_seed(43)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Model
    model = MLP(
        input_dim=2,
        hidden_dims=[32, 16],
        output_dim=2,
        activation="relu",
        init="kaiming"
    )

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    train_losses = []
    val_losses = []

    # Training
    for epoch in range(epochs):
        model.train()

        total_train_loss = 0.0
        total_train_samples = 0

        for batch_X, batch_y in train_loader:
            logits = model(batch_X)
            loss = loss_fn(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            actual_batch_size = batch_X.size(0)

            total_train_loss += loss.item() * actual_batch_size
            total_train_samples += actual_batch_size

        epoch_train_loss = total_train_loss / total_train_samples
        train_losses.append(epoch_train_loss)

        # Validation
        model.eval()

        total_val_loss = 0.0
        total_val_samples = 0
        correct = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                logits = model(batch_X)
                loss = loss_fn(logits, batch_y)

                actual_batch_size = batch_X.size(0)

                total_val_loss += loss.item() * actual_batch_size
                total_val_samples += actual_batch_size

                predictions = torch.argmax(logits, dim=1)
                correct += (predictions == batch_y).sum().item()

        epoch_val_loss = total_val_loss / total_val_samples
        val_losses.append(epoch_val_loss)

        if (epoch + 1) % 50 == 0:
            accuracy = correct / total_val_samples * 100

            print(
                f"Batch Size: {batch_size} | "
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {epoch_train_loss:.4f} "
                f"Val Loss: {epoch_val_loss:.4f} "
                f"Val Accuracy: {accuracy:.2f}%"
            )

    # Final evaluation
    final_accuracy = correct / total_val_samples * 100

    print(f"\nResults for batch size {batch_size}")
    print(f"Validation Loss: {val_losses[-1]:.4f}")
    print(f"Validation Accuracy: {final_accuracy:.2f}%")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "accuracy": final_accuracy,
        "model": model
    }


if __name__ == "__main__":
    results_32 = train_model(batch_size=32)
    results_128 = train_model(batch_size=128)
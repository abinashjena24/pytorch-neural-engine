import torch
import torch.nn as nn

from day06_mlp.experiments.moons_dataset import (
    X_train, X_val, y_train, y_val
)
from day06_mlp.experiments.linear_model import LinearModel


torch.manual_seed(42)

# Model
model = LinearModel()

# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


train_losses = []
val_losses = []
# Training
epochs = 300
for epoch in range(epochs):
    model.train()
    
    logits = model(X_train)
    train_loss = loss_fn(logits, y_train)

    # Backward pass
    optimizer.zero_grad()
    train_loss.backward()
    optimizer.step()
    
    train_losses.append(train_loss.item())
    if (epoch + 1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {train_loss.item():.4f}")
    
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = loss_fn(val_logits, y_val)

    val_losses.append(val_loss.item())

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss.item():.4f} "
            f"Val Loss: {val_loss.item():.4f}"
        )
        
model.eval()

with torch.no_grad():
    val_logits =model(X_val)
    val_loss = loss_fn(val_logits,y_val)
    
    predictions = torch.argmax  (val_logits,dim=1)
    accuracy = (predictions == y_val).float().mean()
print("\nLinear Model Results")
print("Validation Loss:", round(val_loss.item(), 4))
print("Validation Accuracy:", round(accuracy.item() * 100, 2), "%")

torch.save(
    {
        "train_losses": train_losses,
        "val_losses": val_losses,
    },
    "day06_mlp/experiments/linear_history.pt"
)

torch.save(
    model.state_dict(),
    "day06_mlp/experiments/linear_model.pth"
)